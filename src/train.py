from __future__ import annotations

import copy
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from src.calibration import (
    apply_calibrator,
    build_reliability_table,
    evaluate_calibration,
    fit_isotonic_calibrator,
    fit_platt_calibrator,
)
from src.decision import (
    DEFAULT_POLICY_PATH,
    evaluate_policy,
    fit_global_cost_thresholds,
    load_cost_policy,
    predict_decisions_amount_aware,
    predict_decisions_global,
)
from src.features import (
    APP_FEATURES,
    BASE_CAT_COLS,
    add_engineered_features,
    apply_feature_schema,
    fit_category_levels,
)

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
MODEL_TXT_PATH = MODELS_DIR / "app_lgb.txt"
ARTIFACTS_JSON_PATH = MODELS_DIR / "app_artifacts.json"

TX_USECOLS = [
    "TransactionID",
    "isFraud",
    "TransactionDT",
    "TransactionAmt",
    "ProductCD",
    "card1",
    "card2",
    "card3",
    "card4",
    "card5",
    "card6",
    "addr1",
    "addr2",
    "P_emaildomain",
    "R_emaildomain",
]
ID_USECOLS = ["TransactionID", "DeviceType", "DeviceInfo"]


def load_and_prepare_data() -> pd.DataFrame:
    tx_path = DATA_DIR / "train_transaction.csv"
    id_path = DATA_DIR / "train_identity.csv"
    if not tx_path.exists() or not id_path.exists():
        raise FileNotFoundError(
            f"Expected IEEE-CIS CSV files in {DATA_DIR} (train_transaction.csv, train_identity.csv)."
        )

    t0 = time.perf_counter()
    tx = pd.read_csv(tx_path, usecols=TX_USECOLS)
    idn = pd.read_csv(id_path, usecols=ID_USECOLS)
    df = tx.merge(idn, on="TransactionID", how="left")
    print(f"Loaded & merged {len(df):,} rows in {time.perf_counter() - t0:.1f}s (fraud rate: {df['isFraud'].mean():.4%})")

    t1 = time.perf_counter()
    df = add_engineered_features(df)
    print(f"Engineered {len(APP_FEATURES)} past-only App features in {time.perf_counter() - t1:.1f}s")
    return df


def make_expanding_splits(n_train: int) -> list[tuple[int, int]]:
    """3 chronological expanding-window splits strictly inside the 70% Train block."""
    return [
        (int(n_train * 0.40), int(n_train * 0.60)),
        (int(n_train * 0.60), int(n_train * 0.80)),
        (int(n_train * 0.80), n_train),
    ]


def evaluate_cv_config(
    train_df: pd.DataFrame,
    cat_cols: list[str],
    params: dict[str, Any],
    splits: list[tuple[int, int]],
) -> dict[str, Any]:
    fold_pr_aucs: list[float] = []
    fold_roc_aucs: list[float] = []
    fold_best_iters: list[int] = []

    for tr_end, va_end in splits:
        tr_slice = train_df.iloc[:tr_end]
        va_slice = train_df.iloc[tr_end:va_end]

        cat_levels = fit_category_levels(tr_slice, cat_cols)
        X_tr = apply_feature_schema(tr_slice, APP_FEATURES, cat_levels)
        y_tr = tr_slice["isFraud"].to_numpy(dtype=np.int64)
        X_va = apply_feature_schema(va_slice, APP_FEATURES, cat_levels)
        y_va = va_slice["isFraud"].to_numpy(dtype=np.int64)

        model = lgb.LGBMClassifier(
            objective="binary",
            n_estimators=1500,
            random_state=42,
            n_jobs=-1,
            verbose=-1,
            **params,
        )
        model.fit(
            X_tr,
            y_tr,
            eval_set=[(X_va, y_va)],
            eval_metric="average_precision",
            categorical_feature=cat_cols,
            callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=False)],
        )

        va_probs = model.predict_proba(X_va)[:, 1]
        fold_pr_aucs.append(float(average_precision_score(y_va, va_probs)))
        fold_roc_aucs.append(float(roc_auc_score(y_va, va_probs)))
        best_iter = int(model.best_iteration_ or params.get("n_estimators", 300))
        fold_best_iters.append(best_iter)

    return {
        "mean_pr_auc": round(float(np.mean(fold_pr_aucs)), 5),
        "std_pr_auc": round(float(np.std(fold_pr_aucs)), 5),
        "mean_roc_auc": round(float(np.mean(fold_roc_aucs)), 5),
        "fold_pr_aucs": [round(x, 5) for x in fold_pr_aucs],
        "mean_best_iter": int(round(float(np.mean(fold_best_iters)))),
    }


def run_sensitivity_sweep(
    cal_probs_val_cal: np.ndarray,
    y_val_cal: np.ndarray,
    amt_val_cal: np.ndarray,
    cal_probs_val_eval: np.ndarray,
    y_val_eval: np.ndarray,
    amt_val_eval: np.ndarray,
    base_policy: dict[str, Any],
) -> list[dict[str, Any]]:
    scenarios = [
        ("Base (m=0.20, K=20, s=0.15)", {}),
        ("Low margin (m=0.10)", {"m": 0.10}),
        ("High margin (m=0.35)", {"m": 0.35}),
        ("Low annoyance (K=10)", {"K": 10.0}),
        ("High annoyance (K=50)", {"K": 50.0}),
        ("Strong 2FA (s=0.05)", {"s": 0.05}),
        ("Weak 2FA (s=0.30)", {"s": 0.30}),
    ]
    rows: list[dict[str, Any]] = []

    for label, overrides in scenarios:
        pol = copy.deepcopy(base_policy)
        pol.update(overrides)
        tv, tb, _ = fit_global_cost_thresholds(cal_probs_val_cal, y_val_cal, amt_val_cal, pol)

        dec_global = predict_decisions_global(cal_probs_val_eval, tv, tb)
        dec_aware = predict_decisions_amount_aware(cal_probs_val_eval, amt_val_eval, pol)

        m_global = evaluate_policy(dec_global, y_val_eval, amt_val_eval, pol)
        m_aware = evaluate_policy(dec_aware, y_val_eval, amt_val_eval, pol)

        diff = round(m_global["total_realized_cost"] - m_aware["total_realized_cost"], 2)
        rows.append(
            {
                "scenario": label,
                "global_cost": m_global["total_realized_cost"],
                "amount_aware_cost": m_aware["total_realized_cost"],
                "amount_aware_advantage": diff,
                "winner": "amount_aware" if diff > 0 else "global_thresholds",
            }
        )
    return rows


def main() -> None:
    t_start = time.perf_counter()
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    base_policy = load_cost_policy(DEFAULT_POLICY_PATH)

    df = load_and_prepare_data()

    # Exact chronological splits: 70% Train / 7.5% val_cal / 7.5% val_eval / 15% Test
    n = len(df)
    train_end = int(n * 0.70)
    val_cal_end = int(n * 0.775)
    val_eval_end = int(n * 0.85)

    train_df = df.iloc[:train_end].copy()
    val_cal_df = df.iloc[train_end:val_cal_end].copy()
    val_eval_df = df.iloc[val_cal_end:val_eval_end].copy()
    test_df = df.iloc[val_eval_end:].copy()

    print("\n=== Chronological Split Summary ===")
    for name, part in [
        ("Train", train_df),
        ("Val-Cal", val_cal_df),
        ("Val-Eval", val_eval_df),
        ("Test", test_df),
    ]:
        print(
            f"{name:8s} | rows: {len(part):7,d} | fraud: {part['isFraud'].mean():.4%} "
            f"| DT: {int(part['TransactionDT'].min())} -> {int(part['TransactionDT'].max())}"
        )

    splits = make_expanding_splits(len(train_df))

    # ------------------------------------------------------------------
    # Stage 2.1: Test Card & Address IDs as Regularized Categories (CV inside Train)
    # ------------------------------------------------------------------
    print("\n=== Stage 2.1: Categorical Card/Address ID Ablation (3-Fold Expanding CV) ===")
    id_candidates = {
        "numeric_ids_only": BASE_CAT_COLS,
        "low_card_ids": BASE_CAT_COLS + ["card3", "card5", "addr2"],
        "mid_card_ids_no_card1": BASE_CAT_COLS + ["card2", "card3", "card5", "addr1", "addr2"],
        "all_card_addr_ids": BASE_CAT_COLS + ["card1", "card2", "card3", "card5", "addr1", "addr2"],
    }
    stage21_base_params = {
        "learning_rate": 0.05,
        "num_leaves": 64,
        "min_child_samples": 50,
        "colsample_bytree": 0.8,
        "subsample": 0.8,
        "subsample_freq": 1,
        "reg_alpha": 1.0,
        "reg_lambda": 5.0,
        "cat_smooth": 30.0,
        "min_data_per_group": 100,
    }

    id_results: dict[str, dict[str, Any]] = {}
    for label, ccols in id_candidates.items():
        res = evaluate_cv_config(train_df, ccols, stage21_base_params, splits)
        id_results[label] = res
        print(
            f"  {label:24s} | Mean PR-AUC: {res['mean_pr_auc']:.5f} (+/- {res['std_pr_auc']:.5f}) "
            f"| Folds: {res['fold_pr_aucs']} | Avg Iter: {res['mean_best_iter']}"
        )

    best_id_label = max(id_results, key=lambda k: id_results[k]["mean_pr_auc"])
    best_cat_cols = id_candidates[best_id_label]
    print(f"--> Selected Stage 2.1 category set: {best_id_label} ({len(best_cat_cols)} cat cols)")

    # ------------------------------------------------------------------
    # Stage 2.3: Multi-Split Time-Based LightGBM Hyperparameter Tuning
    # ------------------------------------------------------------------
    print("\n=== Stage 2.3: LightGBM Hyperparameter Tuning (3-Fold Expanding CV) ===")
    param_grid: list[tuple[str, dict[str, Any]]] = [
        (
            "cfg1_baseline_reg",
            {
                "learning_rate": 0.05,
                "num_leaves": 64,
                "min_child_samples": 50,
                "colsample_bytree": 0.8,
                "subsample": 0.8,
                "subsample_freq": 1,
                "reg_alpha": 1.0,
                "reg_lambda": 5.0,
                "cat_smooth": 30.0,
                "min_data_per_group": 100,
            },
        ),
        (
            "cfg2_strong_cat_reg",
            {
                "learning_rate": 0.04,
                "num_leaves": 64,
                "min_child_samples": 80,
                "colsample_bytree": 0.75,
                "subsample": 0.8,
                "subsample_freq": 1,
                "reg_alpha": 2.0,
                "reg_lambda": 10.0,
                "cat_smooth": 60.0,
                "min_data_per_group": 150,
            },
        ),
        (
            "cfg3_shallow_smooth",
            {
                "learning_rate": 0.04,
                "num_leaves": 31,
                "min_child_samples": 100,
                "colsample_bytree": 0.7,
                "subsample": 0.8,
                "subsample_freq": 1,
                "reg_alpha": 2.0,
                "reg_lambda": 10.0,
                "cat_smooth": 50.0,
                "min_data_per_group": 100,
            },
        ),
        (
            "cfg4_deeper_reg",
            {
                "learning_rate": 0.03,
                "num_leaves": 96,
                "min_child_samples": 100,
                "colsample_bytree": 0.7,
                "subsample": 0.8,
                "subsample_freq": 1,
                "reg_alpha": 5.0,
                "reg_lambda": 15.0,
                "cat_smooth": 80.0,
                "min_data_per_group": 150,
            },
        ),
        (
            "cfg5_higher_lr_compact",
            {
                "learning_rate": 0.05,
                "num_leaves": 48,
                "min_child_samples": 60,
                "colsample_bytree": 0.75,
                "subsample": 0.85,
                "subsample_freq": 1,
                "reg_alpha": 1.0,
                "reg_lambda": 8.0,
                "cat_smooth": 40.0,
                "min_data_per_group": 100,
            },
        ),
    ]

    tuning_results: dict[str, dict[str, Any]] = {}
    for cfg_name, cfg_params in param_grid:
        res = evaluate_cv_config(train_df, best_cat_cols, cfg_params, splits)
        tuning_results[cfg_name] = {"params": cfg_params, **res}
        print(
            f"  {cfg_name:24s} | Mean PR-AUC: {res['mean_pr_auc']:.5f} (+/- {res['std_pr_auc']:.5f}) "
            f"| Mean ROC-AUC: {res['mean_roc_auc']:.5f} | Avg Iter: {res['mean_best_iter']}"
        )

    best_cfg_name = max(tuning_results, key=lambda k: tuning_results[k]["mean_pr_auc"])
    best_cfg = tuning_results[best_cfg_name]
    best_params = best_cfg["params"]
    # Scale iteration count slightly (+10%) when refitting on full 70% Train without peeking at val_cal
    final_n_estimators = max(100, int(round(best_cfg["mean_best_iter"] * 1.10)))
    print(f"--> Selected Stage 2.3 config: {best_cfg_name} | Refit n_estimators: {final_n_estimators}")

    # Refit final base model strictly on 70% Train
    cat_levels = fit_category_levels(train_df, best_cat_cols)
    X_train = apply_feature_schema(train_df, APP_FEATURES, cat_levels)
    y_train = train_df["isFraud"].to_numpy(dtype=np.int64)

    X_val_cal = apply_feature_schema(val_cal_df, APP_FEATURES, cat_levels)
    y_val_cal = val_cal_df["isFraud"].to_numpy(dtype=np.int64)
    amt_val_cal = val_cal_df["TransactionAmt"].to_numpy(dtype=np.float64)

    X_val_eval = apply_feature_schema(val_eval_df, APP_FEATURES, cat_levels)
    y_val_eval = val_eval_df["isFraud"].to_numpy(dtype=np.int64)
    amt_val_eval = val_eval_df["TransactionAmt"].to_numpy(dtype=np.float64)

    final_model = lgb.LGBMClassifier(
        objective="binary",
        n_estimators=final_n_estimators,
        random_state=42,
        n_jobs=-1,
        verbose=-1,
        **best_params,
    )
    final_model.fit(X_train, y_train, categorical_feature=best_cat_cols)

    raw_val_cal = final_model.predict_proba(X_val_cal)[:, 1]
    raw_val_eval = final_model.predict_proba(X_val_eval)[:, 1]

    # ------------------------------------------------------------------
    # Stage 2.4: Probability Calibration (Fit on Val-Cal, Verify on Val-Eval)
    # ------------------------------------------------------------------
    print("\n=== Stage 2.4: Probability Calibration (Fit on Val-Cal -> Verify on Val-Eval) ===")
    calibrators = {
        "none": {"method": "none"},
        "platt": fit_platt_calibrator(raw_val_cal, y_val_cal),
        "isotonic": fit_isotonic_calibrator(raw_val_cal, y_val_cal),
    }

    cal_eval_summary: dict[str, dict[str, float]] = {}
    for cal_name, cal_obj in calibrators.items():
        p_eval = apply_calibrator(raw_val_eval, cal_obj)
        m = evaluate_calibration(p_eval, y_val_eval)
        m["pr_auc"] = round(float(average_precision_score(y_val_eval, p_eval)), 5)
        m["roc_auc"] = round(float(roc_auc_score(y_val_eval, p_eval)), 5)
        cal_eval_summary[cal_name] = m
        print(
            f"  {cal_name:10s} | Brier: {m['brier']:.6f} | LogLoss: {m['log_loss']:.6f} "
            f"| ECE: {m['ece']:.6f} | PR-AUC: {m['pr_auc']:.5f}"
        )

    best_cal_name = min(cal_eval_summary, key=lambda k: (cal_eval_summary[k]["brier"], cal_eval_summary[k]["ece"]))
    best_calibrator = calibrators[best_cal_name]
    print(f"--> Selected calibrator on Val-Eval: {best_cal_name}")

    cal_val_cal = apply_calibrator(raw_val_cal, best_calibrator)
    cal_val_eval = apply_calibrator(raw_val_eval, best_calibrator)

    rel_table_val_eval = build_reliability_table(cal_val_eval, y_val_eval)
    print("\nVal-Eval Reliability Table (Selected Calibrator):")
    print(f"  {'Bucket':10s} | {'Count':>7s} | {'Pred %':>7s} | {'Actual %':>8s} | {'Gap %':>7s}")
    for r in rel_table_val_eval:
        print(
            f"  {r['bucket']:10s} | {r['count']:7d} | {r['mean_pred_pct']:6.2f}% "
            f"| {r['actual_fraud_pct']:7.2f}% | {r['gap_pct']:+6.2f}%"
        )

    # ------------------------------------------------------------------
    # Stage 2.5: Cost-Based Policy Comparison & Sensitivity Sweep
    # ------------------------------------------------------------------
    print("\n=== Stage 2.5: Cost Policy Comparison (Fit Baseline on Val-Cal -> Evaluate on Val-Eval) ===")
    t_verify_base, t_block_base, cal_fit_cost = fit_global_cost_thresholds(
        cal_val_cal, y_val_cal, amt_val_cal, base_policy
    )
    print(
        f"Baseline global thresholds fit on Val-Cal: "
        f"t_verify={t_verify_base:.4f}, t_block={t_block_base:.4f} (Val-Cal cost: ${cal_fit_cost:,.2f})"
    )

    dec_val_global = predict_decisions_global(cal_val_eval, t_verify_base, t_block_base)
    dec_val_aware = predict_decisions_amount_aware(cal_val_eval, amt_val_eval, base_policy)

    eval_global = evaluate_policy(dec_val_global, y_val_eval, amt_val_eval, base_policy)
    eval_aware = evaluate_policy(dec_val_aware, y_val_eval, amt_val_eval, base_policy)

    for label, stats in [("Global Cutoffs (Baseline)", eval_global), ("Amount-Aware Expected Cost", eval_aware)]:
        print(
            f"\n  [{label}]\n"
            f"    Total Realized Cost : ${stats['total_realized_cost']:,.2f} "
            f"(Savings vs Approve-All: ${stats['net_savings']:,.2f})\n"
            f"    Fraud $ Missed      : ${stats['fraud_dollars_missed']:,.2f} "
            f"(Dollar Recall: {stats['dollar_fraud_recall_pct']:.2f}%)\n"
            f"    Genuine Blocked     : {stats['genuine_blocked_count']:,d} ({stats['genuine_blocked_pct']:.3f}%)\n"
            f"    Genuine Verified    : {stats['genuine_verified_count']:,d} ({stats['genuine_verified_pct']:.3f}%)\n"
            f"    Decision Mix        : Approve {stats['approve_rate_pct']:.2f}% | "
            f"Verify {stats['verify_rate_pct']:.2f}% | Block {stats['block_rate_pct']:.2f}%"
        )

    if eval_aware["total_realized_cost"] < eval_global["total_realized_cost"]:
        locked_policy_mode = "amount_aware"
        savings_gain = round(eval_global["total_realized_cost"] - eval_aware["total_realized_cost"], 2)
        print(f"\n--> WINNER on Val-Eval: amount_aware (saves ${savings_gain:,.2f} more than global cutoffs)")
    else:
        locked_policy_mode = "global_thresholds"
        print("\n--> WINNER on Val-Eval: global_thresholds (amount-aware did not beat baseline; keeping simpler rule)")

    print("\n=== Sensitivity Sweep on Val-Eval ===")
    sweep_rows = run_sensitivity_sweep(
        cal_val_cal, y_val_cal, amt_val_cal,
        cal_val_eval, y_val_eval, amt_val_eval,
        base_policy,
    )
    print(f"  {'Scenario':30s} | {'Global $':>11s} | {'Amt-Aware $':>11s} | {'Advantage':>10s} | Winner")
    for sr in sweep_rows:
        print(
            f"  {sr['scenario']:30s} | ${sr['global_cost']:10,.2f} | ${sr['amount_aware_cost']:10,.2f} "
            f"| ${sr['amount_aware_advantage']:+9,.2f} | {sr['winner']}"
        )

    # ------------------------------------------------------------------
    # Single Final Check on Untouched 15% Test Set
    # ------------------------------------------------------------------
    print("\n=== Final One-Time Evaluation on Untouched 15% Test Set ===")
    X_test = apply_feature_schema(test_df, APP_FEATURES, cat_levels)
    y_test = test_df["isFraud"].to_numpy(dtype=np.int64)
    amt_test = test_df["TransactionAmt"].to_numpy(dtype=np.float64)

    raw_test = final_model.predict_proba(X_test)[:, 1]
    cal_test = apply_calibrator(raw_test, best_calibrator)

    test_pr_auc = round(float(average_precision_score(y_test, cal_test)), 5)
    test_roc_auc = round(float(roc_auc_score(y_test, cal_test)), 5)
    test_cal_metrics = evaluate_calibration(cal_test, y_test)
    test_rel_table = build_reliability_table(cal_test, y_test)

    dec_test_global = predict_decisions_global(cal_test, t_verify_base, t_block_base)
    dec_test_aware = predict_decisions_amount_aware(cal_test, amt_test, base_policy)
    test_eval_global = evaluate_policy(dec_test_global, y_test, amt_test, base_policy)
    test_eval_aware = evaluate_policy(dec_test_aware, y_test, amt_test, base_policy)
    test_locked_eval = test_eval_aware if locked_policy_mode == "amount_aware" else test_eval_global

    print(
        f"  Test PR-AUC : {test_pr_auc:.5f} | Test ROC-AUC : {test_roc_auc:.5f}\n"
        f"  Test Brier  : {test_cal_metrics['brier']:.6f} | Test ECE : {test_cal_metrics['ece']:.6f}\n"
        f"  Locked Policy ({locked_policy_mode}) Test Realized Cost : ${test_locked_eval['total_realized_cost']:,.2f} "
        f"(Net Savings: ${test_locked_eval['net_savings']:,.2f})\n"
        f"  Baseline Global Cutoffs Test Realized Cost              : ${test_eval_global['total_realized_cost']:,.2f} "
        f"(Net Savings: ${test_eval_global['net_savings']:,.2f})\n"
        f"  Test Dollar Fraud Recall ({locked_policy_mode})         : {test_locked_eval['dollar_fraud_recall_pct']:.2f}% "
        f"| Genuine Blocked: {test_locked_eval['genuine_blocked_count']:,d} ({test_locked_eval['genuine_blocked_pct']:.3f}%)"
    )

    # ------------------------------------------------------------------
    # Save Native LightGBM Booster + Plain JSON Artifacts (Zero joblib)
    # ------------------------------------------------------------------
    final_model.booster_.save_model(str(MODEL_TXT_PATH))

    # Sanity-check exact numerical parity after reloading from native text file
    reloaded_booster = lgb.Booster(model_file=str(MODEL_TXT_PATH))
    reloaded_sample = reloaded_booster.predict(X_test.iloc[:200])
    if not np.allclose(reloaded_sample, raw_test[:200], atol=1e-6):
        raise RuntimeError("Native LightGBM booster reload check failed!")
    print(f"\nSaved native booster -> {MODEL_TXT_PATH} (reload parity PASSED)")

    updated_policy = copy.deepcopy(base_policy)
    updated_policy["active_policy"] = locked_policy_mode
    updated_policy["baseline_thresholds"] = {
        "t_verify": t_verify_base,
        "t_block": t_block_base,
    }
    with open(DEFAULT_POLICY_PATH, "w", encoding="utf-8") as f:
        json.dump(updated_policy, f, indent=2)

    artifacts = {
        "model_version": "2.0.0",
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "features": APP_FEATURES,
        "cat_cols": best_cat_cols,
        "cat_levels": cat_levels,
        "selected_id_treatment": best_id_label,
        "selected_tuning_config": best_cfg_name,
        "lgb_params": {**best_params, "n_estimators": final_n_estimators},
        "calibrator": best_calibrator,
        "cost_policy": updated_policy,
        "metrics": {
            "stage21_id_ablation": id_results,
            "stage23_cv_tuning": {k: {mk: mv for mk, mv in v.items() if mk != "params"} for k, v in tuning_results.items()},
            "stage24_val_eval_calibration": cal_eval_summary,
            "stage24_val_eval_reliability": rel_table_val_eval,
            "stage25_val_eval_global": eval_global,
            "stage25_val_eval_amount_aware": eval_aware,
            "stage25_sensitivity_sweep": sweep_rows,
            "test_pr_auc": test_pr_auc,
            "test_roc_auc": test_roc_auc,
            "test_calibration": test_cal_metrics,
            "test_reliability": test_rel_table,
            "test_policy_global": test_eval_global,
            "test_policy_amount_aware": test_eval_aware,
        },
    }
    with open(ARTIFACTS_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(artifacts, f, indent=2)

    print(f"Saved JSON artifacts -> {ARTIFACTS_JSON_PATH}")
    print(f"Updated policy file  -> {DEFAULT_POLICY_PATH}")
    print(f"\nTotal training & evaluation time: {time.perf_counter() - t_start:.1f}s")


if __name__ == "__main__":
    main()