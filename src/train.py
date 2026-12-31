from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.calibration import (  # noqa: E402
    apply_calibrator,
    build_reliability_table,
    evaluate_calibration,
    fit_platt_calibrator,
)
from src.decision import (  # noqa: E402
    evaluate_policy,
    fit_global_cost_thresholds,
    load_cost_policy,
    predict_decisions_amount_aware,
    predict_decisions_global,
)
from src.features import (  # noqa: E402
    APP_FEATURES,
    BASE_CAT_COLS,
    ID_CODE_COLS,
    add_engineered_features,
    apply_feature_schema,
    fit_category_levels,
)

DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
CONFIG_PATH = BASE_DIR / "config" / "cost_policy.json"


def _load_merged_data() -> pd.DataFrame:
    tx = pd.read_csv(DATA_DIR / "train_transaction.csv")
    idn = pd.read_csv(DATA_DIR / "train_identity.csv")
    df = tx.merge(idn, on="TransactionID", how="left")
    return df.sort_values("TransactionDT", kind="mergesort").reset_index(drop=True)


def _expanding_cv_splits(n_rows: int, n_folds: int = 3) -> list[tuple[np.ndarray, np.ndarray]]:
    fold_size = n_rows // (n_folds + 1)
    splits: list[tuple[np.ndarray, np.ndarray]] = []
    for k in range(1, n_folds + 1):
        tr_end = fold_size * k
        va_end = n_rows if k == n_folds else fold_size * (k + 1)
        splits.append((np.arange(0, tr_end), np.arange(tr_end, va_end)))
    return splits


def _train_lgb_booster(
    X_tr: pd.DataFrame,
    y_tr: np.ndarray,
    X_va: pd.DataFrame,
    y_va: np.ndarray,
    cat_cols: list[str],
    params: dict[str, Any],
    num_boost_round: int = 1200,
) -> lgb.Booster:
    tr_data = lgb.Dataset(X_tr, label=y_tr, categorical_feature=cat_cols, free_raw_data=False)
    va_data = lgb.Dataset(X_va, label=y_va, categorical_feature=cat_cols, reference=tr_data, free_raw_data=False)
    return lgb.train(
        params,
        tr_data,
        num_boost_round=num_boost_round,
        valid_sets=[va_data],
        callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=False)],
    )


def _build_missed_fraud_table(
    df_eval: pd.DataFrame,
    probs: np.ndarray,
    decisions: np.ndarray,
) -> pd.DataFrame:
    bins = [0.0, 50.0, 150.0, 500.0, 1500.0, float("inf")]
    labels = ["<$50", "$50-$150", "$150-$500", "$500-$1.5k", "$1.5k+"]
    fraud_mask = df_eval["isFraud"].to_numpy(dtype=np.int64) == 1
    missed_mask = fraud_mask & (decisions == "Approve")

    work = pd.DataFrame(
        {
            "ProductCD": df_eval["ProductCD"].fillna("MISSING").astype(str).to_numpy(),
            "amt_bucket": pd.cut(
                df_eval["TransactionAmt"].to_numpy(dtype=np.float64),
                bins=bins,
                labels=labels,
                right=False,
            ),
            "is_fraud": fraud_mask.astype(int),
            "missed_cnt": missed_mask.astype(int),
            "missed_usd": np.where(missed_mask, df_eval["TransactionAmt"].to_numpy(dtype=np.float64), 0.0),
            "mean_prob": probs,
        }
    )
    fraud_only = work[work["is_fraud"] == 1]
    grouped = (
        fraud_only.groupby(["ProductCD", "amt_bucket"], observed=False)
        .agg(
            fraud_tx=("is_fraud", "count"),
            missed_tx=("missed_cnt", "sum"),
            missed_usd=("missed_usd", "sum"),
            mean_risk_pct=("mean_prob", lambda s: round(float(np.mean(s)) * 100.0, 2)),
        )
        .reset_index()
    )
    grouped["miss_rate_pct"] = np.where(
        grouped["fraud_tx"] > 0,
        np.round(grouped["missed_tx"] / grouped["fraud_tx"] * 100.0, 1),
        0.0,
    )
    grouped["missed_usd"] = grouped["missed_usd"].round(2)
    return grouped.sort_values("missed_usd", ascending=False).reset_index(drop=True)


def run_training() -> None:
    t0 = time.perf_counter()
    df = _load_merged_data()
    df = add_engineered_features(df)

    n = len(df)
    train_end = int(n * 0.70)
    val_end = int(n * 0.85)
    val_mid = train_end + (val_end - train_end) // 2

    train_df = df.iloc[:train_end].reset_index(drop=True)
    val_cal_df = df.iloc[train_end:val_mid].reset_index(drop=True)
    val_eval_df = df.iloc[val_mid:val_end].reset_index(drop=True)
    test_df = df.iloc[val_end:].reset_index(drop=True)

    cat_cols = [c for c in (BASE_CAT_COLS + ID_CODE_COLS) if c in APP_FEATURES]
    cat_levels = fit_category_levels(train_df, cat_cols)

    X_train = apply_feature_schema(train_df, APP_FEATURES, cat_levels)
    y_train = train_df["isFraud"].to_numpy(dtype=np.int64)
    X_val_cal = apply_feature_schema(val_cal_df, APP_FEATURES, cat_levels)
    y_val_cal = val_cal_df["isFraud"].to_numpy(dtype=np.int64)
    X_val_eval = apply_feature_schema(val_eval_df, APP_FEATURES, cat_levels)
    y_val_eval = val_eval_df["isFraud"].to_numpy(dtype=np.int64)
    X_test = apply_feature_schema(test_df, APP_FEATURES, cat_levels)
    y_test = test_df["isFraud"].to_numpy(dtype=np.int64)

    candidates = {
        "cfg1_baseline_reg": {
            "objective": "binary",
            "metric": "average_precision",
            "learning_rate": 0.03,
            "num_leaves": 63,
            "min_child_samples": 50,
            "cat_smooth": 10.0,
            "cat_l2": 10.0,
            "subsample": 0.8,
            "subsample_freq": 1,
            "colsample_bytree": 0.8,
            "random_state": 42,
            "verbose": -1,
        },
        "cfg2_strong_cat_reg": {
            "objective": "binary",
            "metric": "average_precision",
            "learning_rate": 0.03,
            "num_leaves": 63,
            "min_child_samples": 100,
            "cat_smooth": 25.0,
            "cat_l2": 20.0,
            "subsample": 0.8,
            "subsample_freq": 1,
            "colsample_bytree": 0.75,
            "random_state": 42,
            "verbose": -1,
        },
    }

    splits = _expanding_cv_splits(len(train_df), n_folds=3)
    best_name, best_params, best_cv = "", {}, -1.0
    for name, params in candidates.items():
        scores = []
        for tr_idx, va_idx in splits:
            booster = _train_lgb_booster(
                X_train.iloc[tr_idx], y_train[tr_idx],
                X_train.iloc[va_idx], y_train[va_idx],
                cat_cols, params, num_boost_round=800,
            )
            preds = booster.predict(X_train.iloc[va_idx])
            scores.append(float(average_precision_score(y_train[va_idx], preds)))
        mean_ap = float(np.mean(scores))
        print(f"CV {name}: PR-AUC={mean_ap:.5f} +/- {np.std(scores):.5f}")
        if mean_ap > best_cv:
            best_cv, best_name, best_params = mean_ap, name, params

    split_idx = int(len(train_df) * 0.85)
    cv_booster = _train_lgb_booster(
        X_train.iloc[:split_idx], y_train[:split_idx],
        X_train.iloc[split_idx:], y_train[split_idx:],
        cat_cols, best_params, num_boost_round=1200,
    )
    best_iters = max(50, int(cv_booster.best_iteration or 350))

    # Single freeze retrain on full train_df
    frozen_params = {**best_params}
    frozen_params.pop("metric", None)
    tr_full = lgb.Dataset(X_train, label=y_train, categorical_feature=cat_cols, free_raw_data=False)
    frozen_booster = lgb.train(frozen_params, tr_full, num_boost_round=best_iters)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    model_path = MODELS_DIR / "app_lgb.txt"
    frozen_booster.save_model(str(model_path))

    # Platt calibration on val_cal only
    cal_raw = frozen_booster.predict(X_val_cal)
    calibrator = fit_platt_calibrator(cal_raw, y_val_cal)

    policy = load_cost_policy(CONFIG_PATH)
    cal_probs = apply_calibrator(cal_raw, calibrator)
    amt_cal = val_cal_df["TransactionAmt"].to_numpy(dtype=np.float64)
    t_verify, t_block, _ = fit_global_cost_thresholds(
        cal_probs, y_val_cal, amt_cal, policy, max_flagged_rate=0.12
    )
    policy["baseline_thresholds"] = {
        "t_verify": round(t_verify, 4),
        "t_block": round(t_block, 4),
    }

    # Policy selection on val_eval
    eval_probs = apply_calibrator(frozen_booster.predict(X_val_eval), calibrator)
    amt_eval = val_eval_df["TransactionAmt"].to_numpy(dtype=np.float64)
    global_eval = evaluate_policy(
        predict_decisions_global(eval_probs, t_verify, t_block), y_val_eval, amt_eval, policy
    )
    aware_eval = evaluate_policy(
        predict_decisions_amount_aware(eval_probs, amt_eval, policy), y_val_eval, amt_eval, policy
    )
    use_aware = (
        aware_eval["total_realized_cost"] < global_eval["total_realized_cost"]
        and aware_eval["flagged_rate_pct"] <= 12.0
    )
    policy["active_policy"] = "amount_aware" if use_aware else "global_thresholds"

    CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with CONFIG_PATH.open("w", encoding="utf-8") as f:
        json.dump(policy, f, indent=2)

    # Missed-fraud table on val_eval
    eval_decisions = (
        predict_decisions_amount_aware(eval_probs, amt_eval, policy)
        if use_aware
        else predict_decisions_global(eval_probs, t_verify, t_block)
    )
    missed_table = _build_missed_fraud_table(val_eval_df, eval_probs, eval_decisions)
    print("\nValidation Missed Fraud by ProductCD & Amount:")
    print(missed_table.to_string(index=False))

    # One-time untouched test evaluation
    test_probs = apply_calibrator(frozen_booster.predict(X_test), calibrator)
    amt_test = test_df["TransactionAmt"].to_numpy(dtype=np.float64)
    test_decisions = (
        predict_decisions_amount_aware(test_probs, amt_test, policy)
        if use_aware
        else predict_decisions_global(test_probs, t_verify, t_block)
    )
    test_policy = evaluate_policy(test_decisions, y_test, amt_test, policy)
    test_cal = evaluate_calibration(test_probs, y_test)

    artifacts = {
        "model_version": "2.0.0-frozen",
        "model_file": "app_lgb.txt",
        "selected_config": best_name,
        "cv_pr_auc": round(best_cv, 5),
        "best_iteration": best_iters,
        "features": APP_FEATURES,
        "cat_cols": cat_cols,
        "cat_levels": cat_levels,
        "calibrator": calibrator,
        "val_eval_calibration": evaluate_calibration(eval_probs, y_val_eval),
        "val_eval_reliability": build_reliability_table(eval_probs, y_val_eval),
        "val_eval_policy_global": global_eval,
        "val_eval_policy_amount_aware": aware_eval,
        "test_metrics": {
            "pr_auc": round(float(average_precision_score(y_test, test_probs)), 5),
            "roc_auc": round(float(roc_auc_score(y_test, test_probs)), 5),
            **test_cal,
            **test_policy,
        },
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }
    with (MODELS_DIR / "app_artifacts.json").open("w", encoding="utf-8") as f:
        json.dump(artifacts, f, indent=2)

    print(
        f"\nFrozen model saved ({best_name}, {best_iters} trees) | "
        f"Policy={policy['active_policy']} | Test PR-AUC={artifacts['test_metrics']['pr_auc']:.5f} | "
        f"Test Savings=${test_policy['net_savings']:,.2f}"
    )


if __name__ == "__main__":
    run_training()