from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
import shap
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.calibration import (  # noqa: E402
    apply_calibrator,
    build_reliability_table,
    evaluate_calibration,
    select_best_calibrator,
)
from src.decision import (  # noqa: E402
    evaluate_policy,
    fit_constrained_amount_aware_friction,
    fit_global_cost_thresholds,
    load_cost_policy,
    predict_decisions_amount_aware,
    predict_decisions_global,
)
from src.features import (  # noqa: E402
    APP_FEATURES,
    BASE_CAT_COLS,
    GATEWAY_FEATURES,
    ID_CODE_COLS,
    RAW_APP_FEATURES,
    V2_APP_FEATURES,
    V3_APP_FEATURES,
    add_engineered_features,
    apply_feature_schema,
    fit_category_levels,
)

warnings.filterwarnings(
    "ignore",
    message="LightGBM binary classifier with TreeExplainer shap values output has changed*",
)

DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
CONFIG_PATH = BASE_DIR / "config" / "cost_policy.json"

OFFLINE_VESTA_CANDIDATES: list[str] = [
    "dist2",
    *[f"C{i}" for i in range(1, 15)],
    *[f"D{i}" for i in range(1, 16)],
]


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


def _recall_at_fpr(y_true: np.ndarray, probs: np.ndarray, max_fpr: float) -> float:
    if len(np.unique(y_true)) < 2:
        return 0.0
    fpr, tpr, _ = roc_curve(y_true, probs)
    mask = fpr <= max_fpr
    return float(np.max(tpr[mask])) if np.any(mask) else 0.0


def _score_stage(
    stage_id: str,
    label: str,
    deployable: bool,
    feature_count: int,
    y_val_eval: np.ndarray,
    probs_val_eval: np.ndarray,
    y_test: np.ndarray,
    probs_test: np.ndarray,
) -> dict[str, Any]:
    return {
        "stage_id": stage_id,
        "model": label,
        "deployable": deployable,
        "features": int(feature_count),
        "val_pr_auc": round(float(average_precision_score(y_val_eval, probs_val_eval)), 5),
        "val_roc_auc": round(float(roc_auc_score(y_val_eval, probs_val_eval)), 5),
        "test_pr_auc": round(float(average_precision_score(y_test, probs_test)), 5),
        "test_roc_auc": round(float(roc_auc_score(y_test, probs_test)), 5),
        "test_recall_at_1pct_fpr": round(_recall_at_fpr(y_test, probs_test, 0.01) * 100.0, 2),
        "test_recall_at_5pct_fpr": round(_recall_at_fpr(y_test, probs_test, 0.05) * 100.0, 2),
    }


def _train_lr_baseline(
    train_df: pd.DataFrame,
    val_eval_df: pd.DataFrame,
    test_df: pd.DataFrame,
    features: list[str],
    cat_cols: list[str],
) -> tuple[np.ndarray, np.ndarray]:
    num_cols = [c for c in features if c not in cat_cols]
    X_tr = train_df[features].copy()
    X_va = val_eval_df[features].copy()
    X_te = test_df[features].copy()
    for c in cat_cols:
        X_tr[c] = X_tr[c].astype(str).replace({"nan": "MISSING", "None": "MISSING"})
        X_va[c] = X_va[c].astype(str).replace({"nan": "MISSING", "None": "MISSING"})
        X_te[c] = X_te[c].astype(str).replace({"nan": "MISSING", "None": "MISSING"})
    for c in num_cols:
        X_tr[c] = pd.to_numeric(X_tr[c], errors="coerce")
        X_va[c] = pd.to_numeric(X_va[c], errors="coerce")
        X_te[c] = pd.to_numeric(X_te[c], errors="coerce")

    prep = ColumnTransformer(
        [
            ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num_cols),
            ("cat", Pipeline([("imp", SimpleImputer(strategy="constant", fill_value="MISSING")), ("ohe", OneHotEncoder(handle_unknown="ignore", min_frequency=15))]), cat_cols),
        ]
    )
    pipe = Pipeline(
        [
            ("prep", prep),
            ("clf", LogisticRegression(max_iter=500, class_weight="balanced", random_state=42)),
        ]
    )
    pipe.fit(X_tr, train_df["isFraud"].to_numpy(dtype=np.int64))
    return pipe.predict_proba(X_va)[:, 1], pipe.predict_proba(X_te)[:, 1]


def _train_lgb_stage(
    train_df: pd.DataFrame,
    val_eval_df: pd.DataFrame,
    test_df: pd.DataFrame,
    features: list[str],
    cat_candidates: list[str],
    params: dict[str, Any],
    num_boost_round: int = 1000,
) -> tuple[lgb.Booster, dict[str, list[str]], np.ndarray, np.ndarray]:
    cat_cols = [c for c in cat_candidates if c in features]
    cat_levels = fit_category_levels(train_df, cat_cols)
    X_tr = apply_feature_schema(train_df, features, cat_levels)
    y_tr = train_df["isFraud"].to_numpy(dtype=np.int64)
    X_va = apply_feature_schema(val_eval_df, features, cat_levels)
    X_te = apply_feature_schema(test_df, features, cat_levels)

    split_idx = int(len(train_df) * 0.85)
    es_booster = _train_lgb_booster(
        X_tr.iloc[:split_idx],
        y_tr[:split_idx],
        X_tr.iloc[split_idx:],
        y_tr[split_idx:],
        cat_cols,
        params,
        num_boost_round=num_boost_round,
    )
    best_iters = max(25, int(es_booster.best_iteration or 250))

    frozen_params = {**params}
    frozen_params.pop("metric", None)
    tr_full = lgb.Dataset(X_tr, label=y_tr, categorical_feature=cat_cols, free_raw_data=False)
    booster = lgb.train(frozen_params, tr_full, num_boost_round=best_iters)
    return booster, cat_levels, booster.predict(X_va), booster.predict(X_te)


def _write_ablation_report(
    output_path: Path,
    ablation_rows: list[dict[str, Any]],
    cal_rows: list[dict[str, Any]],
    policy_rows: list[dict[str, Any]],
    latency: dict[str, float],
) -> None:
    lines = [
        "# FraudGuard — Ablation, Calibration & Policy Evaluation Report",
        "",
        "## 1. Progressive Feature & Model Ablation",
        "| Stage | Deployable | Features | Val PR-AUC | Test PR-AUC | Test ROC-AUC | Recall @ 1% FPR | Recall @ 5% FPR |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in ablation_rows:
        dep = "Yes" if r["deployable"] else "Offline Ref"
        lines.append(
            f"| {r['model']} | {dep} | {r['features']} | `{r['val_pr_auc']:.5f}` | `{r['test_pr_auc']:.5f}` | `{r['test_roc_auc']:.5f}` | `{r['test_recall_at_1pct_fpr']:.2f}%` | `{r['test_recall_at_5pct_fpr']:.2f}%` |"
        )

    lines += [
        "",
        "## 2. Calibration Comparison (`val_cal` -> `val_eval`)",
        "| Method | Selected | Brier | Log-Loss | ECE | Val-Eval PR-AUC |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for c in cal_rows:
        sel = "**Yes**" if c["selected"] else "No"
        lines.append(
            f"| {c['method']} | {sel} | `{c['brier']:.6f}` | `{c['log_loss']:.6f}` | `{c['ece']:.6f}` | `{c['pr_auc']:.5f}` |"
        )

    lines += [
        "",
        "## 3. Cost-Policy Comparison (`Test` Set under Unified Economics)",
        "| Policy | Constrained (<=12%) | Flagged % | Genuine Blocked | Dollar Recall % | Net Savings ($) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for p in policy_rows:
        con = "Yes" if p["constrained"] else "No"
        lines.append(
            f"| {p['policy']} | {con} | `{p['flagged_rate_pct']:.2f}%` | `{p['genuine_blocked_count']}` | `{p['dollar_recall_pct']:.2f}%` | `${p['net_savings']:,.2f}` |"
        )

    lines += [
        "",
        f"**Single-Transaction Inference + SHAP Latency:** `p50 = {latency['p50_ms']:.2f} ms`, `p95 = {latency['p95_ms']:.2f} ms`",
    ]
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_training(
    df_override: pd.DataFrame | None = None,
    models_dir: Path | None = None,
    config_path: Path | None = None,
    num_boost_round: int = 1200,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    target_models_dir = models_dir or MODELS_DIR
    target_config_path = config_path or CONFIG_PATH

    df = df_override.sort_values("TransactionDT", kind="mergesort").reset_index(drop=True) if df_override is not None else _load_merged_data()
    df = add_engineered_features(df)

    n = len(df)
    train_end = int(n * 0.70)
    val_end = int(n * 0.85)
    val_mid = train_end + (val_end - train_end) // 2

    train_df = df.iloc[:train_end].reset_index(drop=True)
    val_cal_df = df.iloc[train_end:val_mid].reset_index(drop=True)
    val_eval_df = df.iloc[val_mid:val_end].reset_index(drop=True)
    test_df = df.iloc[val_end:].reset_index(drop=True)

    y_train = train_df["isFraud"].to_numpy(dtype=np.int64)
    y_val_cal = val_cal_df["isFraud"].to_numpy(dtype=np.int64)
    y_val_eval = val_eval_df["isFraud"].to_numpy(dtype=np.int64)
    y_test = test_df["isFraud"].to_numpy(dtype=np.int64)

    base_lgb_params: dict[str, Any] = {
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
    }

    # --- Progressive Ablation Stages ---
    raw_cats = [c for c in (BASE_CAT_COLS + ID_CODE_COLS) if c in RAW_APP_FEATURES]
    v2_cats = [c for c in (BASE_CAT_COLS + ID_CODE_COLS) if c in V2_APP_FEATURES]
    v3_cats = [c for c in (BASE_CAT_COLS + ID_CODE_COLS) if c in V3_APP_FEATURES]
    has_gateway = any(col in df.columns for col in GATEWAY_FEATURES)
    champion_features = APP_FEATURES if has_gateway else V3_APP_FEATURES
    champion_cats = [c for c in (BASE_CAT_COLS + ID_CODE_COLS) if c in champion_features]

    ablation_rows: list[dict[str, Any]] = []

    # Stage 0: Logistic Regression baseline on 14 raw checkout fields
    lr_val, lr_test = _train_lr_baseline(train_df, val_eval_df, test_df, RAW_APP_FEATURES, raw_cats)
    ablation_rows.append(
        _score_stage("stage_0_lr_raw", "Logistic Regression (Raw Checkout)", True, len(RAW_APP_FEATURES), y_val_eval, lr_val, y_test, lr_test)
    )

    # Stage 1: LightGBM on 14 raw checkout fields
    _, _, lgb_raw_val, lgb_raw_test = _train_lgb_stage(
        train_df, val_eval_df, test_df, RAW_APP_FEATURES, raw_cats, base_lgb_params, num_boost_round=num_boost_round
    )
    ablation_rows.append(
        _score_stage("stage_1_lgb_raw", "LightGBM (Raw Checkout)", True, len(RAW_APP_FEATURES), y_val_eval, lgb_raw_val, y_test, lgb_raw_test)
    )

    # Stage 2: LightGBM v2 (23 features: raw + primary card_group velocity)
    _, _, lgb_v2_val, lgb_v2_test = _train_lgb_stage(
        train_df, val_eval_df, test_df, V2_APP_FEATURES, v2_cats, base_lgb_params, num_boost_round=num_boost_round
    )
    ablation_rows.append(
        _score_stage("stage_2_lgb_v2", "LightGBM v2 (+Card Velocity)", True, len(V2_APP_FEATURES), y_val_eval, lgb_v2_val, y_test, lgb_v2_test)
    )

    # Stage 3: LightGBM v3 (51 features: pruned behavioral, fallback, tenure & cross-entity)
    reg_v3_params = {
        **base_lgb_params,
        "num_leaves": 47,
        "min_child_samples": 120,
        "cat_smooth": 30.0,
        "cat_l2": 25.0,
        "colsample_bytree": 0.65,
        "reg_lambda": 5.0,
    }
    _, _, lgb_v3_val, lgb_v3_test = _train_lgb_stage(
        train_df, val_eval_df, test_df, V3_APP_FEATURES, v3_cats, reg_v3_params, num_boost_round=num_boost_round
    )
    ablation_rows.append(
        _score_stage("stage_3_lgb_v3", "LightGBM v3 (+Cross-Entity & Tenure)", True, len(V3_APP_FEATURES), y_val_eval, lgb_v3_val, y_test, lgb_v3_test)
    )

    # Stage 4: Champion Deployable Model (+Real-Time Gateway AVS & Distance signals)
    cat_levels = fit_category_levels(train_df, champion_cats)
    X_train_ch = apply_feature_schema(train_df, champion_features, cat_levels)
    X_val_cal_ch = apply_feature_schema(val_cal_df, champion_features, cat_levels)
    X_val_eval_ch = apply_feature_schema(val_eval_df, champion_features, cat_levels)
    X_test_ch = apply_feature_schema(test_df, champion_features, cat_levels)

    # Stronger regularization candidates (avoid 95-leaf overfitting on high-cardinality IDs)
    candidates = {
        "cfg_reg_31": {
            **base_lgb_params,
            "num_leaves": 31,
            "min_child_samples": 150,
            "cat_smooth": 35.0,
            "cat_l2": 30.0,
            "colsample_bytree": 0.65,
            "reg_lambda": 5.0,
        },
        "cfg_reg_47": {
            **reg_v3_params,
        },
        "cfg_reg_63": {
            **base_lgb_params,
        },
    }

    splits = _expanding_cv_splits(len(train_df), n_folds=3)
    best_name, best_params, best_cv = "", {}, -1.0
    for name, params in candidates.items():
        scores = []
        for tr_idx, va_idx in splits:
            booster = _train_lgb_booster(
                X_train_ch.iloc[tr_idx],
                y_train[tr_idx],
                X_train_ch.iloc[va_idx],
                y_train[va_idx],
                champion_cats,
                params,
                num_boost_round=min(num_boost_round, 800),
            )
            preds = booster.predict(X_train_ch.iloc[va_idx])
            scores.append(float(average_precision_score(y_train[va_idx], preds)))
        mean_ap = float(np.mean(scores))
        print(f"CV {name}: PR-AUC={mean_ap:.5f} +/- {np.std(scores):.5f}")
        if mean_ap > best_cv:
            best_cv, best_name, best_params = mean_ap, name, params

    split_idx = int(len(train_df) * 0.85)
    cv_booster = _train_lgb_booster(
        X_train_ch.iloc[:split_idx],
        y_train[:split_idx],
        X_train_ch.iloc[split_idx:],
        y_train[split_idx:],
        champion_cats,
        best_params,
        num_boost_round=num_boost_round,
    )
    best_iters = max(25, int(cv_booster.best_iteration or 350))

    frozen_params = {**best_params}
    frozen_params.pop("metric", None)
    tr_full = lgb.Dataset(X_train_ch, label=y_train, categorical_feature=champion_cats, free_raw_data=False)
    frozen_booster = lgb.train(frozen_params, tr_full, num_boost_round=best_iters)

    target_models_dir.mkdir(parents=True, exist_ok=True)
    frozen_booster.save_model(str(target_models_dir / "app_lgb.txt"))

    raw_cal = frozen_booster.predict(X_val_cal_ch)
    raw_eval = frozen_booster.predict(X_val_eval_ch)
    raw_test = frozen_booster.predict(X_test_ch)

    if has_gateway:
        ablation_rows.append(
            _score_stage(
                "stage_4_lgb_v4_gateway",
                f"LightGBM v4 (+Gateway AVS/Dist, {best_name})",
                True,
                len(champion_features),
                y_val_eval,
                raw_eval,
                y_test,
                raw_test,
            )
        )

    # Optional Stage 5: Offline Vesta ceiling benchmark (batch-only C/D/dist2)
    offline_extras = [c for c in OFFLINE_VESTA_CANDIDATES if c in df.columns]
    if offline_extras:
        offline_feats = champion_features + offline_extras
        _, _, off_val, off_test = _train_lgb_stage(
            train_df, val_eval_df, test_df, offline_feats, champion_cats, best_params, num_boost_round=min(num_boost_round, 800)
        )
        ablation_rows.append(
            _score_stage(
                "stage_5_offline_ref",
                "LightGBM Offline Ref (+Vesta C1-C14, D1-D15)",
                False,
                len(offline_feats),
                y_val_eval,
                off_val,
                y_test,
                off_test,
            )
        )

    # --- Calibration Comparison & Selection ---
    calibrator, cal_comparison = select_best_calibrator(raw_cal, y_val_cal, raw_eval, y_val_eval)
    cal_probs = apply_calibrator(raw_cal, calibrator)
    eval_probs = apply_calibrator(raw_eval, calibrator)
    test_probs = apply_calibrator(raw_test, calibrator)

    # --- Policy Selection under Unified Operational Budget (<=12% flagged rate) ---
    policy = load_cost_policy(target_config_path)
    max_flagged = float(policy.get("max_flagged_rate", 0.12))
    amt_cal = val_cal_df["TransactionAmt"].to_numpy(dtype=np.float64)
    amt_eval = val_eval_df["TransactionAmt"].to_numpy(dtype=np.float64)
    amt_test = test_df["TransactionAmt"].to_numpy(dtype=np.float64)

    t_verify, t_block, _ = fit_global_cost_thresholds(
        cal_probs, y_val_cal, amt_cal, policy, max_flagged_rate=max_flagged
    )
    v_friction = fit_constrained_amount_aware_friction(
        cal_probs, amt_cal, policy, max_flagged_rate=max_flagged
    )

    policy["baseline_thresholds"] = {"t_verify": round(t_verify, 4), "t_block": round(t_block, 4)}
    policy["V_friction"] = v_friction
    policy["max_flagged_rate"] = max_flagged

    global_eval = evaluate_policy(
        predict_decisions_global(eval_probs, t_verify, t_block), y_val_eval, amt_eval, policy
    )
    constrained_aware_eval = evaluate_policy(
        predict_decisions_amount_aware(eval_probs, amt_eval, policy), y_val_eval, amt_eval, policy
    )
    unconstrained_aware_eval = evaluate_policy(
        predict_decisions_amount_aware(eval_probs, amt_eval, {**policy, "V_friction": 0.0}),
        y_val_eval,
        amt_eval,
        policy,
    )

    aware_within_budget = constrained_aware_eval["flagged_rate_pct"] <= (max_flagged * 100.0 + 1.5)
    use_aware = aware_within_budget and (
        constrained_aware_eval["total_realized_cost"] <= global_eval["total_realized_cost"]
    )
    policy["active_policy"] = "amount_aware" if use_aware else "global_thresholds"

    target_config_path.parent.mkdir(parents=True, exist_ok=True)
    with target_config_path.open("w", encoding="utf-8") as f:
        json.dump(policy, f, indent=2)

    test_approve_all = evaluate_policy(
        np.full(len(y_test), "Approve", dtype=object), y_test, amt_test, policy
    )
    test_global = evaluate_policy(
        predict_decisions_global(test_probs, t_verify, t_block), y_test, amt_test, policy
    )
    test_aware_constrained = evaluate_policy(
        predict_decisions_amount_aware(test_probs, amt_test, policy), y_test, amt_test, policy
    )
    test_aware_unconstrained = evaluate_policy(
        predict_decisions_amount_aware(test_probs, amt_test, {**policy, "V_friction": 0.0}),
        y_test,
        amt_test,
        policy,
    )

    policy_comparison = [
        {"policy": "Approve All (Baseline)", "constrained": True, **test_approve_all},
        {"policy": f"Global Thresholds (<= {int(max_flagged*100)}% cap)", "constrained": True, **test_global},
        {"policy": f"Amount-Aware Constrained (V=${v_friction:.2f})", "constrained": True, **test_aware_constrained},
        {"policy": "Amount-Aware Unconstrained (Ref)", "constrained": False, **test_aware_unconstrained},
    ]

    test_policy = test_aware_constrained if use_aware else test_global
    test_cal = evaluate_calibration(test_probs, y_test)

    gains = frozen_booster.feature_importance(importance_type="gain")
    top_importances = sorted(
        [{"feature": f, "gain": round(float(g), 2)} for f, g in zip(champion_features, gains)],
        key=lambda item: item["gain"],
        reverse=True,
    )[:15]

    explainer = shap.TreeExplainer(frozen_booster)
    sample_n = min(60, len(X_test_ch))
    latencies: list[float] = []
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message=r".*LightGBM binary classifier with TreeExplainer shap values output has changed.*",
            category=UserWarning,
        )
        for idx in range(sample_n):
            row_df = X_test_ch.iloc[[idx]]
            ts_start = time.perf_counter()
            _ = frozen_booster.predict(row_df)
            _ = explainer.shap_values(row_df)
            latencies.append((time.perf_counter() - ts_start) * 1000.0)
    latency_stats = {
        "p50_ms": round(float(np.percentile(latencies, 50)), 2) if latencies else 0.0,
        "p95_ms": round(float(np.percentile(latencies, 95)), 2) if latencies else 0.0,
    }

    _write_ablation_report(
        target_models_dir / "ablation_report.md",
        ablation_rows,
        cal_comparison,
        policy_comparison,
        latency_stats,
    )

    artifacts = {
        "model_version": "4.0.0-frozen",
        "model_file": "app_lgb.txt",
        "selected_config": best_name,
        "cv_pr_auc": round(best_cv, 5),
        "best_iteration": best_iters,
        "features": champion_features,
        "cat_cols": champion_cats,
        "cat_levels": cat_levels,
        "calibrator": calibrator,
        "calibration_comparison": cal_comparison,
        "val_eval_calibration": evaluate_calibration(eval_probs, y_val_eval),
        "val_eval_reliability": build_reliability_table(eval_probs, y_val_eval),
        "val_eval_policy_global": global_eval,
        "val_eval_policy_amount_aware": constrained_aware_eval,
        "val_eval_policy_amount_aware_unconstrained": unconstrained_aware_eval,
        "ablation_study": ablation_rows,
        "policy_comparison": policy_comparison,
        "top_feature_importances": top_importances,
        "latency_ms": latency_stats,
        "test_metrics": {
            "pr_auc": round(float(average_precision_score(y_test, test_probs)), 5),
            "roc_auc": round(float(roc_auc_score(y_test, test_probs)), 5),
            **test_cal,
            **test_policy,
        },
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }
    with (target_models_dir / "app_artifacts.json").open("w", encoding="utf-8") as f:
        json.dump(artifacts, f, indent=2)

    print(
        f"\nChampion saved ({best_name}, {best_iters} trees, {len(champion_features)} features) | "
        f"Calibrator={calibrator['method']} | Policy={policy['active_policy']} (V=${v_friction:.2f}) | "
        f"Test PR-AUC={artifacts['test_metrics']['pr_auc']:.5f} | "
        f"Flagged={test_policy['flagged_rate_pct']:.2f}% | Net Savings=${test_policy['net_savings']:,.2f}"
    )
    return artifacts


if __name__ == "__main__":
    run_training()