from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
import shap

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.calibration import apply_calibrator  # noqa: E402
from src.decision import decide_transaction, load_cost_policy  # noqa: E402
from src.features import APP_FEATURES, apply_feature_schema  # noqa: E402

MODELS_DIR = BASE_DIR / "models"
CONFIG_PATH = BASE_DIR / "config" / "cost_policy.json"

with (MODELS_DIR / "app_artifacts.json").open("r", encoding="utf-8") as f:
    ARTIFACTS: dict[str, Any] = json.load(f)

BOOSTER = lgb.Booster(model_file=str(MODELS_DIR / ARTIFACTS["model_file"]))
EXPLAINER = shap.TreeExplainer(BOOSTER)
FEATURES: list[str] = ARTIFACTS.get("features", APP_FEATURES)
CAT_LEVELS: dict[str, list[str]] = ARTIFACTS.get("cat_levels", {})
CALIBRATOR: dict[str, Any] | None = ARTIFACTS.get("calibrator")

_POLICY_CACHE: dict[str, Any] = {"mtime_ns": None, "policy": None}


def get_cached_policy() -> dict[str, Any]:
    try:
        mtime = CONFIG_PATH.stat().st_mtime_ns
    except FileNotFoundError:
        return load_cost_policy(None)
    if _POLICY_CACHE["mtime_ns"] != mtime or _POLICY_CACHE["policy"] is None:
        _POLICY_CACHE["policy"] = load_cost_policy(CONFIG_PATH)
        _POLICY_CACHE["mtime_ns"] = mtime
    return _POLICY_CACHE["policy"]


def get_model_info() -> dict[str, Any]:
    tm = ARTIFACTS.get("test_metrics", {})
    policy = get_cached_policy()
    return {
        "model_version": ARTIFACTS.get("model_version", "2.0.0"),
        "selected_config": ARTIFACTS.get("selected_config"),
        "calibrator_method": (CALIBRATOR or {}).get("method", "none"),
        "feature_count": len(FEATURES),
        "active_policy": policy.get("active_policy"),
        "roc_auc": tm.get("roc_auc"),
        "pr_auc": tm.get("pr_auc"),
        "fraud_recall_pct": tm.get("fraud_recall_pct"),
        "dollar_recall_pct": tm.get("dollar_recall_pct"),
        "net_savings": tm.get("net_savings"),
        "brier": tm.get("brier"),
        "ece": tm.get("ece"),
    }


def _extract_shap_row(shap_values: Any) -> np.ndarray:
    if isinstance(shap_values, list):
        arr = np.asarray(shap_values[-1], dtype=np.float64)
    else:
        arr = np.asarray(shap_values, dtype=np.float64)
        if arr.ndim == 3:
            arr = arr[:, :, -1]
    return arr[0]


def predict_transaction(tx: dict[str, Any], top_k: int = 5) -> dict[str, Any]:
    df_raw = pd.DataFrame([tx])
    X = apply_feature_schema(df_raw, FEATURES, CAT_LEVELS)

    raw_prob = float(np.clip(BOOSTER.predict(X)[0], 0.0, 1.0))
    cal_prob = float(np.clip(apply_calibrator(np.array([raw_prob]), CALIBRATOR)[0], 0.0, 1.0))

    policy = get_cached_policy()
    amount = float(tx.get("TransactionAmt", 0.0))
    routing = decide_transaction(cal_prob, amount, policy)

    shap_row = _extract_shap_row(EXPLAINER.shap_values(X))
    reasons: list[dict[str, Any]] = []
    for idx, feat in enumerate(FEATURES):
        val = float(shap_row[idx])
        raw_val = tx.get(feat)
        if pd.isna(raw_val) if raw_val is not None else True:
            raw_val = None
        reasons.append(
            {
                "feature": feat,
                "value": raw_val,
                "contribution": round(val, 4),
                "shap_value": round(val, 4),
                "direction": "increases_risk" if val >= 0 else "decreases_risk",
            }
        )
    reasons.sort(key=lambda r: abs(r["shap_value"]), reverse=True)

    bt = policy.get("baseline_thresholds", {})
    return {
        "risk_score": round(cal_prob, 6),
        "raw_score": round(raw_prob, 6),
        "calibrator_method": (CALIBRATOR or {}).get("method", "none"),
        "policy_mode": routing["policy_mode"],
        "thresholds": {
            "verify": bt.get("t_verify", 0.03),
            "block": bt.get("t_block", 0.55),
        },
        "decision": routing["decision"],
        "decision_reason": routing["decision_reason"],
        "expected_dollar_exposure": routing["expected_dollar_exposure"],
        "expected_costs": routing["expected_costs"],
        "top_reasons": reasons[:top_k],
    }