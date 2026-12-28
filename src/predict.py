from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable, Optional

import lightgbm as lgb
import numpy as np
import pandas as pd
import shap

from src.calibration import apply_calibrator
from src.decision import decide_transaction
from src.features import (
    ENGINEERED_FEATURES,
    apply_feature_schema,
    compute_single_tx_features,
)

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "models" / "app_lgb.txt"
ARTIFACTS_PATH = BASE_DIR / "models" / "app_artifacts.json"

with open(ARTIFACTS_PATH, "r", encoding="utf-8") as _f:
    ARTIFACTS: dict[str, Any] = json.load(_f)

BOOSTER = lgb.Booster(model_file=str(MODEL_PATH))
EXPLAINER = shap.TreeExplainer(BOOSTER)

FEATURES: list[str] = ARTIFACTS["features"]
CAT_LEVELS: dict[str, list[str]] = ARTIFACTS["cat_levels"]
CALIBRATOR: dict[str, Any] = ARTIFACTS["calibrator"]
COST_POLICY: dict[str, Any] = ARTIFACTS["cost_policy"]
MODEL_VERSION: str = ARTIFACTS.get("model_version", "2.0.0")


def _to_json_scalar(val: Any) -> Any:
    if val is None or pd.isna(val):
        return None
    if isinstance(val, np.generic):
        return val.item()
    return val


def _prepare_row(tx_data: dict[str, Any]) -> pd.DataFrame:
    row = {feat: tx_data.get(feat, np.nan) for feat in FEATURES}
    return apply_feature_schema(pd.DataFrame([row]), FEATURES, CAT_LEVELS)


def _extract_shap_row(df_row: pd.DataFrame) -> np.ndarray:
    raw_shap = EXPLAINER.shap_values(df_row)
    if isinstance(raw_shap, list):
        return np.asarray(raw_shap[1], dtype=np.float64)[0]
    arr = np.asarray(raw_shap, dtype=np.float64)
    if arr.ndim == 3:
        return arr[0, :, 1]
    return arr[0]


def predict_transaction(
    tx_data: dict[str, Any],
    top_k: int = 5,
    policy_override: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """
    Score a single transaction dictionary containing all 25 App features.
    Returns calibrated risk_score, raw_score, policy decision, expected costs, and SHAP reasons.
    """
    df_row = _prepare_row(tx_data)
    raw_prob = float(np.clip(BOOSTER.predict(df_row)[0], 0.0, 1.0))
    cal_prob = float(apply_calibrator(np.array([raw_prob]), CALIBRATOR)[0])

    policy = policy_override if policy_override is not None else COST_POLICY
    amount = float(tx_data.get("TransactionAmt") or 0.0)
    decision_info = decide_transaction(cal_prob, amount, policy)

    shap_vals = _extract_shap_row(df_row)
    order = np.argsort(np.abs(shap_vals))[::-1][:top_k]

    top_reasons: list[dict[str, Any]] = []
    for i in order:
        feat = FEATURES[i]
        s_val = float(shap_vals[i])
        top_reasons.append(
            {
                "feature": feat,
                "value": _to_json_scalar(tx_data.get(feat, None)),
                "shap_value": round(s_val, 4),
                "impact": "increases_risk" if s_val >= 0 else "decreases_risk",
            }
        )

    thresholds = policy.get("baseline_thresholds") or {}
    return {
        "model_version": MODEL_VERSION,
        "risk_score": round(cal_prob, 4),
        "raw_score": round(raw_prob, 4),
        "calibrator_method": CALIBRATOR.get("method", "none"),
        "decision": decision_info["decision"],
        "policy_mode": decision_info["policy_mode"],
        "decision_reason": decision_info["decision_reason"],
        "expected_costs": decision_info["expected_costs"],
        "expected_dollar_exposure": round(cal_prob * amount, 2),
        "thresholds": {
            "verify": thresholds.get("t_verify"),
            "block": thresholds.get("t_block"),
        },
        "top_reasons": top_reasons,
    }


def predict_from_raw_transaction(
    raw_tx: dict[str, Any],
    past_txs: Iterable[dict[str, Any]],
    top_k: int = 5,
    policy_override: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """
    Compute live past-only card history features from `past_txs`, then score the transaction.
    Used by the Stage 3 FastAPI backend to guarantee exact training-serving feature parity.
    """
    computed = compute_single_tx_features(raw_tx, past_txs)
    full_tx = {**raw_tx, **computed}
    result = predict_transaction(full_tx, top_k=top_k, policy_override=policy_override)
    result["card_group"] = computed["card_group"]
    result["computed_features"] = {
        k: _to_json_scalar(computed[k]) for k in ENGINEERED_FEATURES
    }
    return result


if __name__ == "__main__":
    past_history = [
        {
            "TransactionDT": 100000,
            "TransactionAmt": 45.0,
            "card1": 13926,
            "card2": 321.0,
            "addr1": 315.0,
            "DeviceType": "desktop",
            "DeviceInfo": "Windows",
        },
        {
            "TransactionDT": 100900,
            "TransactionAmt": 60.0,
            "card1": 13926,
            "card2": 321.0,
            "addr1": 315.0,
            "DeviceType": "desktop",
            "DeviceInfo": "Windows",
        },
    ]
    sample_raw_tx = {
        "TransactionDT": 101200,
        "TransactionAmt": 850.0,
        "ProductCD": "W",
        "card1": 13926,
        "card2": 321.0,
        "card3": 150.0,
        "card4": "visa",
        "card5": 226.0,
        "card6": "credit",
        "addr1": 315.0,
        "addr2": 87.0,
        "P_emaildomain": "gmail.com",
        "R_emaildomain": None,
        "DeviceType": "mobile",
        "DeviceInfo": "iOS Device",
    }

    print(json.dumps(predict_from_raw_transaction(sample_raw_tx, past_history), indent=2))