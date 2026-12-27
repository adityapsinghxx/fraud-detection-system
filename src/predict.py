from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import shap

# Locate models/ relative to this file so imports work from api/ or dashboard/
BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "models" / "app_lgb_model.joblib"
ARTIFACTS_PATH = BASE_DIR / "models" / "app_artifacts.joblib"

# Load model, artifacts, and SHAP explainer once at startup
model = joblib.load(MODEL_PATH)
artifacts = joblib.load(ARTIFACTS_PATH)
explainer = shap.TreeExplainer(model)

FEATURES = artifacts["features"]
CAT_LEVELS = artifacts["cat_levels"]
T_VERIFY = float(artifacts["t_verify"])
T_BLOCK = float(artifacts["t_block"])


def _prepare_row(tx_data: dict) -> pd.DataFrame:
    """Convert a raw transaction dictionary into a 1-row DataFrame matching training dtypes."""
    row = {feat: tx_data.get(feat, np.nan) for feat in FEATURES}
    df_row = pd.DataFrame([row], columns=FEATURES)

    for col in FEATURES:
        if col in CAT_LEVELS:
            val = df_row.at[0, col]
            if val is None or (isinstance(val, str) and val.strip() == ""):
                df_row.at[0, col] = np.nan
            df_row[col] = pd.Categorical(df_row[col], categories=CAT_LEVELS[col])
        else:
            df_row[col] = pd.to_numeric(df_row[col], errors="coerce")

    return df_row


def _extract_shap_row(df_row: pd.DataFrame) -> np.ndarray:
    raw_shap = explainer.shap_values(df_row)
    if isinstance(raw_shap, list):
        return np.array(raw_shap[1])[0]
    if np.ndim(raw_shap) == 3:
        return np.array(raw_shap)[0, :, 1]
    return np.array(raw_shap)[0]


def predict_transaction(tx_data: dict, top_k: int = 5) -> dict:
    """Score a single transaction and return risk score, 3-tier decision, and top SHAP reasons."""
    df_row = _prepare_row(tx_data)
    prob = float(model.predict_proba(df_row)[0, 1])

    if prob >= T_BLOCK:
        decision = "Block"
    elif prob >= T_VERIFY:
        decision = "Verify"
    else:
        decision = "Approve"

    shap_vals = _extract_shap_row(df_row)
    order = np.argsort(np.abs(shap_vals))[::-1][:top_k]

    top_reasons = []
    for i in order:
        feat = FEATURES[i]
        raw_val = tx_data.get(feat, None)
        s_val = float(shap_vals[i])
        top_reasons.append({
            "feature": feat,
            "value": None if pd.isna(raw_val) else raw_val,
            "shap_value": round(s_val, 4),
            "impact": "increases_risk" if s_val >= 0 else "decreases_risk",
        })

    return {
        "risk_score": round(prob, 4),
        "decision": decision,
        "thresholds": {
            "verify": round(T_VERIFY, 4),
            "block": round(T_BLOCK, 4),
        },
        "top_reasons": top_reasons,
    }


if __name__ == "__main__":
    import json

    sample_tx = {
        "TransactionAmt": 250.0,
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
        "DeviceType": "desktop",
        "DeviceInfo": "Windows",
        "tx_hour": 2,
        "tx_dayofweek": 6,
        "card_tx_count": 3,
        "amt_to_card_mean": 4.5,
        "time_since_last_tx": 45.0,
    }

    print(json.dumps(predict_transaction(sample_tx), indent=2))