import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import requests
import streamlit as st

# Allow importing src.predict directly as a fallback (also enables cloud deployment)
BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.predict import predict_transaction

st.set_page_config(page_title="Fraud Detection System", page_icon="🛡️", layout="wide")
st.title("🛡️ Real-Time Card Fraud Detection Dashboard")
st.caption("LightGBM risk scoring • 3-tier decision engine (Approve / Verify / Block) • SHAP explainability")

# Sidebar: choose FastAPI backend (logs to SQLite) or direct local/cloud scoring
st.sidebar.header("Connection Mode")
use_api = st.sidebar.toggle("Use FastAPI Backend (logs to SQLite)", value=True)
api_url = st.sidebar.text_input("FastAPI URL", value="http://127.0.0.1:8000")

# Quick presets to test different risk levels fast
PRESETS = {
    "Custom / Typical Purchase": {
        "TransactionAmt": 85.0, "ProductCD": "W", "card1": 13926, "card2": 321.0,
        "card3": 150.0, "card4": "visa", "card5": 226.0, "card6": "debit",
        "addr1": 315.0, "addr2": 87.0, "P_emaildomain": "gmail.com", "R_emaildomain": "",
        "DeviceType": "desktop", "DeviceInfo": "Windows", "tx_hour": 14, "tx_dayofweek": 2,
        "card_tx_count": 12, "amt_to_card_mean": 1.1, "time_since_last_tx": 86400.0,
    },
    "Suspicious Late-Night Spike": {
        "TransactionAmt": 1250.0, "ProductCD": "C", "card1": 9500, "card2": 555.0,
        "card3": 185.0, "card4": "mastercard", "card5": 137.0, "card6": "credit",
        "addr1": 299.0, "addr2": 87.0, "P_emaildomain": "protonmail.com", "R_emaildomain": "gmail.com",
        "DeviceType": "mobile", "DeviceInfo": "Android", "tx_hour": 3, "tx_dayofweek": 6,
        "card_tx_count": 6, "amt_to_card_mean": 9.5, "time_since_last_tx": 18.0,
    },
}

preset_name = st.sidebar.selectbox("Load Sample Preset", list(PRESETS.keys()))
p = PRESETS[preset_name]

if "session_history" not in st.session_state:
    st.session_state.session_history = []

# Transaction input form
with st.form("tx_form"):
    st.subheader("Transaction Details")
    c1, c2, c3, c4 = st.columns(4)

    with c1:
        tx_amt = st.number_input("Transaction Amount ($)", min_value=0.01, value=float(p["TransactionAmt"]), step=10.0)
        product_cd = st.selectbox("ProductCD", ["W", "C", "H", "R", "S"], index=["W", "C", "H", "R", "S"].index(p["ProductCD"]))
        card4 = st.selectbox("Card Network (card4)", ["visa", "mastercard", "american express", "discover"], index=["visa", "mastercard", "american express", "discover"].index(p["card4"]))
        card6 = st.selectbox("Card Type (card6)", ["debit", "credit"], index=["debit", "credit"].index(p["card6"]))
        device_type = st.selectbox("Device Type", ["desktop", "mobile", ""], index=["desktop", "mobile", ""].index(p["DeviceType"]))

    with c2:
        card1 = st.number_input("card1 (Issuer ID)", value=float(p["card1"]), step=1.0)
        card2 = st.number_input("card2", value=float(p["card2"]), step=1.0)
        card3 = st.number_input("card3", value=float(p["card3"]), step=1.0)
        card5 = st.number_input("card5", value=float(p["card5"]), step=1.0)
        device_info = st.text_input("Device Info", value=p["DeviceInfo"])

    with c3:
        addr1 = st.number_input("Billing Zip Code (addr1)", value=float(p["addr1"]), step=1.0)
        addr2 = st.number_input("Country Code (addr2)", value=float(p["addr2"]), step=1.0)
        p_email = st.text_input("Purchaser Email Domain", value=p["P_emaildomain"])
        r_email = st.text_input("Recipient Email Domain (optional)", value=p["R_emaildomain"])

    with c4:
        tx_hour = st.slider("Hour of Day (0–23)", 0, 23, int(p["tx_hour"]))
        tx_dayofweek = st.slider("Day of Week (0=Mon, 6=Sun)", 0, 6, int(p["tx_dayofweek"]))
        card_tx_count = st.number_input("Prior Card Transactions", min_value=0, value=int(p["card_tx_count"]), step=1)
        amt_to_mean = st.number_input("Amount / Card Avg Ratio", min_value=0.01, value=float(p["amt_to_card_mean"]), step=0.5)
        time_since_last = st.number_input("Seconds Since Last Tx (-1 if first)", value=float(p["time_since_last_tx"]), step=10.0)

    submitted = st.form_submit_button("Score Transaction", type="primary", use_container_width=True)

if submitted:
    payload = {
        "TransactionAmt": tx_amt,
        "ProductCD": product_cd,
        "card1": card1,
        "card2": card2,
        "card3": card3,
        "card4": card4,
        "card5": card5,
        "card6": card6,
        "addr1": addr1,
        "addr2": addr2,
        "P_emaildomain": p_email.strip() or None,
        "R_emaildomain": r_email.strip() or None,
        "DeviceType": device_type or None,
        "DeviceInfo": device_info.strip() or None,
        "tx_hour": tx_hour,
        "tx_dayofweek": tx_dayofweek,
        "card_tx_count": card_tx_count,
        "amt_to_card_mean": amt_to_mean,
        "time_since_last_tx": time_since_last,
    }

    result = None
    source_mode = "Direct Model"

    if use_api:
        try:
            resp = requests.post(f"{api_url}/predict", json=payload, timeout=5)
            resp.raise_for_status()
            result = resp.json()
            source_mode = "FastAPI + SQLite"
        except Exception as e:
            st.warning(f"FastAPI not reachable ({e}). Falling back to direct model scoring.")

    if result is None:
        result = predict_transaction(payload)

    st.session_state.session_history.insert(0, {
        "amount": tx_amt,
        "product_cd": product_cd,
        "card4": card4,
        "risk_score": result["risk_score"],
        "decision": result["decision"],
        "mode": source_mode,
    })

    # Display decision & metrics
    st.divider()
    decision = result["decision"]
    score_pct = result["risk_score"] * 100

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Risk Score", f"{score_pct:.2f}%")
    m2.metric("Decision", decision)
    m3.metric("Verify Threshold", f"{result['thresholds']['verify'] * 100:.2f}%")
    m4.metric("Block Threshold", f"{result['thresholds']['block'] * 100:.2f}%")

    if decision == "Block":
        st.error(f"🚫 **BLOCK** — High fraud risk ({score_pct:.2f}%). Scored via {source_mode}.")
    elif decision == "Verify":
        st.warning(f"⚠️ **VERIFY** — Medium fraud risk ({score_pct:.2f}%). Trigger 2FA / OTP challenge. Scored via {source_mode}.")
    else:
        st.success(f"✅ **APPROVE** — Low fraud risk ({score_pct:.2f}%). Scored via {source_mode}.")

    # SHAP explanation chart + table
    reasons_df = pd.DataFrame(result["top_reasons"])
    col_chart, col_table = st.columns([3, 2])

    with col_chart:
        st.subheader("Top SHAP Feature Contributions")
        plot_df = reasons_df.iloc[::-1]
        colors = ["#e74c3c" if v >= 0 else "#2ecc71" for v in plot_df["shap_value"]]
        labels = [f"{f} = {v}" for f, v in zip(plot_df["feature"], plot_df["value"])]

        fig, ax = plt.subplots(figsize=(7, 3.5))
        ax.barh(labels, plot_df["shap_value"], color=colors)
        ax.axvline(0, color="gray", linestyle="--", linewidth=1)
        ax.set_xlabel("SHAP Value (Red = Increases Risk, Green = Decreases Risk)")
        plt.tight_layout()
        st.pyplot(fig)

    with col_table:
        st.subheader("Reason Breakdown")
        st.dataframe(reasons_df, use_container_width=True, hide_index=True)

# Recent transaction log section
st.divider()
st.subheader("Recent Scored Transactions")
if use_api:
    try:
        hist_resp = requests.get(f"{api_url}/history?limit=10", timeout=3)
        hist_resp.raise_for_status()
        items = hist_resp.json().get("items", [])
        if items:
            st.dataframe(pd.DataFrame(items), use_container_width=True, hide_index=True)
        else:
            st.info("No transactions logged in SQLite yet. Submit the form above to score one.")
    except Exception:
        if st.session_state.session_history:
            st.dataframe(pd.DataFrame(st.session_state.session_history), use_container_width=True, hide_index=True)
        else:
            st.info("Start FastAPI or submit a transaction above to see history.")
else:
    if st.session_state.session_history:
        st.dataframe(pd.DataFrame(st.session_state.session_history), use_container_width=True, hide_index=True)
    else:
        st.info("Submit a transaction above to see session history.")