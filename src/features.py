from __future__ import annotations

from collections import deque
from typing import Any, Iterable, Optional

import numpy as np
import pandas as pd

RAW_APP_FEATURES: list[str] = [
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
    "DeviceType",
    "DeviceInfo",
]

ENGINEERED_FEATURES: list[str] = [
    "tx_hour",
    "tx_dayofweek",
    "is_round_amt",
    "card_tx_count",
    "tx_count_1h",
    "tx_count_24h",
    "amt_sum_24h",
    "amt_to_card_mean",
    "time_since_last_tx",
    "card_distinct_devices",
    "is_new_device_for_card",
]

APP_FEATURES: list[str] = RAW_APP_FEATURES + ENGINEERED_FEATURES

# String categoricals that are always treated as categorical
BASE_CAT_COLS: list[str] = [
    "ProductCD",
    "card4",
    "card6",
    "P_emaildomain",
    "R_emaildomain",
    "DeviceType",
    "DeviceInfo",
]

# Numeric-looking ID codes tested as regularized categories in Stage 2.1
ID_CODE_COLS: list[str] = [
    "card1",
    "card2",
    "card3",
    "card5",
    "addr1",
    "addr2",
]


def normalize_id_value(val: Any) -> Optional[str]:
    """Normalize integer/float/string ID codes so 321, 321.0, and '321.0' match identically."""
    if val is None or pd.isna(val):
        return None
    if isinstance(val, (int, np.integer)):
        return str(int(val))
    if isinstance(val, (float, np.floating)):
        fval = float(val)
        return str(int(fval)) if fval.is_integer() else str(fval)
    text = str(val).strip()
    if not text or text.lower() == "nan":
        return None
    try:
        fval = float(text)
        return str(int(fval)) if fval.is_integer() else text
    except ValueError:
        return text


def make_card_group(card1: Any, card2: Any, addr1: Any) -> Optional[str]:
    """Build proxy cardholder key; return None if any component is missing to avoid pooling NaNs."""
    c1 = normalize_id_value(card1)
    c2 = normalize_id_value(card2)
    a1 = normalize_id_value(addr1)
    if c1 is None or c2 is None or a1 is None:
        return None
    return f"{c1}_{c2}_{a1}"


def make_device_signature(device_type: Any, device_info: Any) -> Optional[str]:
    """Build a normalized device signature, or None if both device fields are missing."""
    dt = None if (device_type is None or pd.isna(device_type)) else str(device_type).strip().lower()
    di = None if (device_info is None or pd.isna(device_info)) else str(device_info).strip().lower()
    dt = dt if dt and dt != "nan" else ""
    di = di if di and di != "nan" else ""
    if not dt and not di:
        return None
    return f"{dt}|{di}"


def _is_round_amount(amt: float) -> int:
    if pd.isna(amt):
        return 0
    return int(abs(float(amt) - round(float(amt))) < 1e-6)


def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Sort chronologically by TransactionDT and add strictly past-only engineered features.
    Single-pass O(N) algorithm designed for exact parity with single-event SQLite serving.
    """
    out = df.sort_values("TransactionDT", kind="mergesort").reset_index(drop=True).copy()

    dts = out["TransactionDT"].to_numpy(dtype=np.float64)
    amts = out["TransactionAmt"].to_numpy(dtype=np.float64)
    c1_vals = out["card1"].tolist()
    c2_vals = out["card2"].tolist()
    a1_vals = out["addr1"].tolist()
    dt_vals = out["DeviceType"].tolist() if "DeviceType" in out.columns else [None] * len(out)
    di_vals = out["DeviceInfo"].tolist() if "DeviceInfo" in out.columns else [None] * len(out)

    n = len(out)
    card_groups: list[Optional[str]] = [None] * n
    tx_hour = np.empty(n, dtype=np.int16)
    tx_dayofweek = np.empty(n, dtype=np.int16)
    is_round_amt = np.empty(n, dtype=np.int8)
    card_tx_count = np.zeros(n, dtype=np.int32)
    tx_count_1h = np.zeros(n, dtype=np.int32)
    tx_count_24h = np.zeros(n, dtype=np.int32)
    amt_sum_24h = np.zeros(n, dtype=np.float64)
    amt_to_card_mean = np.ones(n, dtype=np.float64)
    time_since_last_tx = np.full(n, -1.0, dtype=np.float64)
    card_distinct_devices = np.zeros(n, dtype=np.int32)
    is_new_device_for_card = np.zeros(n, dtype=np.int8)

    # State per card_group: [count, amt_sum, last_dt, win_1h_deque, win_24h_deque, seen_devices_set]
    state: dict[str, list[Any]] = {}

    for i in range(n):
        dt = float(dts[i])
        amt = float(amts[i])

        tx_hour[i] = int((dt // 3600) % 24)
        tx_dayofweek[i] = int((dt // 86400) % 7)
        is_round_amt[i] = _is_round_amount(amt)

        grp = make_card_group(c1_vals[i], c2_vals[i], a1_vals[i])
        card_groups[i] = grp
        if grp is None:
            continue

        dev_sig = make_device_signature(dt_vals[i], di_vals[i])
        st = state.get(grp)

        if st is None:
            st = [0, 0.0, None, deque(), deque(), set()]
            state[grp] = st
        else:
            count, amt_sum, last_dt, win_1h, win_24h, seen_devices = st

            # Evict events outside the trailing 1h (3600s) and 24h (86400s) windows
            while win_1h and (dt - win_1h[0]) > 3600.0:
                win_1h.popleft()
            while win_24h and (dt - win_24h[0][0]) > 86400.0:
                win_24h.popleft()

            card_tx_count[i] = count
            tx_count_1h[i] = len(win_1h)
            tx_count_24h[i] = len(win_24h)
            amt_sum_24h[i] = float(sum(a for _, a in win_24h))

            if count > 0 and amt_sum > 0.0:
                amt_to_card_mean[i] = amt / (amt_sum / count)
            if last_dt is not None:
                time_since_last_tx[i] = dt - last_dt

            card_distinct_devices[i] = len(seen_devices)
            if dev_sig is not None and len(seen_devices) > 0 and dev_sig not in seen_devices:
                is_new_device_for_card[i] = 1

        # Update card state AFTER recording features for row i (zero future leakage)
        st[0] += 1
        st[1] += 0.0 if np.isnan(amt) else amt
        st[2] = dt
        st[3].append(dt)
        st[4].append((dt, 0.0 if np.isnan(amt) else amt))
        if dev_sig is not None:
            st[5].add(dev_sig)

    out["card_group"] = card_groups
    out["tx_hour"] = tx_hour
    out["tx_dayofweek"] = tx_dayofweek
    out["is_round_amt"] = is_round_amt
    out["card_tx_count"] = card_tx_count
    out["tx_count_1h"] = tx_count_1h
    out["tx_count_24h"] = tx_count_24h
    out["amt_sum_24h"] = amt_sum_24h
    out["amt_to_card_mean"] = amt_to_card_mean
    out["time_since_last_tx"] = time_since_last_tx
    out["card_distinct_devices"] = card_distinct_devices
    out["is_new_device_for_card"] = is_new_device_for_card
    return out


def compute_single_tx_features(
    tx: dict[str, Any],
    past_txs: Iterable[dict[str, Any]],
) -> dict[str, Any]:
    """
    Compute engineered features for one live transaction given prior transactions for the same card.
    Each item in `past_txs` must contain `TransactionDT` and `TransactionAmt`
    (and optionally `DeviceType`, `DeviceInfo`, `card_group`, or `card1`/`card2`/`addr1`).
    """
    dt = float(tx["TransactionDT"])
    amt = float(tx["TransactionAmt"])
    grp = make_card_group(tx.get("card1"), tx.get("card2"), tx.get("addr1"))
    dev_sig = make_device_signature(tx.get("DeviceType"), tx.get("DeviceInfo"))

    features: dict[str, Any] = {
        "card_group": grp,
        "tx_hour": int((dt // 3600) % 24),
        "tx_dayofweek": int((dt // 86400) % 7),
        "is_round_amt": _is_round_amount(amt),
        "card_tx_count": 0,
        "tx_count_1h": 0,
        "tx_count_24h": 0,
        "amt_sum_24h": 0.0,
        "amt_to_card_mean": 1.0,
        "time_since_last_tx": -1.0,
        "card_distinct_devices": 0,
        "is_new_device_for_card": 0,
    }

    if grp is None:
        return features

    count = 0
    amt_sum = 0.0
    last_dt: Optional[float] = None
    count_1h = 0
    count_24h = 0
    sum_24h = 0.0
    seen_devices: set[str] = set()

    for prev in past_txs:
        # Defensive group check if caller passed unfiltered history
       # Defensive group check whenever card/group identifiers are present on the history record
        has_group_info = (
            "card_group" in prev
            or "card1" in prev
            or "card2" in prev
            or "addr1" in prev
        )
        if has_group_info:
            prev_grp = prev.get("card_group")
            if prev_grp is None and ("card1" in prev or "card2" in prev or "addr1" in prev):
                prev_grp = make_card_group(prev.get("card1"), prev.get("card2"), prev.get("addr1"))
            if prev_grp != grp:
                continue

        prev_dt = float(prev["TransactionDT"])
        if prev_dt > dt:
            continue  # Strictly past-only

        prev_amt = float(prev["TransactionAmt"])
        delta = dt - prev_dt

        count += 1
        amt_sum += prev_amt
        if last_dt is None or prev_dt > last_dt:
            last_dt = prev_dt
        if delta <= 3600.0:
            count_1h += 1
        if delta <= 86400.0:
            count_24h += 1
            sum_24h += prev_amt

        prev_dev = make_device_signature(prev.get("DeviceType"), prev.get("DeviceInfo"))
        if prev_dev is not None:
            seen_devices.add(prev_dev)

    features["card_tx_count"] = count
    features["tx_count_1h"] = count_1h
    features["tx_count_24h"] = count_24h
    features["amt_sum_24h"] = float(sum_24h)
    if count > 0 and amt_sum > 0.0:
        features["amt_to_card_mean"] = amt / (amt_sum / count)
    if last_dt is not None:
        features["time_since_last_tx"] = dt - last_dt
    features["card_distinct_devices"] = len(seen_devices)
    if dev_sig is not None and len(seen_devices) > 0 and dev_sig not in seen_devices:
        features["is_new_device_for_card"] = 1

    return features


def _normalize_cat_series(series: pd.Series, col: str) -> pd.Series:
    """Standardize a categorical column before applying pandas Categorical levels."""
    if col in ID_CODE_COLS:
        return series.map(normalize_id_value)
    return series.map(
        lambda v: None if (v is None or pd.isna(v) or str(v).strip() == "") else str(v).strip()
    )


def fit_category_levels(df: pd.DataFrame, cat_cols: list[str]) -> dict[str, list[str]]:
    """Learn sorted category vocabularies strictly on training data."""
    cat_levels: dict[str, list[str]] = {}
    for col in cat_cols:
        norm = _normalize_cat_series(df[col], col)
        cat_levels[col] = sorted(norm.dropna().unique().tolist())
    return cat_levels


def apply_feature_schema(
    df: pd.DataFrame,
    features: list[str],
    cat_levels: dict[str, list[str]],
) -> pd.DataFrame:
    """Align columns and enforce exact categorical/numeric dtypes for training and inference."""
    out = pd.DataFrame(index=df.index)
    for col in features:
        if col in df.columns:
            series = df[col]
        else:
            series = pd.Series(np.nan, index=df.index)

        if col in cat_levels:
         norm = _normalize_cat_series(series, col)
         known = set(cat_levels[col])
         norm = norm.where(norm.isin(known), other=None)
         out[col] = pd.Categorical(norm, categories=cat_levels[col])
        else:
            out[col] = pd.to_numeric(series, errors="coerce")
    return out