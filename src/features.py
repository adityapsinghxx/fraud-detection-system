from __future__ import annotations

import math
from collections import Counter, deque
from collections.abc import Iterable
from typing import Any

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

# Legacy v2 9-feature velocity block (retained for progressive ablation benchmarks)
V2_ENGINEERED_FEATURES: list[str] = [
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

# v3 zero-skew behavioral, multi-window, card1_card2 fallback, and cross-entity features
V3_EXTRA_FEATURES: list[str] = [
    "log_amt",
    "amt_cents",
    "is_missing_addr1",
    "is_missing_device",
    "has_r_email",
    "email_domain_match",
    "p_email_tld",
    "r_email_tld",
    "device_os_family",
    "card4_card6",
    "ProductCD_DeviceType",
    "tx_count_5m",
    "tx_count_6h",
    "amt_sum_1h",
    "amt_zscore_card",
    "amt_to_24h_sum_ratio",
    "amt_vs_last_ratio",
    "velocity_accel",
    "card_distinct_products",
    "is_new_product_for_card",
    "card_distinct_emails",
    "is_new_email_for_card",
    "card_id_tx_count",
    "card_id_tx_count_1h",
    "card_id_tx_count_24h",
    "card_id_amt_to_mean",
    "card_id_time_since_last_tx",
    "card_id_distinct_addrs",
    "device_addr_tx_count_24h",
    "device_addr_distinct_cards_24h",
    "email_addr_tx_count_24h",
    "email_addr_distinct_cards_24h",
]

ENGINEERED_FEATURES: list[str] = V2_ENGINEERED_FEATURES + V3_EXTRA_FEATURES

V2_APP_FEATURES: list[str] = RAW_APP_FEATURES + V2_ENGINEERED_FEATURES
APP_FEATURES: list[str] = RAW_APP_FEATURES + ENGINEERED_FEATURES

BASE_CAT_COLS: list[str] = [
    "ProductCD",
    "card4",
    "card6",
    "P_emaildomain",
    "R_emaildomain",
    "DeviceType",
    "DeviceInfo",
    "p_email_tld",
    "r_email_tld",
    "device_os_family",
    "card4_card6",
    "ProductCD_DeviceType",
]

ID_CODE_COLS: list[str] = [
    "card1",
    "card2",
    "card3",
    "card5",
    "addr1",
    "addr2",
]


def _is_missing(val: Any) -> bool:
    if val is None:
        return True
    try:
        return bool(pd.isna(val))
    except (TypeError, ValueError):
        return False


def normalize_id_value(val: Any) -> str | None:
    if _is_missing(val):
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


def _clean_text(val: Any) -> str | None:
    if _is_missing(val):
        return None
    text = str(val).strip().lower()
    if not text or text == "nan":
        return None
    return text


def make_card_group(card1: Any, card2: Any, addr1: Any) -> str | None:
    c1 = normalize_id_value(card1)
    c2 = normalize_id_value(card2)
    a1 = normalize_id_value(addr1)
    if c1 is None or c2 is None or a1 is None:
        return None  # Avoid pooling NaN cards
    return f"{c1}_{c2}_{a1}"


def make_card_id_key(card1: Any, card2: Any) -> str | None:
    c1 = normalize_id_value(card1)
    c2 = normalize_id_value(card2)
    if c1 is None or c2 is None:
        return None
    return f"{c1}_{c2}"


def make_device_signature(device_type: Any, device_info: Any) -> str | None:
    dt = _clean_text(device_type) or ""
    di = _clean_text(device_info) or ""
    if not dt and not di:
        return None
    return f"{dt}|{di}"


def make_device_addr_key(device_sig: str | None, addr1: Any) -> str | None:
    a1 = normalize_id_value(addr1)
    if device_sig is None or a1 is None:
        return None
    return f"{device_sig}@{a1}"


def make_email_addr_key(p_email: Any, addr1: Any) -> str | None:
    em = _clean_text(p_email)
    a1 = normalize_id_value(addr1)
    if em is None or a1 is None:
        return None
    return f"{em}@{a1}"


def _extract_tld(domain: str | None) -> str:
    if not domain or "." not in domain:
        return "missing" if domain is None else domain
    return domain.rsplit(".", 1)[-1]


def _extract_device_os_family(device_type: str | None, device_info: str | None) -> str:
    if device_type is None and device_info is None:
        return "missing"
    info = device_info or ""
    if "windows" in info:
        return "windows"
    if "ios" in info or "iphone" in info or "ipad" in info:
        return "ios"
    if "mac" in info:
        return "macos"
    if "android" in info or "sm-" in info or "moto" in info or "pixel" in info or "build/" in info:
        return "android"
    if "linux" in info:
        return "linux"
    if "trident" in info:
        return "trident"
    if "rv:" in info:
        return "firefox_gecko"
    return f"{device_type or 'unknown'}_other"


def _is_round_amount(amt: float) -> int:
    if np.isnan(amt):
        return 0
    return int(abs(amt - round(amt)) < 1e-6)


def _calc_cents(amt: float) -> float:
    if np.isnan(amt) or amt < 0:
        return 0.0
    return round(float(amt - math.floor(amt)), 4)


def compute_stateless_features(row: dict[str, Any]) -> dict[str, Any]:
    amt = float(row.get("TransactionAmt") or 0.0)
    pcd = _clean_text(row.get("ProductCD"))
    c4 = _clean_text(row.get("card4"))
    c6 = _clean_text(row.get("card6"))
    a1 = normalize_id_value(row.get("addr1"))
    p_em = _clean_text(row.get("P_emaildomain"))
    r_em = _clean_text(row.get("R_emaildomain"))
    dt = _clean_text(row.get("DeviceType"))
    di = _clean_text(row.get("DeviceInfo"))
    dev_sig = make_device_signature(dt, di)

    safe_amt = 0.0 if np.isnan(amt) else max(0.0, amt)
    return {
        "is_round_amt": _is_round_amount(amt),
        "log_amt": float(np.log1p(safe_amt)),
        "amt_cents": _calc_cents(safe_amt),
        "is_missing_addr1": 1 if a1 is None else 0,
        "is_missing_device": 1 if dev_sig is None else 0,
        "has_r_email": 1 if r_em is not None else 0,
        "email_domain_match": 1 if (p_em is not None and r_em is not None and p_em == r_em) else 0,
        "p_email_tld": _extract_tld(p_em),
        "r_email_tld": _extract_tld(r_em),
        "device_os_family": _extract_device_os_family(dt, di),
        "card4_card6": f"{c4 or 'missing'}_{c6 or 'missing'}",
        "ProductCD_DeviceType": f"{pcd or 'missing'}_{dt or 'missing'}",
    }


def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.sort_values("TransactionDT", kind="mergesort").reset_index(drop=True).copy()
    n = len(out)

    dts = out["TransactionDT"].to_numpy(dtype=np.float64)
    amts = out["TransactionAmt"].to_numpy(dtype=np.float64)
    pcds = out["ProductCD"].tolist() if "ProductCD" in out.columns else [None] * n
    c1_vals = out["card1"].tolist() if "card1" in out.columns else [None] * n
    c2_vals = out["card2"].tolist() if "card2" in out.columns else [None] * n
    c4_vals = out["card4"].tolist() if "card4" in out.columns else [None] * n
    c6_vals = out["card6"].tolist() if "card6" in out.columns else [None] * n
    a1_vals = out["addr1"].tolist() if "addr1" in out.columns else [None] * n
    p_em_vals = out["P_emaildomain"].tolist() if "P_emaildomain" in out.columns else [None] * n
    r_em_vals = out["R_emaildomain"].tolist() if "R_emaildomain" in out.columns else [None] * n
    dt_vals = out["DeviceType"].tolist() if "DeviceType" in out.columns else [None] * n
    di_vals = out["DeviceInfo"].tolist() if "DeviceInfo" in out.columns else [None] * n

    card_groups: list[str | None] = [None] * n

    # Stateless arrays
    is_round_amt = np.zeros(n, dtype=np.int8)
    log_amt = np.zeros(n, dtype=np.float64)
    amt_cents = np.zeros(n, dtype=np.float64)
    is_missing_addr1 = np.zeros(n, dtype=np.int8)
    is_missing_device = np.zeros(n, dtype=np.int8)
    has_r_email = np.zeros(n, dtype=np.int8)
    email_domain_match = np.zeros(n, dtype=np.int8)
    p_email_tld: list[str] = ["missing"] * n
    r_email_tld: list[str] = ["missing"] * n
    device_os_family: list[str] = ["missing"] * n
    card4_card6: list[str] = ["missing_missing"] * n
    product_device_type: list[str] = ["missing_missing"] * n

    # Primary card_group arrays
    card_tx_count = np.zeros(n, dtype=np.int32)
    tx_count_5m = np.zeros(n, dtype=np.int32)
    tx_count_1h = np.zeros(n, dtype=np.int32)
    tx_count_6h = np.zeros(n, dtype=np.int32)
    tx_count_24h = np.zeros(n, dtype=np.int32)
    amt_sum_1h = np.zeros(n, dtype=np.float64)
    amt_sum_24h = np.zeros(n, dtype=np.float64)
    amt_to_card_mean = np.ones(n, dtype=np.float64)
    amt_zscore_card = np.zeros(n, dtype=np.float64)
    amt_to_24h_sum_ratio = np.zeros(n, dtype=np.float64)
    amt_vs_last_ratio = np.ones(n, dtype=np.float64)
    velocity_accel = np.zeros(n, dtype=np.float64)
    time_since_last_tx = np.full(n, -1.0, dtype=np.float64)
    card_distinct_devices = np.zeros(n, dtype=np.int32)
    is_new_device_for_card = np.zeros(n, dtype=np.int8)
    card_distinct_products = np.zeros(n, dtype=np.int32)
    is_new_product_for_card = np.zeros(n, dtype=np.int8)
    card_distinct_emails = np.zeros(n, dtype=np.int32)
    is_new_email_for_card = np.zeros(n, dtype=np.int8)

    # Fallback card_id (card1_card2) arrays
    card_id_tx_count = np.zeros(n, dtype=np.int32)
    card_id_tx_count_1h = np.zeros(n, dtype=np.int32)
    card_id_tx_count_24h = np.zeros(n, dtype=np.int32)
    card_id_amt_to_mean = np.ones(n, dtype=np.float64)
    card_id_time_since_last_tx = np.full(n, -1.0, dtype=np.float64)
    card_id_distinct_addrs = np.zeros(n, dtype=np.int32)

    # Localized cross-entity arrays
    device_addr_tx_count_24h = np.zeros(n, dtype=np.int32)
    device_addr_distinct_cards_24h = np.zeros(n, dtype=np.int32)
    email_addr_tx_count_24h = np.zeros(n, dtype=np.int32)
    email_addr_distinct_cards_24h = np.zeros(n, dtype=np.int32)

    # State stores
    # card_group -> [count, mean, m2, last_dt, last_amt, win_5m, win_1h, win_6h, win_24h, seen_dev, seen_pcd, seen_em]
    grp_state: dict[str, list[Any]] = {}
    # card_id -> [count, amt_sum, last_dt, win_1h, win_24h, seen_addrs]
    id_state: dict[str, list[Any]] = {}
    # entity_key -> [deque[(dt, card_id_key)], Counter[card_id_key]]
    dev_addr_state: dict[str, list[Any]] = {}
    em_addr_state: dict[str, list[Any]] = {}

    for i in range(n):
        dt = float(dts[i])
        amt = float(amts[i])
        safe_amt = 0.0 if np.isnan(amt) else max(0.0, amt)

        pcd = _clean_text(pcds[i])
        c4 = _clean_text(c4_vals[i])
        c6 = _clean_text(c6_vals[i])
        a1_norm = normalize_id_value(a1_vals[i])
        p_em = _clean_text(p_em_vals[i])
        r_em = _clean_text(r_em_vals[i])
        dev_dt = _clean_text(dt_vals[i])
        dev_di = _clean_text(di_vals[i])
        dev_sig = make_device_signature(dev_dt, dev_di)

        is_round_amt[i] = _is_round_amount(amt)
        log_amt[i] = float(np.log1p(safe_amt))
        amt_cents[i] = _calc_cents(safe_amt)
        is_missing_addr1[i] = 1 if a1_norm is None else 0
        is_missing_device[i] = 1 if dev_sig is None else 0
        has_r_email[i] = 1 if r_em is not None else 0
        email_domain_match[i] = 1 if (p_em is not None and r_em is not None and p_em == r_em) else 0
        p_email_tld[i] = _extract_tld(p_em)
        r_email_tld[i] = _extract_tld(r_em)
        device_os_family[i] = _extract_device_os_family(dev_dt, dev_di)
        card4_card6[i] = f"{c4 or 'missing'}_{c6 or 'missing'}"
        product_device_type[i] = f"{pcd or 'missing'}_{dev_dt or 'missing'}"

        grp = make_card_group(c1_vals[i], c2_vals[i], a1_vals[i])
        card_groups[i] = grp
        cid = make_card_id_key(c1_vals[i], c2_vals[i])

        # 1) Primary card_group history
        if grp is not None:
            st = grp_state.get(grp)
            if st is None:
                st = [0, 0.0, 0.0, None, None, deque(), deque(), deque(), deque(), set(), set(), set()]
                grp_state[grp] = st
            else:
                cnt, mean, m2, last_dt, last_amt, w5m, w1h, w6h, w24h, s_dev, s_pcd, s_em = st
                while w5m and (dt - w5m[0]) > 300.0:
                    w5m.popleft()
                while w1h and (dt - w1h[0][0]) > 3600.0:
                    w1h.popleft()
                while w6h and (dt - w6h[0]) > 21600.0:
                    w6h.popleft()
                while w24h and (dt - w24h[0][0]) > 86400.0:
                    w24h.popleft()

                s1h = float(sum(a for _, a in w1h))
                s24h = float(sum(a for _, a in w24h))

                card_tx_count[i] = cnt
                tx_count_5m[i] = len(w5m)
                tx_count_1h[i] = len(w1h)
                tx_count_6h[i] = len(w6h)
                tx_count_24h[i] = len(w24h)
                amt_sum_1h[i] = s1h
                amt_sum_24h[i] = s24h
                velocity_accel[i] = len(w1h) / max(len(w24h) / 24.0, 0.25)

                if cnt > 0 and mean > 0.0:
                    amt_to_card_mean[i] = safe_amt / mean
                if cnt >= 2:
                    std = math.sqrt(max(0.0, m2 / (cnt - 1)))
                    amt_zscore_card[i] = (safe_amt - mean) / max(std, 1.0)
                if s24h > 0.0:
                    amt_to_24h_sum_ratio[i] = safe_amt / max(s24h, 1.0)
                if last_amt is not None and last_amt > 0.0:
                    amt_vs_last_ratio[i] = safe_amt / max(last_amt, 1.0)
                if last_dt is not None:
                    time_since_last_tx[i] = dt - last_dt

                card_distinct_devices[i] = len(s_dev)
                if dev_sig is not None and s_dev and dev_sig not in s_dev:
                    is_new_device_for_card[i] = 1

                card_distinct_products[i] = len(s_pcd)
                if pcd is not None and s_pcd and pcd not in s_pcd:
                    is_new_product_for_card[i] = 1

                card_distinct_emails[i] = len(s_em)
                if p_em is not None and s_em and p_em not in s_em:
                    is_new_email_for_card[i] = 1

            # Welford update
            st[0] += 1
            delta1 = safe_amt - st[1]
            st[1] += delta1 / st[0]
            delta2 = safe_amt - st[1]
            st[2] += delta1 * delta2
            st[3] = dt
            st[4] = safe_amt
            st[5].append(dt)
            st[6].append((dt, safe_amt))
            st[7].append(dt)
            st[8].append((dt, safe_amt))
            if dev_sig is not None:
                st[9].add(dev_sig)
            if pcd is not None:
                st[10].add(pcd)
            if p_em is not None:
                st[11].add(p_em)

        # 2) Coarser card1_card2 fallback history (captures missing-addr1 ProductCD='C' cards)
        if cid is not None:
            ist = id_state.get(cid)
            if ist is None:
                ist = [0, 0.0, None, deque(), deque(), set()]
                id_state[cid] = ist
            else:
                icnt, isum, ilast_dt, iw1h, iw24h, iaddrs = ist
                while iw1h and (dt - iw1h[0]) > 3600.0:
                    iw1h.popleft()
                while iw24h and (dt - iw24h[0]) > 86400.0:
                    iw24h.popleft()

                card_id_tx_count[i] = icnt
                card_id_tx_count_1h[i] = len(iw1h)
                card_id_tx_count_24h[i] = len(iw24h)
                if icnt > 0 and isum > 0.0:
                    card_id_amt_to_mean[i] = safe_amt / (isum / icnt)
                if ilast_dt is not None:
                    card_id_time_since_last_tx[i] = dt - ilast_dt
                card_id_distinct_addrs[i] = len(iaddrs)

            ist[0] += 1
            ist[1] += safe_amt
            ist[2] = dt
            ist[3].append(dt)
            ist[4].append(dt)
            if a1_norm is not None:
                ist[5].add(a1_norm)

        # 3) Localized device@addr1 cross-entity 24h velocity
        da_key = make_device_addr_key(dev_sig, a1_norm)
        if da_key is not None:
            d_st = dev_addr_state.get(da_key)
            if d_st is None:
                d_st = [deque(), Counter()]
                dev_addr_state[da_key] = d_st
            else:
                dw, d_counts = d_st
                while dw and (dt - dw[0][0]) > 86400.0:
                    _, old_cid = dw.popleft()
                    if old_cid is not None:
                        d_counts[old_cid] -= 1
                        if d_counts[old_cid] <= 0:
                            del d_counts[old_cid]
                device_addr_tx_count_24h[i] = len(dw)
                device_addr_distinct_cards_24h[i] = len(d_counts)

            d_st[0].append((dt, cid))
            if cid is not None:
                d_st[1][cid] += 1

        # 4) Localized email@addr1 cross-entity 24h velocity
        ea_key = make_email_addr_key(p_em, a1_norm)
        if ea_key is not None:
            e_st = em_addr_state.get(ea_key)
            if e_st is None:
                e_st = [deque(), Counter()]
                em_addr_state[ea_key] = e_st
            else:
                ew, e_counts = e_st
                while ew and (dt - ew[0][0]) > 86400.0:
                    _, old_cid = ew.popleft()
                    if old_cid is not None:
                        e_counts[old_cid] -= 1
                        if e_counts[old_cid] <= 0:
                            del e_counts[old_cid]
                email_addr_tx_count_24h[i] = len(ew)
                email_addr_distinct_cards_24h[i] = len(e_counts)

            e_st[0].append((dt, cid))
            if cid is not None:
                e_st[1][cid] += 1

    out["card_group"] = card_groups
    out["is_round_amt"] = is_round_amt
    out["log_amt"] = log_amt
    out["amt_cents"] = amt_cents
    out["is_missing_addr1"] = is_missing_addr1
    out["is_missing_device"] = is_missing_device
    out["has_r_email"] = has_r_email
    out["email_domain_match"] = email_domain_match
    out["p_email_tld"] = p_email_tld
    out["r_email_tld"] = r_email_tld
    out["device_os_family"] = device_os_family
    out["card4_card6"] = card4_card6
    out["ProductCD_DeviceType"] = product_device_type

    out["card_tx_count"] = card_tx_count
    out["tx_count_5m"] = tx_count_5m
    out["tx_count_1h"] = tx_count_1h
    out["tx_count_6h"] = tx_count_6h
    out["tx_count_24h"] = tx_count_24h
    out["amt_sum_1h"] = amt_sum_1h
    out["amt_sum_24h"] = amt_sum_24h
    out["amt_to_card_mean"] = amt_to_card_mean
    out["amt_zscore_card"] = amt_zscore_card
    out["amt_to_24h_sum_ratio"] = amt_to_24h_sum_ratio
    out["amt_vs_last_ratio"] = amt_vs_last_ratio
    out["velocity_accel"] = velocity_accel
    out["time_since_last_tx"] = time_since_last_tx
    out["card_distinct_devices"] = card_distinct_devices
    out["is_new_device_for_card"] = is_new_device_for_card
    out["card_distinct_products"] = card_distinct_products
    out["is_new_product_for_card"] = is_new_product_for_card
    out["card_distinct_emails"] = card_distinct_emails
    out["is_new_email_for_card"] = is_new_email_for_card

    out["card_id_tx_count"] = card_id_tx_count
    out["card_id_tx_count_1h"] = card_id_tx_count_1h
    out["card_id_tx_count_24h"] = card_id_tx_count_24h
    out["card_id_amt_to_mean"] = card_id_amt_to_mean
    out["card_id_time_since_last_tx"] = card_id_time_since_last_tx
    out["card_id_distinct_addrs"] = card_id_distinct_addrs

    out["device_addr_tx_count_24h"] = device_addr_tx_count_24h
    out["device_addr_distinct_cards_24h"] = device_addr_distinct_cards_24h
    out["email_addr_tx_count_24h"] = email_addr_tx_count_24h
    out["email_addr_distinct_cards_24h"] = email_addr_distinct_cards_24h
    return out


def compute_single_tx_features(
    tx: dict[str, Any],
    past_txs: Iterable[dict[str, Any]],
) -> dict[str, Any]:
    dt = float(tx["TransactionDT"])
    raw_amt = float(tx["TransactionAmt"])
    amt = 0.0 if np.isnan(raw_amt) else max(0.0, raw_amt)

    pcd = _clean_text(tx.get("ProductCD"))
    a1_norm = normalize_id_value(tx.get("addr1"))
    p_em = _clean_text(tx.get("P_emaildomain"))
    dev_sig = make_device_signature(tx.get("DeviceType"), tx.get("DeviceInfo"))

    grp = make_card_group(tx.get("card1"), tx.get("card2"), tx.get("addr1"))
    cid = make_card_id_key(tx.get("card1"), tx.get("card2"))
    da_key = make_device_addr_key(dev_sig, a1_norm)
    ea_key = make_email_addr_key(p_em, a1_norm)

    stateless = compute_stateless_features(tx)

    # Chronological ordering matters for Welford mean/std & last_amt parity
    eligible: list[tuple[float, int, dict[str, Any]]] = []
    for idx, prev in enumerate(past_txs):
        prev_dt = float(prev["TransactionDT"])
        if prev_dt <= dt:
            eligible.append((prev_dt, idx, prev))
    eligible.sort(key=lambda item: (item[0], item[1]))

    # Card group state
    g_cnt = 0
    g_mean = 0.0
    g_m2 = 0.0
    g_last_dt: float | None = None
    g_last_amt: float | None = None
    g_5m = 0
    g_1h = 0
    g_6h = 0
    g_24h = 0
    g_sum_1h = 0.0
    g_sum_24h = 0.0
    g_devs: set[str] = set()
    g_pcds: set[str] = set()
    g_ems: set[str] = set()

    # Card ID state
    id_cnt = 0
    id_sum = 0.0
    id_last_dt: float | None = None
    id_1h = 0
    id_24h = 0
    id_addrs: set[str] = set()

    # Cross-entity 24h state
    da_24h = 0
    da_cards: set[str] = set()
    ea_24h = 0
    ea_cards: set[str] = set()

    for prev_dt, _, prev in eligible:
        delta = dt - prev_dt
        raw_prev_amt = float(prev["TransactionAmt"])
        prev_amt = 0.0 if np.isnan(raw_prev_amt) else max(0.0, raw_prev_amt)

        prev_a1 = normalize_id_value(prev.get("addr1"))
        prev_pcd = _clean_text(prev.get("ProductCD"))
        prev_em = _clean_text(prev.get("P_emaildomain"))
        prev_dev = (
            prev.get("_device_sig")
            if "_device_sig" in prev
            else make_device_signature(prev.get("DeviceType"), prev.get("DeviceInfo"))
        )

        # Resolve prev card_group
        has_grp_keys = (
            "card_group" in prev or "card1" in prev or "card2" in prev or "addr1" in prev
        )
        if has_grp_keys:
            prev_grp = prev.get("card_group")
            if prev_grp is None:
                prev_grp = make_card_group(
                    prev.get("card1"), prev.get("card2"), prev.get("addr1")
                )
        else:
            prev_grp = grp

        # Resolve prev card_id_key
        has_cid_keys = "card_id_key" in prev or "card1" in prev or "card2" in prev
        if has_cid_keys:
            prev_cid = prev.get("card_id_key")
            if prev_cid is None:
                prev_cid = make_card_id_key(prev.get("card1"), prev.get("card2"))
        else:
            prev_cid = cid

        if grp is not None and prev_grp == grp:
            g_cnt += 1
            d1 = prev_amt - g_mean
            g_mean += d1 / g_cnt
            d2 = prev_amt - g_mean
            g_m2 += d1 * d2
            g_last_dt = prev_dt
            g_last_amt = prev_amt
            if delta <= 300.0:
                g_5m += 1
            if delta <= 3600.0:
                g_1h += 1
                g_sum_1h += prev_amt
            if delta <= 21600.0:
                g_6h += 1
            if delta <= 86400.0:
                g_24h += 1
                g_sum_24h += prev_amt
            if prev_dev is not None:
                g_devs.add(prev_dev)
            if prev_pcd is not None:
                g_pcds.add(prev_pcd)
            if prev_em is not None:
                g_ems.add(prev_em)

        if cid is not None and prev_cid == cid:
            id_cnt += 1
            id_sum += prev_amt
            id_last_dt = prev_dt
            if delta <= 3600.0:
                id_1h += 1
            if delta <= 86400.0:
                id_24h += 1
            if prev_a1 is not None:
                id_addrs.add(prev_a1)

        if delta <= 86400.0:
            if da_key is not None:
                prev_da = prev.get("device_addr_key")
                if prev_da is None and ("DeviceType" in prev or "DeviceInfo" in prev or "_device_sig" in prev):
                    prev_da = make_device_addr_key(prev_dev, prev_a1)
                if prev_da == da_key:
                    da_24h += 1
                    if prev_cid is not None:
                        da_cards.add(prev_cid)

            if ea_key is not None:
                prev_ea = prev.get("email_addr_key")
                if prev_ea is None and ("P_emaildomain" in prev or "addr1" in prev):
                    prev_ea = make_email_addr_key(prev_em, prev_a1)
                if prev_ea == ea_key:
                    ea_24h += 1
                    if prev_cid is not None:
                        ea_cards.add(prev_cid)

    amt_z = 0.0
    if g_cnt >= 2:
        std = math.sqrt(max(0.0, g_m2 / (g_cnt - 1)))
        amt_z = (amt - g_mean) / max(std, 1.0)

    return {
        "card_group": grp,
        **stateless,
        "card_tx_count": g_cnt,
        "tx_count_5m": g_5m,
        "tx_count_1h": g_1h,
        "tx_count_6h": g_6h,
        "tx_count_24h": g_24h,
        "amt_sum_1h": float(g_sum_1h),
        "amt_sum_24h": float(g_sum_24h),
        "amt_to_card_mean": (amt / g_mean) if (g_cnt > 0 and g_mean > 0.0) else 1.0,
        "amt_zscore_card": float(amt_z),
        "amt_to_24h_sum_ratio": (amt / max(g_sum_24h, 1.0)) if g_sum_24h > 0.0 else 0.0,
        "amt_vs_last_ratio": (amt / max(g_last_amt, 1.0)) if (g_last_amt is not None and g_last_amt > 0.0) else 1.0,
        "velocity_accel": g_1h / max(g_24h / 24.0, 0.25),
        "time_since_last_tx": (dt - g_last_dt) if g_last_dt is not None else -1.0,
        "card_distinct_devices": len(g_devs),
        "is_new_device_for_card": 1 if (dev_sig is not None and g_devs and dev_sig not in g_devs) else 0,
        "card_distinct_products": len(g_pcds),
        "is_new_product_for_card": 1 if (pcd is not None and g_pcds and pcd not in g_pcds) else 0,
        "card_distinct_emails": len(g_ems),
        "is_new_email_for_card": 1 if (p_em is not None and g_ems and p_em not in g_ems) else 0,
        "card_id_tx_count": id_cnt,
        "card_id_tx_count_1h": id_1h,
        "card_id_tx_count_24h": id_24h,
        "card_id_amt_to_mean": (amt / (id_sum / id_cnt)) if (id_cnt > 0 and id_sum > 0.0) else 1.0,
        "card_id_time_since_last_tx": (dt - id_last_dt) if id_last_dt is not None else -1.0,
        "card_id_distinct_addrs": len(id_addrs),
        "device_addr_tx_count_24h": da_24h,
        "device_addr_distinct_cards_24h": len(da_cards),
        "email_addr_tx_count_24h": ea_24h,
        "email_addr_distinct_cards_24h": len(ea_cards),
    }


def _normalize_cat_series(series: pd.Series, col: str) -> pd.Series:
    if col in ID_CODE_COLS:
        return series.map(normalize_id_value)
    return series.map(
        lambda v: None if (_is_missing(v) or str(v).strip() == "") else str(v).strip()
    )


def fit_category_levels(df: pd.DataFrame, cat_cols: list[str]) -> dict[str, list[str]]:
    return {
        col: sorted(_normalize_cat_series(df[col], col).dropna().unique().tolist())
        for col in cat_cols
    }


def apply_feature_schema(
    df: pd.DataFrame,
    features: list[str],
    cat_levels: dict[str, list[str]],
) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    for col in features:
        series = df[col] if col in df.columns else pd.Series(np.nan, index=df.index)
        if col in cat_levels:
            norm = _normalize_cat_series(series, col)
            allowed = set(cat_levels[col])
            norm = norm.where(norm.isin(allowed), None)
            out[col] = pd.Categorical(norm, categories=cat_levels[col])
        else:
            out[col] = pd.to_numeric(series, errors="coerce")
    return out
