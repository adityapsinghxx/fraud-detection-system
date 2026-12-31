from __future__ import annotations

import pandas as pd
import pytest

from src.features import (
    APP_FEATURES,
    ENGINEERED_FEATURES,
    RAW_APP_FEATURES,
    V2_APP_FEATURES,
    add_engineered_features,
    apply_feature_schema,
    compute_single_tx_features,
    make_card_group,
    make_card_id_key,
    make_device_signature,
)


def test_make_card_group_and_id_key_isolate_missing():
    assert make_card_group(13926, 321.0, "315.0") == "13926_321_315"
    assert make_card_group(None, 321.0, 315.0) is None
    assert make_card_group(13926, float("nan"), 315.0) is None
    assert make_card_group(13926, 321.0, "") is None
    assert make_card_id_key(13926, 321.0) == "13926_321"
    assert make_card_id_key(13926, None) is None


def test_make_device_signature_ignores_missing():
    assert make_device_signature(None, None) is None
    assert make_device_signature("", "   ") is None
    assert make_device_signature("nan", None) is None
    assert make_device_signature("Desktop", "Windows") == "desktop|windows"


def test_batch_and_single_v3_feature_parity_and_cross_entity():
    rows = [
        {
            "TransactionDT": 1000,
            "TransactionAmt": 50.0,
            "ProductCD": "W",
            "card1": 13926,
            "card2": 321.0,
            "card4": "visa",
            "card6": "debit",
            "addr1": 315.0,
            "P_emaildomain": "gmail.com",
            "R_emaildomain": None,
            "DeviceType": "desktop",
            "DeviceInfo": "Windows",
        },
        {
            "TransactionDT": 1150,  # 150s later -> inside 5m, 1h, 6h, 24h
            "TransactionAmt": 150.25,
            "ProductCD": "W",
            "card1": 13926,
            "card2": 321.0,
            "card4": "visa",
            "card6": "debit",
            "addr1": 315.0,
            "P_emaildomain": "gmail.com",
            "R_emaildomain": "gmail.com",
            "DeviceType": "mobile",
            "DeviceInfo": "iOS Device",
        },
        {
            # Missing addr1: card_group is isolated, yet card1_card2 fallback still tracks card_id_tx_count
            "TransactionDT": 1800,
            "TransactionAmt": 99.5,
            "ProductCD": "C",
            "card1": 13926,
            "card2": 321.0,
            "card4": "visa",
            "card6": "debit",
            "addr1": None,
            "P_emaildomain": "gmail.com",
            "R_emaildomain": None,
            "DeviceType": "desktop",
            "DeviceInfo": "Windows",
        },
        {
            # Different card sharing same device + addr1 + email as row 0 -> cross-entity ring signal
            "TransactionDT": 2400,
            "TransactionAmt": 420.37,
            "ProductCD": "C",
            "card1": 9500,
            "card2": 555.0,
            "card4": "mastercard",
            "card6": "credit",
            "addr1": 315.0,
            "P_emaildomain": "gmail.com",
            "R_emaildomain": "protonmail.com",
            "DeviceType": "desktop",
            "DeviceInfo": "Windows",
        },
        {
            # Returning card 13926_321_315 with missing device, new product & email
            "TransactionDT": 19600,
            "TransactionAmt": 200.0,
            "ProductCD": "H",
            "card1": 13926,
            "card2": 321.0,
            "card4": "visa",
            "card6": "debit",
            "addr1": 315.0,
            "P_emaildomain": "yahoo.com",
            "R_emaildomain": None,
            "DeviceType": None,
            "DeviceInfo": None,
        },
        {
            # >24h later
            "TransactionDT": 95000,
            "TransactionAmt": 100.0,
            "ProductCD": "W",
            "card1": 13926,
            "card2": 321.0,
            "card4": "visa",
            "card6": "debit",
            "addr1": 315.0,
            "P_emaildomain": "gmail.com",
            "R_emaildomain": None,
            "DeviceType": "mobile",
            "DeviceInfo": "Android",
        },
    ]

    batch = add_engineered_features(pd.DataFrame(rows))
    for i, row in enumerate(rows):
        single = compute_single_tx_features(row, rows[:i])
        for col in ENGINEERED_FEATURES:
            val_b = batch.loc[i, col]
            val_s = single[col]
            if isinstance(val_s, str):
                assert str(val_b) == val_s, f"Mismatch row {i} col {col}"
            else:
                assert float(val_b) == pytest.approx(float(val_s), abs=1e-9), f"Mismatch row {i} col {col}"

    # Row 1: 5m window, email match, decimal cents
    assert batch.loc[1, "tx_count_5m"] == 1
    assert batch.loc[1, "email_domain_match"] == 1
    assert batch.loc[1, "amt_cents"] == pytest.approx(0.25)
    assert batch.loc[1, "is_new_device_for_card"] == 1

    # Row 2: missing addr1 -> card_tx_count == 0, fallback card_id_tx_count == 2
    assert batch.loc[2, "card_tx_count"] == 0
    assert batch.loc[2, "is_missing_addr1"] == 1
    assert batch.loc[2, "card_id_tx_count"] == 2

    # Row 3: cross-entity ring detection on device+addr1 and email+addr1
    assert batch.loc[3, "device_addr_tx_count_24h"] == 1
    assert batch.loc[3, "device_addr_distinct_cards_24h"] == 1
    assert batch.loc[3, "email_addr_tx_count_24h"] == 2
    assert batch.loc[3, "email_addr_distinct_cards_24h"] == 1
    assert batch.loc[3, "amt_cents"] == pytest.approx(0.37)

    # Row 4: card 13926_321_315 z-score, new product & new email, missing device isolated
    assert batch.loc[4, "card_tx_count"] == 2
    assert batch.loc[4, "is_missing_device"] == 1
    assert batch.loc[4, "is_new_device_for_card"] == 0
    assert batch.loc[4, "is_new_product_for_card"] == 1
    assert batch.loc[4, "is_new_email_for_card"] == 1
    assert batch.loc[4, "amt_zscore_card"] > 0.0
    assert batch.loc[4, "card_id_tenure_hours"] == pytest.approx((19600 - 1000) / 3600.0)


def test_zero_future_leakage():
    base_rows = [
        {"TransactionDT": 1000, "TransactionAmt": 40.0, "ProductCD": "W", "card1": 100, "card2": 200, "addr1": 300, "P_emaildomain": "a.com", "DeviceType": "desktop", "DeviceInfo": "Win"},
        {"TransactionDT": 2000, "TransactionAmt": 80.0, "ProductCD": "W", "card1": 100, "card2": 200, "addr1": 300, "P_emaildomain": "a.com", "DeviceType": "desktop", "DeviceInfo": "Win"},
        {"TransactionDT": 3000, "TransactionAmt": 5000.0, "ProductCD": "C", "card1": 100, "card2": 200, "addr1": 300, "P_emaildomain": "b.com", "DeviceType": "mobile", "DeviceInfo": "iOS"},
    ]
    altered_future = [dict(r) for r in base_rows]
    altered_future[2]["TransactionAmt"] = 99999.0
    altered_future[2]["DeviceInfo"] = "Linux"
    altered_future[2]["P_emaildomain"] = "evil.ru"

    df_a = add_engineered_features(pd.DataFrame(base_rows))
    df_b = add_engineered_features(pd.DataFrame(altered_future))

    for col in ENGINEERED_FEATURES:
        if isinstance(df_a.loc[0, col], str):
            assert df_a.loc[0, col] == df_b.loc[0, col]
            assert df_a.loc[1, col] == df_b.loc[1, col]
        else:
            assert df_a.loc[0, col] == pytest.approx(df_b.loc[0, col])
            assert df_a.loc[1, col] == pytest.approx(df_b.loc[1, col])


def test_apply_feature_schema_and_feature_tiers():
    from src.features import V3_APP_FEATURES

    assert len(RAW_APP_FEATURES) == 14
    assert len(V2_APP_FEATURES) == 23
    assert len(V3_APP_FEATURES) == 51
    assert len(APP_FEATURES) == 61
    df = pd.DataFrame([{"ProductCD": "UNSEEN_CODE", "TransactionAmt": "42.5"}])
    cat_levels = {"ProductCD": ["C", "H", "R", "S", "W"]}
    out = apply_feature_schema(df, ["ProductCD", "TransactionAmt"], cat_levels)
    assert pd.isna(out.loc[0, "ProductCD"])
    assert float(out.loc[0, "TransactionAmt"]) == pytest.approx(42.5)