from __future__ import annotations

import pandas as pd
import pytest

from src.features import (
    APP_FEATURES,
    ENGINEERED_FEATURES,
    add_engineered_features,
    apply_feature_schema,
    compute_single_tx_features,
    make_card_group,
    make_device_signature,
)


def test_make_card_group_normalizes_and_isolates_missing():
    assert make_card_group(13926, 321.0, "315.0") == "13926_321_315"
    assert make_card_group(None, 321.0, 315.0) is None
    assert make_card_group(13926, float("nan"), 315.0) is None
    assert make_card_group(13926, 321.0, "") is None


def test_make_device_signature_ignores_missing():
    assert make_device_signature(None, None) is None
    assert make_device_signature("", "   ") is None
    assert make_device_signature("nan", None) is None
    assert make_device_signature("Desktop", "Windows") == "desktop|windows"


def test_batch_and_single_feature_parity_and_rolling_windows():
    rows = [
        {"TransactionDT": 1000, "TransactionAmt": 50.0, "card1": 13926, "card2": 321.0, "addr1": 315.0, "DeviceType": "desktop", "DeviceInfo": "Windows"},
        {"TransactionDT": 1600, "TransactionAmt": 150.0, "card1": 13926, "card2": 321.0, "addr1": 315.0, "DeviceType": "mobile", "DeviceInfo": "iOS"},
        # Missing addr1 must NOT pool with card 13926_321_315
        {"TransactionDT": 1800, "TransactionAmt": 99.5, "card1": 13926, "card2": 321.0, "addr1": None, "DeviceType": "desktop", "DeviceInfo": "Windows"},
        # Missing device info must NOT count as a distinct device
        {"TransactionDT": 1900, "TransactionAmt": 75.0, "card1": 13926, "card2": 321.0, "addr1": 315.0, "DeviceType": None, "DeviceInfo": None},
        # 5 hours later (outside 1h window, inside 24h window)
        {"TransactionDT": 19600, "TransactionAmt": 200.0, "card1": 13926, "card2": 321.0, "addr1": 315.0, "DeviceType": "desktop", "DeviceInfo": "Windows"},
        # >24 hours after first rows (only rows 3 & 4 stay in 24h window)
        {"TransactionDT": 95000, "TransactionAmt": 100.0, "card1": 13926, "card2": 321.0, "addr1": 315.0, "DeviceType": "mobile", "DeviceInfo": "Android"},
    ]

    batch = add_engineered_features(pd.DataFrame(rows))
    for i, row in enumerate(rows):
        single = compute_single_tx_features(row, rows[:i])
        for col in ENGINEERED_FEATURES:
            assert float(batch.loc[i, col]) == pytest.approx(float(single[col]), abs=1e-9), f"Mismatch row {i} col {col}"

    # Row 1: 1 prior tx within 1h, new device
    assert batch.loc[1, "card_tx_count"] == 1
    assert batch.loc[1, "tx_count_1h"] == 1
    assert batch.loc[1, "is_new_device_for_card"] == 1

    # Row 2: missing key isolated
    assert batch.loc[2, "card_tx_count"] == 0
    assert batch.loc[2, "time_since_last_tx"] == -1.0

    # Row 3: missing device doesn't mark new device or change distinct count
    assert batch.loc[3, "card_tx_count"] == 2
    assert batch.loc[3, "card_distinct_devices"] == 2
    assert batch.loc[3, "is_new_device_for_card"] == 0

    # Row 4: 0 in 1h, 3 in 24h (rows 0, 1, 3), returning device
    assert batch.loc[4, "card_tx_count"] == 3
    assert batch.loc[4, "tx_count_1h"] == 0
    assert batch.loc[4, "tx_count_24h"] == 3
    assert batch.loc[4, "amt_sum_24h"] == pytest.approx(275.0)
    assert batch.loc[4, "is_new_device_for_card"] == 0

    # Row 5: only row 4 within 24h, third unique device
    assert batch.loc[5, "tx_count_24h"] == 1
    assert batch.loc[5, "card_distinct_devices"] == 2
    assert batch.loc[5, "is_new_device_for_card"] == 1


def test_zero_future_leakage():
    base_rows = [
        {"TransactionDT": 1000, "TransactionAmt": 40.0, "card1": 100, "card2": 200, "addr1": 300, "DeviceType": "desktop", "DeviceInfo": "Win"},
        {"TransactionDT": 2000, "TransactionAmt": 80.0, "card1": 100, "card2": 200, "addr1": 300, "DeviceType": "desktop", "DeviceInfo": "Win"},
        {"TransactionDT": 3000, "TransactionAmt": 5000.0, "card1": 100, "card2": 200, "addr1": 300, "DeviceType": "mobile", "DeviceInfo": "iOS"},
    ]
    altered_future = [dict(r) for r in base_rows]
    altered_future[2]["TransactionAmt"] = 99999.0
    altered_future[2]["DeviceInfo"] = "Linux"

    df_a = add_engineered_features(pd.DataFrame(base_rows))
    df_b = add_engineered_features(pd.DataFrame(altered_future))

    for col in ENGINEERED_FEATURES:
        assert df_a.loc[0, col] == pytest.approx(df_b.loc[0, col])
        assert df_a.loc[1, col] == pytest.approx(df_b.loc[1, col])


def test_apply_feature_schema_masks_unseen_cleanly():
    df = pd.DataFrame([{"ProductCD": "UNSEEN_CODE", "TransactionAmt": "42.5"}])
    cat_levels = {"ProductCD": ["C", "H", "R", "S", "W"]}
    out = apply_feature_schema(df, ["ProductCD", "TransactionAmt"], cat_levels)
    assert len(APP_FEATURES) == 23
    assert pd.isna(out.loc[0, "ProductCD"])
    assert float(out.loc[0, "TransactionAmt"]) == pytest.approx(42.5)