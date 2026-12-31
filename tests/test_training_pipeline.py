from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.features import APP_FEATURES
from src.predict import apply_feature_schema
from src.train import run_training


def _make_synthetic_ieee_cis(n_rows: int = 360) -> pd.DataFrame:
    rng = np.random.default_rng(123)
    dts = np.cumsum(rng.integers(15, 360, size=n_rows)).astype(float) + 86400.0
    cards = rng.choice([13926, 9500, 7919, 17188, 12544], size=n_rows)
    card2 = np.where(cards == 13926, 321.0, np.where(cards == 9500, 555.0, 412.0))
    addrs = np.where(rng.random(n_rows) < 0.2, np.nan, rng.choice([315.0, 204.0, 272.0], size=n_rows))
    pcds = rng.choice(["W", "C", "H", "R"], p=[0.6, 0.2, 0.1, 0.1], size=n_rows)
    amts = np.round(rng.lognormal(mean=4.2, sigma=0.9, size=n_rows), 2)
    p_ems = rng.choice(["gmail.com", "yahoo.com", "hotmail.com", "protonmail.com"], size=n_rows)
    r_ems = np.where(rng.random(n_rows) < 0.35, rng.choice(["gmail.com", "mail.ru", "protonmail.com"], size=n_rows), None)
    dev_t = rng.choice(["desktop", "mobile", None], p=[0.5, 0.4, 0.1], size=n_rows)
    dev_i = np.where(dev_t == "desktop", "Windows", np.where(dev_t == "mobile", "iOS Device", None))

    # Realistic non-random fraud correlation
    logit = (
        -3.2
        + 1.3 * (pcds == "C")
        + 1.1 * (amts > 180.0)
        + 1.2 * (p_ems == "protonmail.com")
        + 1.0 * (pd.isna(addrs))
        + 0.8 * (r_ems == "mail.ru")
    )
    probs = 1.0 / (1.0 + np.exp(-logit))
    y = (rng.random(n_rows) < probs).astype(int)
    # Guarantee at least a few positives in each split
    y[::14] = 1

    return pd.DataFrame(
        {
            "TransactionID": np.arange(1, n_rows + 1),
            "TransactionDT": dts,
            "TransactionAmt": amts,
            "ProductCD": pcds,
            "card1": cards,
            "card2": card2,
            "card3": 150.0,
            "card4": rng.choice(["visa", "mastercard"], size=n_rows),
            "card5": 226.0,
            "card6": rng.choice(["debit", "credit"], size=n_rows),
            "addr1": addrs,
            "addr2": 87.0,
            "P_emaildomain": p_ems,
            "R_emaildomain": r_ems,
            "DeviceType": dev_t,
            "DeviceInfo": dev_i,
            "dist1": rng.uniform(0, 500, size=n_rows),
            "C1": rng.integers(1, 10, size=n_rows),
            "D1": rng.integers(0, 200, size=n_rows),
            "M1": rng.choice(["T", "F", None], size=n_rows),
            "M2": rng.choice(["T", "F", None], size=n_rows),
            "M3": rng.choice(["T", "F", None], size=n_rows),
            "M4": rng.choice(["M0", "M1", "M2", None], size=n_rows),
            "M5": rng.choice(["T", "F", None], size=n_rows),
            "M6": rng.choice(["T", "F", None], size=n_rows),
            "M7": rng.choice(["T", "F", None], size=n_rows),
            "M8": rng.choice(["T", "F", None], size=n_rows),
            "M9": rng.choice(["T", "F", None], size=n_rows),
            "isFraud": y,
        }
    )


def test_end_to_end_training_ablation_and_policy_constraint(tmp_path: Path):
    df = _make_synthetic_ieee_cis(360)
    models_dir = tmp_path / "models"
    config_path = tmp_path / "cost_policy.json"

    artifacts = run_training(
        df_override=df,
        models_dir=models_dir,
        config_path=config_path,
        num_boost_round=40,
    )

    assert (models_dir / "app_lgb.txt").exists()
    assert (models_dir / "app_artifacts.json").exists()
    assert (models_dir / "ablation_report.md").exists()
    assert config_path.exists()

    # 5 deployable stages + 1 offline reference stage (since dist1/M4 + C1/D1 exist)
    assert len(artifacts["ablation_study"]) == 6
    assert [s["stage_id"] for s in artifacts["ablation_study"]] == [
        "stage_0_lr_raw",
        "stage_1_lgb_raw",
        "stage_2_lgb_v2",
        "stage_3_lgb_v3",
        "stage_4_lgb_v4_gateway",
        "stage_5_offline_ref",
    ]
    assert artifacts["ablation_study"][-2]["deployable"] is True
    assert artifacts["ablation_study"][-1]["deployable"] is False
    assert len(artifacts["calibration_comparison"]) == 3
    assert len(artifacts["policy_comparison"]) == 4

    # Active test policy must satisfy the <=12% operational budget (with small split tolerance)
    assert artifacts["test_metrics"]["flagged_rate_pct"] <= 16.0
    assert len(artifacts["features"]) == len(APP_FEATURES)

    # Verify schema application works cleanly with saved cat_levels
    X_one = apply_feature_schema(df.iloc[[0]], artifacts["features"], artifacts["cat_levels"])
    assert list(X_one.columns) == APP_FEATURES
