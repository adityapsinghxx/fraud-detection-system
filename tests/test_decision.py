from __future__ import annotations

import numpy as np
import pytest

from src.calibration import apply_calibrator, fit_isotonic_calibrator, fit_platt_calibrator
from src.decision import (
    compute_expected_costs,
    decide_transaction,
    evaluate_policy,
    fit_global_cost_thresholds,
    predict_decisions_amount_aware,
    predict_decisions_global,
)

BASE_POLICY = {
    "F": 0.50,
    "s": 0.15,
    "d": 0.10,
    "m": 0.20,
    "K": 20.0,
    "active_policy": "amount_aware",
    "baseline_thresholds": {"t_verify": 0.03, "t_block": 0.55},
}


def test_expected_cost_exact_arithmetic():
    # At p=0.05, A=2000:
    # Approve = 0.05 * 2000 = 100.00
    # Verify  = 0.50 + 0.05 * 0.15 * 2000 + 0.95 * 0.10 * 0.20 * 2000 = 0.50 + 15.00 + 38.00 = 53.50
    # Block   = 0.95 * (0.20 * 2000 + 20) = 0.95 * 420 = 399.00
    costs = compute_expected_costs(0.05, 2000.0, BASE_POLICY)
    assert costs["Approve"] == pytest.approx(100.00)
    assert costs["Verify"] == pytest.approx(53.50)
    assert costs["Block"] == pytest.approx(399.00)


def test_amount_sensitivity_and_boundaries():
    assert decide_transaction(0.0, 250.0, BASE_POLICY)["decision"] == "Approve"
    assert decide_transaction(1.0, 250.0, BASE_POLICY)["decision"] == "Block"

    # Same intermediate probability -> larger amount gets stricter action
    assert decide_transaction(0.05, 15.0, BASE_POLICY)["decision"] == "Approve"
    assert decide_transaction(0.05, 2000.0, BASE_POLICY)["decision"] == "Verify"
    assert decide_transaction(0.60, 15.0, BASE_POLICY)["decision"] == "Verify"
    assert decide_transaction(0.60, 2000.0, BASE_POLICY)["decision"] == "Block"


def test_global_thresholds_fallback_mode():
    pol = {**BASE_POLICY, "active_policy": "global_thresholds"}
    assert decide_transaction(0.01, 5000.0, pol)["decision"] == "Approve"
    assert decide_transaction(0.10, 10.0, pol)["decision"] == "Verify"
    assert decide_transaction(0.70, 10.0, pol)["decision"] == "Block"


def test_vectorized_decisions_and_realized_evaluation():
    probs = np.array([0.01, 0.15, 0.85])
    amounts = np.array([50.0, 500.0, 1000.0])
    y_true = np.array([0, 1, 1])

    dec_aware = predict_decisions_amount_aware(probs, amounts, BASE_POLICY)
    dec_global = predict_decisions_global(probs, 0.03, 0.55)
    assert list(dec_aware) == ["Approve", "Verify", "Block"]
    assert list(dec_global) == ["Approve", "Verify", "Block"]

    stats = evaluate_policy(dec_aware, y_true, amounts, BASE_POLICY)
    # Approve(y=0)=0, Verify(y=1,A=500)=0.5 + 0.15*500 = 75.5, Block(y=1)=0 -> total=75.5
    assert stats["total_realized_cost"] == pytest.approx(75.5)
    assert stats["genuine_blocked_count"] == 0
    assert stats["net_savings"] == pytest.approx(1500.0 - 75.5)

    tv, tb, cost = fit_global_cost_thresholds(probs, y_true, amounts, BASE_POLICY)
    assert 0.0 <= tv <= tb <= 1.0
    assert cost >= 0.0


def test_calibrators_round_trip():
    rng = np.random.default_rng(42)
    raw = rng.uniform(0.01, 0.99, size=400)
    y = (rng.uniform(0.0, 1.0, size=400) < raw).astype(int)

    for cal in ({"method": "none"}, fit_platt_calibrator(raw, y), fit_isotonic_calibrator(raw, y)):
        out = apply_calibrator(raw, cal)
        assert out.shape == raw.shape
        assert np.all((out >= 0.0) & (out <= 1.0))