from __future__ import annotations

import numpy as np
import pytest

from src.calibration import (
    apply_calibrator,
    fit_isotonic_calibrator,
    fit_platt_calibrator,
    select_best_calibrator,
)
from src.decision import (
    compute_expected_costs,
    decide_transaction,
    evaluate_policy,
    fit_constrained_amount_aware_friction,
    fit_global_cost_thresholds,
    predict_decisions_amount_aware,
    predict_decisions_global,
)

BASE_POLICY = {
    "F": 0.50,
    "V_friction": 0.0,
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

    # With V_friction = 10.0, Verify rises by $10 while Approve/Block stay unchanged
    with_friction = compute_expected_costs(0.05, 2000.0, {**BASE_POLICY, "V_friction": 10.0})
    assert with_friction["Verify"] == pytest.approx(63.50)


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


def test_vectorized_decisions_and_constrained_friction_budget():
    probs = np.array([0.01, 0.15, 0.85])
    amounts = np.array([50.0, 500.0, 1000.0])
    y_true = np.array([0, 1, 1])

    dec_aware = predict_decisions_amount_aware(probs, amounts, BASE_POLICY)
    dec_global = predict_decisions_global(probs, 0.03, 0.55)
    assert list(dec_aware) == ["Approve", "Verify", "Block"]
    assert list(dec_global) == ["Approve", "Verify", "Block"]

    stats = evaluate_policy(dec_aware, y_true, amounts, BASE_POLICY)
    assert stats["total_realized_cost"] == pytest.approx(75.5)
    assert stats["genuine_blocked_count"] == 0
    assert stats["net_savings"] == pytest.approx(1500.0 - 75.5)
    assert stats["verify_rate_pct"] == pytest.approx(33.33)
    assert stats["block_rate_pct"] == pytest.approx(33.33)

    tv, tb, cost = fit_global_cost_thresholds(probs, y_true, amounts, BASE_POLICY)
    assert 0.0 <= tv <= tb <= 1.0
    assert cost >= 0.0

    # On larger synthetic portfolio, constrained friction enforces <= 12% flagged rate
    rng = np.random.default_rng(7)
    p_bulk = rng.beta(1.5, 18.0, size=1000)
    amt_bulk = rng.uniform(40.0, 400.0, size=1000)
    unconstrained = predict_decisions_amount_aware(p_bulk, amt_bulk, BASE_POLICY)
    assert float(np.mean(unconstrained != "Approve")) > 0.12

    v_star = fit_constrained_amount_aware_friction(p_bulk, amt_bulk, BASE_POLICY, max_flagged_rate=0.12)
    assert v_star > 0.0
    constrained = predict_decisions_amount_aware(p_bulk, amt_bulk, {**BASE_POLICY, "V_friction": v_star})
    assert float(np.mean(constrained != "Approve")) <= 0.12


def test_calibrators_round_trip_and_selection():
    rng = np.random.default_rng(42)
    raw = rng.uniform(0.01, 0.99, size=500)
    y = (rng.uniform(0.0, 1.0, size=500) < raw).astype(int)

    for cal in ({"method": "none"}, fit_platt_calibrator(raw, y), fit_isotonic_calibrator(raw, y)):
        out = apply_calibrator(raw, cal)
        assert out.shape == raw.shape
        assert np.all((out >= 0.0) & (out <= 1.0))

    winner, table = select_best_calibrator(raw[:250], y[:250], raw[250:], y[250:])
    assert winner["method"] in {"none", "platt", "isotonic"}
    assert len(table) == 3
    assert sum(1 for row in table if row["selected"]) == 1