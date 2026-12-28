from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_POLICY_PATH = BASE_DIR / "config" / "cost_policy.json"

ACTIONS = ("Approve", "Verify", "Block")


def load_cost_policy(path: str | Path = DEFAULT_POLICY_PATH) -> dict[str, Any]:
    """Load cost assumptions and active decision policy from JSON."""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def compute_expected_costs(prob: float, amount: float, policy: dict[str, Any]) -> dict[str, float]:
    """
    Compute expected dollar cost of Approve, Verify, and Block for calibrated probability `prob`
    and transaction amount `amount`.
    """
    p = float(np.clip(prob, 0.0, 1.0))
    a = float(amount)
    F = float(policy["F"])
    s = float(policy["s"])
    d = float(policy["d"])
    m = float(policy["m"])
    K = float(policy["K"])

    return {
        "Approve": p * a,
        "Verify": F + p * s * a + (1.0 - p) * d * m * a,
        "Block": (1.0 - p) * (m * a + K),
    }


def decide_transaction(prob: float, amount: float, policy: dict[str, Any]) -> dict[str, Any]:
    """Return decision, policy mode, plain-English reason, and expected-cost breakdown."""
    p = float(np.clip(prob, 0.0, 1.0))
    a = float(amount)
    costs = compute_expected_costs(p, a, policy)
    rounded_costs = {k: round(v, 2) for k, v in costs.items()}
    mode = policy.get("active_policy", "amount_aware")

    if mode == "global_thresholds":
        thresholds = policy.get("baseline_thresholds") or {}
        t_verify = thresholds.get("t_verify")
        t_block = thresholds.get("t_block")
        if t_verify is None or t_block is None:
            raise ValueError("baseline_thresholds (t_verify, t_block) must be set for global_thresholds mode.")
        t_verify = float(t_verify)
        t_block = float(t_block)

        if p >= t_block:
            decision = "Block"
            reason = f"Block: risk score ({p:.1%}) meets or exceeds the {t_block:.1%} Block cutoff."
        elif p >= t_verify:
            decision = "Verify"
            reason = f"Verify: risk score ({p:.1%}) falls between the {t_verify:.1%} Verify and {t_block:.1%} Block cutoffs."
        else:
            decision = "Approve"
            reason = f"Approve: risk score ({p:.1%}) is below the {t_verify:.1%} Verify cutoff."
    else:
        mode = "amount_aware"
        # Tie-breaking order prefers lower customer friction: Approve < Verify < Block
        decision = min(ACTIONS, key=lambda act: (costs[act], ACTIONS.index(act)))
        reason = f"{decision}: cheapest option for a ${a:,.2f} payment at {p:.1%} risk."

    return {
        "decision": decision,
        "policy_mode": mode,
        "decision_reason": reason,
        "expected_costs": rounded_costs,
    }


def predict_decisions_amount_aware(
    probs: np.ndarray,
    amounts: np.ndarray,
    policy: dict[str, Any],
) -> np.ndarray:
    """Vectorized amount-aware expected-cost decision rule."""
    p = np.clip(np.asarray(probs, dtype=np.float64), 0.0, 1.0)
    a = np.asarray(amounts, dtype=np.float64)
    F = float(policy["F"])
    s = float(policy["s"])
    d = float(policy["d"])
    m = float(policy["m"])
    K = float(policy["K"])

    cost_approve = p * a
    cost_verify = F + p * s * a + (1.0 - p) * d * m * a
    cost_block = (1.0 - p) * (m * a + K)

    # np.argmin picks the earliest index on exact ties: 0=Approve, 1=Verify, 2=Block
    stacked = np.vstack([cost_approve, cost_verify, cost_block])
    idx = np.argmin(stacked, axis=0)
    return np.array(ACTIONS, dtype=object)[idx]


def predict_decisions_global(
    probs: np.ndarray,
    t_verify: float,
    t_block: float,
) -> np.ndarray:
    """Vectorized global probability threshold baseline."""
    p = np.asarray(probs, dtype=np.float64)
    decisions = np.full(len(p), "Approve", dtype=object)
    decisions[p >= float(t_verify)] = "Verify"
    decisions[p >= float(t_block)] = "Block"
    return decisions


def compute_realized_costs(
    decisions: np.ndarray,
    y_true: np.ndarray,
    amounts: np.ndarray,
    policy: dict[str, Any],
) -> np.ndarray:
    """Compute exact per-transaction realized dollar cost on labeled data."""
    dec = np.asarray(decisions, dtype=object)
    y = np.asarray(y_true, dtype=np.float64)
    a = np.asarray(amounts, dtype=np.float64)
    F = float(policy["F"])
    s = float(policy["s"])
    d = float(policy["d"])
    m = float(policy["m"])
    K = float(policy["K"])

    cost_approve = y * a
    cost_verify = F + y * s * a + (1.0 - y) * d * m * a
    cost_block = (1.0 - y) * (m * a + K)

    return np.where(
        dec == "Approve",
        cost_approve,
        np.where(dec == "Verify", cost_verify, cost_block),
    )


def evaluate_policy(
    decisions: np.ndarray,
    y_true: np.ndarray,
    amounts: np.ndarray,
    policy: dict[str, Any],
) -> dict[str, float | int]:
    """Compute financial and operational metrics for a set of decisions on labeled data."""
    dec = np.asarray(decisions, dtype=object)
    y = np.asarray(y_true, dtype=np.int64)
    a = np.asarray(amounts, dtype=np.float64)
    s = float(policy["s"])

    realized = compute_realized_costs(dec, y, a, policy)
    total_cost = float(realized.sum())

    total_fraud_dollars = float(a[y == 1].sum())
    approve_all_cost = total_fraud_dollars
    net_savings = approve_all_cost - total_cost

    # Effective fraud dollars lost = 100% of approved fraud + slip-through share `s` of verified fraud
    fraud_approved = (y == 1) & (dec == "Approve")
    fraud_verified = (y == 1) & (dec == "Verify")
    fraud_dollars_missed = float(a[fraud_approved].sum() + s * a[fraud_verified].sum())
    dollar_fraud_recall = (
        1.0 - (fraud_dollars_missed / total_fraud_dollars) if total_fraud_dollars > 0 else 0.0
    )

    genuine_mask = y == 0
    genuine_total = int(genuine_mask.sum())
    genuine_blocked = int((genuine_mask & (dec == "Block")).sum())
    genuine_verified = int((genuine_mask & (dec == "Verify")).sum())

    n = len(dec)
    return {
        "total_realized_cost": round(total_cost, 2),
        "approve_all_cost": round(approve_all_cost, 2),
        "net_savings": round(net_savings, 2),
        "fraud_dollars_missed": round(fraud_dollars_missed, 2),
        "dollar_fraud_recall_pct": round(dollar_fraud_recall * 100.0, 2),
        "genuine_blocked_count": genuine_blocked,
        "genuine_blocked_pct": round((genuine_blocked / genuine_total) * 100.0, 3) if genuine_total else 0.0,
        "genuine_verified_count": genuine_verified,
        "genuine_verified_pct": round((genuine_verified / genuine_total) * 100.0, 3) if genuine_total else 0.0,
        "approve_rate_pct": round(float((dec == "Approve").mean()) * 100.0, 2) if n else 0.0,
        "verify_rate_pct": round(float((dec == "Verify").mean()) * 100.0, 2) if n else 0.0,
        "block_rate_pct": round(float((dec == "Block").mean()) * 100.0, 2) if n else 0.0,
    }


def fit_global_cost_thresholds(
    probs: np.ndarray,
    y_true: np.ndarray,
    amounts: np.ndarray,
    policy: dict[str, Any],
    n_grid: int = 120,
) -> tuple[float, float, float]:
    """
    Find global (t_verify, t_block) thresholds minimizing total realized cost on calibration data.
    Uses prefix sums on sorted probabilities so a dense grid search runs in milliseconds.
    """
    p = np.asarray(probs, dtype=np.float64)
    y = np.asarray(y_true, dtype=np.float64)
    a = np.asarray(amounts, dtype=np.float64)
    F = float(policy["F"])
    s = float(policy["s"])
    d = float(policy["d"])
    m = float(policy["m"])
    K = float(policy["K"])

    order = np.argsort(p, kind="mergesort")
    p_sorted = p[order]
    y_sorted = y[order]
    a_sorted = a[order]

    c_approve = y_sorted * a_sorted
    c_verify = F + y_sorted * s * a_sorted + (1.0 - y_sorted) * d * m * a_sorted
    c_block = (1.0 - y_sorted) * (m * a_sorted + K)

    pref_a = np.concatenate([[0.0], np.cumsum(c_approve)])
    pref_v = np.concatenate([[0.0], np.cumsum(c_verify)])
    pref_b = np.concatenate([[0.0], np.cumsum(c_block)])
    total_b = pref_b[-1]

    # Combine uniform and quantile grids so both low- and high-risk tails are finely covered
    quantiles = np.quantile(p_sorted, np.linspace(0.01, 0.999, n_grid))
    uniform = np.linspace(0.005, 0.98, n_grid)
    candidates = np.unique(np.concatenate([[0.0], quantiles, uniform, [1.01]]))
    idxs = np.searchsorted(p_sorted, candidates, side="left")

    best_cost = float("inf")
    best_tv = 0.05
    best_tb = 0.50

    for i_v, idx_v in enumerate(idxs):
        base_a_minus_v = pref_a[idx_v] - pref_v[idx_v]
        # Evaluate all t_block >= t_verify at once
        tail_idxs = idxs[i_v:]
        costs = base_a_minus_v + pref_v[tail_idxs] + (total_b - pref_b[tail_idxs])
        j_rel = int(np.argmin(costs))
        if costs[j_rel] < best_cost:
            best_cost = float(costs[j_rel])
            best_tv = float(min(candidates[i_v], 1.0))
            best_tb = float(min(candidates[i_v + j_rel], 1.0))

    return round(best_tv, 6), round(best_tb, 6), round(best_cost, 2)