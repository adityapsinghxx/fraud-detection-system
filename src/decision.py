from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

DEFAULT_COST_POLICY: dict[str, Any] = {
    "F": 0.50,
    "V_friction": 0.0,
    "s": 0.15,
    "d": 0.10,
    "m": 0.20,
    "K": 20.0,
    "max_flagged_rate": 0.12,
    "active_policy": "global_thresholds",
    "baseline_thresholds": {"t_verify": 0.03, "t_block": 0.55},
}


def load_cost_policy(path: str | Path | None = None) -> dict[str, Any]:
    policy = json.loads(json.dumps(DEFAULT_COST_POLICY))
    if path is None:
        return policy
    p = Path(path)
    if not p.exists():
        return policy
    with p.open("r", encoding="utf-8") as f:
        loaded = json.load(f)
    policy.update({k: v for k, v in loaded.items() if k != "baseline_thresholds"})
    if isinstance(loaded.get("baseline_thresholds"), dict):
        policy["baseline_thresholds"].update(loaded["baseline_thresholds"])
    return policy


def compute_expected_costs(prob: float, amount: float, policy: dict[str, Any]) -> dict[str, float]:
    p = float(np.clip(prob, 0.0, 1.0))
    amt = max(0.0, float(amount))
    f_fee = float(policy.get("F", 0.50))
    v_fric = float(policy.get("V_friction", 0.0))
    s_slip = float(policy.get("s", 0.15))
    d_drop = float(policy.get("d", 0.10))
    m_margin = float(policy.get("m", 0.20))
    k_annoy = float(policy.get("K", 20.0))

    approve_cost = p * amt
    verify_cost = f_fee + v_fric + p * s_slip * amt + (1.0 - p) * d_drop * m_margin * amt
    block_cost = (1.0 - p) * (m_margin * amt + k_annoy)
    return {
        "Approve": round(approve_cost, 6),
        "Verify": round(verify_cost, 6),
        "Block": round(block_cost, 6),
    }


def decide_transaction(prob: float, amount: float, policy: dict[str, Any]) -> dict[str, Any]:
    p = float(np.clip(prob, 0.0, 1.0))
    amt = max(0.0, float(amount))
    mode = str(policy.get("active_policy", "global_thresholds"))
    costs = compute_expected_costs(p, amt, policy)
    exposure = p * amt

    if mode == "global_thresholds":
        bt = policy.get("baseline_thresholds") or {}
        t_verify = float(bt.get("t_verify") if bt.get("t_verify") is not None else 0.03)
        t_block = float(bt.get("t_block") if bt.get("t_block") is not None else 0.55)
        if p >= t_block:
            decision = "Block"
        elif p >= t_verify:
            decision = "Verify"
        else:
            decision = "Approve"
        reason = f"Global cutoff ({decision.lower()} at p={p:.2%}, t_verify={t_verify:.2%}, t_block={t_block:.2%})."
    else:
        decision = min(("Approve", "Verify", "Block"), key=lambda k: costs[k])  # Lowest expected cost
        reason = (
            f"Lowest expected cost is {decision} (${costs[decision]:.2f}) "
            f"with exposure ${exposure:.2f}."
        )

    return {
        "decision": decision,
        "policy_mode": mode,
        "expected_dollar_exposure": round(exposure, 4),
        "expected_costs": costs,
        "decision_reason": reason,
    }


def predict_decisions_global(probs: np.ndarray, t_verify: float, t_block: float) -> np.ndarray:
    p = np.asarray(probs, dtype=np.float64)
    return np.where(p >= t_block, "Block", np.where(p >= t_verify, "Verify", "Approve"))


def predict_decisions_amount_aware(
    probs: np.ndarray,
    amounts: np.ndarray,
    policy: dict[str, Any],
) -> np.ndarray:
    p = np.clip(np.asarray(probs, dtype=np.float64), 0.0, 1.0)
    amt = np.maximum(0.0, np.asarray(amounts, dtype=np.float64))
    f_fee = float(policy.get("F", 0.50))
    v_fric = float(policy.get("V_friction", 0.0))
    s_slip = float(policy.get("s", 0.15))
    d_drop = float(policy.get("d", 0.10))
    m_margin = float(policy.get("m", 0.20))
    k_annoy = float(policy.get("K", 20.0))

    c_app = p * amt
    c_ver = f_fee + v_fric + p * s_slip * amt + (1.0 - p) * d_drop * m_margin * amt
    c_blk = (1.0 - p) * (m_margin * amt + k_annoy)

    stack = np.vstack([c_app, c_ver, c_blk])
    idx = np.argmin(stack, axis=0)
    labels = np.array(["Approve", "Verify", "Block"], dtype=object)
    return labels[idx]


def evaluate_policy(
    decisions: np.ndarray,
    y_true: np.ndarray,
    amounts: np.ndarray,
    policy: dict[str, Any],
) -> dict[str, float]:
    """Evaluate realized merchant economics under unified F, s, d, m, K yardstick."""
    dec = np.asarray(decisions, dtype=object)
    y = np.asarray(y_true, dtype=np.int64)
    amt = np.maximum(0.0, np.asarray(amounts, dtype=np.float64))

    f_fee = float(policy.get("F", 0.50))
    s_slip = float(policy.get("s", 0.15))
    d_drop = float(policy.get("d", 0.10))
    m_margin = float(policy.get("m", 0.20))
    k_annoy = float(policy.get("K", 20.0))

    is_fraud = y == 1
    is_app = dec == "Approve"
    is_ver = dec == "Verify"
    is_blk = dec == "Block"

    costs = np.zeros(len(y), dtype=np.float64)
    costs[is_app & is_fraud] = amt[is_app & is_fraud]
    costs[is_ver & is_fraud] = f_fee + s_slip * amt[is_ver & is_fraud]
    costs[is_ver & ~is_fraud] = f_fee + d_drop * m_margin * amt[is_ver & ~is_fraud]
    costs[is_blk & ~is_fraud] = m_margin * amt[is_blk & ~is_fraud] + k_annoy

    baseline_loss = float(np.sum(amt[is_fraud]))
    total_cost = float(np.sum(costs))
    genuine_blocked = int(np.sum(is_blk & ~is_fraud))
    genuine_total = int(np.sum(~is_fraud))
    fraud_approved = int(np.sum(is_app & is_fraud))
    fraud_total = int(np.sum(is_fraud))
    fraud_caught_amt = float(np.sum(amt[(~is_app) & is_fraud]))
    flagged_count = int(np.sum(~is_app))
    flagged_fraud = int(np.sum((~is_app) & is_fraud))

    return {
        "total_realized_cost": round(total_cost, 2),
        "net_savings": round(baseline_loss - total_cost, 2),
        "flagged_rate_pct": round(float(np.mean(~is_app)) * 100.0, 2) if len(y) else 0.0,
        "verify_rate_pct": round(float(np.mean(is_ver)) * 100.0, 2) if len(y) else 0.0,
        "block_rate_pct": round(float(np.mean(is_blk)) * 100.0, 2) if len(y) else 0.0,
        "genuine_blocked_count": genuine_blocked,
        "false_block_rate_pct": round((genuine_blocked / genuine_total) * 100.0, 4) if genuine_total else 0.0,
        "precision_flagged_pct": round((flagged_fraud / flagged_count) * 100.0, 2) if flagged_count else 0.0,
        "missed_fraud_count": fraud_approved,
        "dollar_recall_pct": round((fraud_caught_amt / baseline_loss) * 100.0, 2) if baseline_loss > 0 else 0.0,
        "fraud_recall_pct": round(((fraud_total - fraud_approved) / fraud_total) * 100.0, 2) if fraud_total > 0 else 0.0,
    }


def fit_global_cost_thresholds(
    probs: np.ndarray,
    y_true: np.ndarray,
    amounts: np.ndarray,
    policy: dict[str, Any],
    max_flagged_rate: float = 0.12,
) -> tuple[float, float, float]:
    p = np.asarray(probs, dtype=np.float64)
    grid = np.linspace(0.01, 0.95, 48)
    best_cost = float("inf")
    best_pair = (0.03, 0.55)

    for tv in grid:
        if float(np.mean(p >= tv)) > max_flagged_rate:
            continue  # Enforce <=12% flag cap
        for tb in grid:
            if tb <= tv:
                continue
            dec = predict_decisions_global(p, float(tv), float(tb))
            stats = evaluate_policy(dec, y_true, amounts, policy)
            c = stats["total_realized_cost"]
            if c < best_cost:
                best_cost = c
                best_pair = (float(tv), float(tb))

    if best_cost == float("inf"):
        tv = float(np.quantile(p, 1.0 - max_flagged_rate))
        tb = min(0.95, max(tv + 0.05, float(np.quantile(p, 0.99))))
        dec = predict_decisions_global(p, tv, tb)
        best_cost = evaluate_policy(dec, y_true, amounts, policy)["total_realized_cost"]
        best_pair = (tv, tb)

    return best_pair[0], best_pair[1], round(best_cost, 2)


def fit_constrained_amount_aware_friction(
    probs: np.ndarray,
    amounts: np.ndarray,
    policy: dict[str, Any],
    max_flagged_rate: float = 0.12,
) -> float:
    """Find minimum V_friction >= 0 so amount_aware flags <= max_flagged_rate of traffic."""
    p = np.asarray(probs, dtype=np.float64)
    amt = np.asarray(amounts, dtype=np.float64)

    base_dec = predict_decisions_amount_aware(p, amt, {**policy, "V_friction": 0.0})
    if float(np.mean(base_dec != "Approve")) <= max_flagged_rate:
        return 0.0

    lo, hi = 0.0, 250.0
    # Ensure upper bound satisfies constraint even on high-value datasets
    while float(np.mean(predict_decisions_amount_aware(p, amt, {**policy, "V_friction": hi}) != "Approve")) > max_flagged_rate and hi < 10_000.0:
        hi *= 2.0

    for _ in range(36):
        mid = 0.5 * (lo + hi)
        dec = predict_decisions_amount_aware(p, amt, {**policy, "V_friction": mid})
        if float(np.mean(dec != "Approve")) <= max_flagged_rate:
            hi = mid
        else:
            lo = mid
    return round(hi, 4)