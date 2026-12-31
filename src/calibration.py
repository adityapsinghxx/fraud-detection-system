from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss


def _clip_probs(probs: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    arr = np.asarray(probs, dtype=np.float64)
    return np.clip(arr, eps, 1.0 - eps)


def _to_logits(probs: np.ndarray) -> np.ndarray:
    clipped = _clip_probs(probs)
    return np.log(clipped / (1.0 - clipped))


def fit_platt_calibrator(raw_probs: np.ndarray, y_true: np.ndarray) -> dict[str, Any]:
    logits = _to_logits(raw_probs).reshape(-1, 1)  # Log-odds input
    clf = LogisticRegression(solver="lbfgs", max_iter=500)
    clf.fit(logits, np.asarray(y_true, dtype=np.int64))
    return {
        "method": "platt",
        "coef": float(clf.coef_[0][0]),
        "intercept": float(clf.intercept_[0]),
    }


def fit_isotonic_calibrator(raw_probs: np.ndarray, y_true: np.ndarray) -> dict[str, Any]:
    iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
    iso.fit(np.asarray(raw_probs, dtype=np.float64), np.asarray(y_true, dtype=np.int64))
    return {
        "method": "isotonic",
        "x_thresholds": [float(v) for v in iso.X_thresholds_],
        "y_thresholds": [float(v) for v in iso.y_thresholds_],
    }


def apply_calibrator(raw_probs: np.ndarray, calibrator: dict[str, Any] | None) -> np.ndarray:
    probs = np.asarray(raw_probs, dtype=np.float64)
    if not calibrator:
        return np.clip(probs, 0.0, 1.0)

    method = calibrator.get("method", "none")
    if method == "none":
        return np.clip(probs, 0.0, 1.0)

    if method == "platt":
        coef = float(calibrator["coef"])
        intercept = float(calibrator["intercept"])
        z = coef * _to_logits(probs) + intercept
        return 1.0 / (1.0 + np.exp(-np.clip(z, -40.0, 40.0)))

    if method == "isotonic":
        x_t = np.asarray(calibrator["x_thresholds"], dtype=np.float64)
        y_t = np.asarray(calibrator["y_thresholds"], dtype=np.float64)
        return np.clip(np.interp(probs, x_t, y_t), 0.0, 1.0)

    raise ValueError(f"Unsupported calibrator: {method}")


def compute_ece(probs: np.ndarray, y_true: np.ndarray, n_bins: int = 10) -> float:
    p = np.clip(np.asarray(probs, dtype=np.float64), 0.0, 1.0)
    y = np.asarray(y_true, dtype=np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    total = len(y)
    if total == 0:
        return 0.0

    ece = 0.0
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (p >= lo) & (p <= hi) if i == n_bins - 1 else (p >= lo) & (p < hi)
        if np.any(mask):
            ece += (np.sum(mask) / total) * abs(float(np.mean(p[mask])) - float(np.mean(y[mask])))
    return float(ece)


def evaluate_calibration(probs: np.ndarray, y_true: np.ndarray) -> dict[str, float]:
    p = np.clip(np.asarray(probs, dtype=np.float64), 0.0, 1.0)
    y = np.asarray(y_true, dtype=np.int64)
    return {
        "brier": round(float(brier_score_loss(y, p)), 6),
        "log_loss": round(float(log_loss(y, _clip_probs(p), labels=[0, 1])), 6),
        "ece": round(compute_ece(p, y), 6),
        "pr_auc": round(float(average_precision_score(y, p)), 5),
    }


def select_best_calibrator(
    raw_cal: np.ndarray,
    y_cal: np.ndarray,
    raw_eval: np.ndarray,
    y_eval: np.ndarray,
    max_pr_auc_drop: float = 0.005,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Fit none/platt/isotonic on val_cal, compare on val_eval, pick lowest log_loss without PR-AUC collapse."""
    candidates: list[dict[str, Any]] = [
        {"method": "none"},
        fit_platt_calibrator(raw_cal, y_cal),
        fit_isotonic_calibrator(raw_cal, y_cal),
    ]
    uncal_pr = float(average_precision_score(y_eval, np.clip(raw_eval, 0.0, 1.0)))

    rows: list[dict[str, Any]] = []
    eligible: list[tuple[float, float, dict[str, Any]]] = []
    for cal in candidates:
        probs_eval = apply_calibrator(raw_eval, cal)
        metrics = evaluate_calibration(probs_eval, y_eval)
        pr_drop = uncal_pr - metrics["pr_auc"]
        keeps_rank = pr_drop <= max_pr_auc_drop
        rows.append(
            {
                "method": cal["method"],
                **metrics,
                "pr_auc_delta": round(-pr_drop, 5),
                "selected": False,
            }
        )
        if keeps_rank:
            eligible.append((metrics["log_loss"], metrics["ece"], cal))

    if eligible:
        eligible.sort(key=lambda item: (item[0], item[1]))
        winner = eligible[0][2]
    else:
        winner = candidates[1]  # fallback to Platt

    for row in rows:
        if row["method"] == winner["method"]:
            row["selected"] = True
            break

    return winner, rows


def build_reliability_table(probs: np.ndarray, y_true: np.ndarray, n_bins: int = 10) -> list[dict[str, Any]]:
    p = np.clip(np.asarray(probs, dtype=np.float64), 0.0, 1.0)
    y = np.asarray(y_true, dtype=np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    rows: list[dict[str, Any]] = []

    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (p >= lo) & (p <= hi) if i == n_bins - 1 else (p >= lo) & (p < hi)
        count = int(np.sum(mask))
        if count == 0:
            continue
        mean_pred = float(np.mean(p[mask]))
        actual_rate = float(np.mean(y[mask]))
        rows.append(
            {
                "bucket": f"{int(lo * 100)}-{int(hi * 100)}%",
                "count": count,
                "mean_pred_pct": round(mean_pred * 100.0, 2),
                "actual_fraud_pct": round(actual_rate * 100.0, 2),
                "gap_pct": round((mean_pred - actual_rate) * 100.0, 2),
            }
        )
    return rows