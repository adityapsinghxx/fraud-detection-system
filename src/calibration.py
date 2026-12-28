from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss


def _clip_probs(probs: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    return np.clip(np.asarray(probs, dtype=np.float64), eps, 1.0 - eps)


def _logit(probs: np.ndarray) -> np.ndarray:
    p = _clip_probs(probs)
    return np.log(p / (1.0 - p))


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -50.0, 50.0)))


def fit_platt_calibrator(raw_probs: np.ndarray, y_true: np.ndarray) -> dict[str, Any]:
    """Fit Platt scaling (logistic regression on log-odds) and return JSON-safe parameters."""
    logits = _logit(raw_probs).reshape(-1, 1)
    y = np.asarray(y_true, dtype=np.int64)
    lr = LogisticRegression(C=1e6, solver="lbfgs", max_iter=500)
    lr.fit(logits, y)
    return {
        "method": "platt",
        "coef": float(lr.coef_[0, 0]),
        "intercept": float(lr.intercept_[0]),
    }


def fit_isotonic_calibrator(raw_probs: np.ndarray, y_true: np.ndarray) -> dict[str, Any]:
    """Fit Isotonic Regression and export piecewise-linear knots as JSON-safe lists."""
    p = np.clip(np.asarray(raw_probs, dtype=np.float64), 0.0, 1.0)
    y = np.asarray(y_true, dtype=np.float64)
    iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
    iso.fit(p, y)
    return {
        "method": "isotonic",
        "x_thresholds": [float(x) for x in iso.X_thresholds_],
        "y_thresholds": [float(v) for v in iso.y_thresholds_],
    }


def apply_calibrator(raw_probs: np.ndarray, calibrator: dict[str, Any]) -> np.ndarray:
    """Apply a JSON-serialized calibrator ('none', 'platt', or 'isotonic') to raw probabilities."""
    p = np.asarray(raw_probs, dtype=np.float64)
    method = calibrator.get("method", "none")

    if method == "none":
        return np.clip(p, 0.0, 1.0)
    if method == "platt":
        z = float(calibrator["coef"]) * _logit(p) + float(calibrator["intercept"])
        return np.clip(_sigmoid(z), 0.0, 1.0)
    if method == "isotonic":
        x_t = np.asarray(calibrator["x_thresholds"], dtype=np.float64)
        y_t = np.asarray(calibrator["y_thresholds"], dtype=np.float64)
        return np.clip(np.interp(np.clip(p, 0.0, 1.0), x_t, y_t), 0.0, 1.0)

    raise ValueError(f"Unsupported calibration method: {method}")


def compute_ece(probs: np.ndarray, y_true: np.ndarray, n_bins: int = 10) -> float:
    """Compute uniform-width Expected Calibration Error (ECE)."""
    p = np.clip(np.asarray(probs, dtype=np.float64), 0.0, 1.0)
    y = np.asarray(y_true, dtype=np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(p)
    if n == 0:
        return 0.0

    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (p >= lo) & (p <= hi if i == n_bins - 1 else p < hi)
        cnt = int(mask.sum())
        if cnt > 0:
            ece += (cnt / n) * abs(float(p[mask].mean()) - float(y[mask].mean()))
    return float(ece)


def evaluate_calibration(probs: np.ndarray, y_true: np.ndarray) -> dict[str, float]:
    """Return Brier score, Log Loss, and ECE."""
    p = _clip_probs(probs)
    y = np.asarray(y_true, dtype=np.int64)
    return {
        "brier": round(float(brier_score_loss(y, p)), 6),
        "log_loss": round(float(log_loss(y, p)), 6),
        "ece": round(compute_ece(p, y, n_bins=10), 6),
    }


def build_reliability_table(probs: np.ndarray, y_true: np.ndarray) -> list[dict[str, Any]]:
    """
    Build reliability buckets tuned to fraud risk bands (including a dedicated 15%-25% band
    around 20% to check whether scores near 20% actually average ~20% fraud).
    """
    p = np.clip(np.asarray(probs, dtype=np.float64), 0.0, 1.0)
    y = np.asarray(y_true, dtype=np.float64)
    edges = [0.0, 0.02, 0.05, 0.10, 0.15, 0.25, 0.40, 0.60, 0.80, 1.0001]
    rows: list[dict[str, Any]] = []

    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (p >= lo) & (p < hi)
        cnt = int(mask.sum())
        if cnt == 0:
            continue
        mean_pred = float(p[mask].mean())
        actual_rate = float(y[mask].mean())
        rows.append(
            {
                "bucket": f"{lo*100:.0f}%-{min(hi, 1.0)*100:.0f}%",
                "count": cnt,
                "mean_pred_pct": round(mean_pred * 100.0, 2),
                "actual_fraud_pct": round(actual_rate * 100.0, 2),
                "gap_pct": round((mean_pred - actual_rate) * 100.0, 2),
            }
        )
    return rows