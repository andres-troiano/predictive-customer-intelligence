"""Paired customer-level nonparametric bootstrap for MeanDailyBrier differences."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import roc_auc_score


def customer_mean_squared_error(survival: np.ndarray, y_matrix: np.ndarray) -> np.ndarray:
    """Per-customer mean squared error across the residual grid (MeanDailyBrier contributions)."""
    return np.mean((survival - y_matrix) ** 2, axis=1)


def verify_mdb_equivalence(survival: np.ndarray, y_matrix: np.ndarray, *, atol: float = 1e-12) -> bool:
    from customer_intelligence.m3b.evaluate import mean_daily_brier

    mdb = mean_daily_brier(survival, y_matrix)
    cust = float(np.mean(customer_mean_squared_error(survival, y_matrix)))
    return bool(abs(mdb - cust) <= atol)


def paired_bootstrap_improvements(
    losses: dict[str, np.ndarray],
    *,
    n_boot: int,
    seed: int,
    pairs: list[tuple[str, str]],
) -> dict[str, Any]:
    """Bootstrap Improvement(A over B) = mean(loss_B) - mean(loss_A).

    `losses` maps model key -> per-customer loss vector of length n.
    """
    rng = np.random.default_rng(seed)
    n = len(next(iter(losses.values())))
    out: dict[str, Any] = {"n_boot": n_boot, "seed": seed, "n_customers": n, "pairs": {}}
    for a, b in pairs:
        loss_a = np.asarray(losses[a], dtype=float)
        loss_b = np.asarray(losses[b], dtype=float)
        observed = float(np.mean(loss_b) - np.mean(loss_a))
        boots = np.empty(n_boot, dtype=float)
        for i in range(n_boot):
            idx = rng.integers(0, n, size=n)
            boots[i] = float(np.mean(loss_b[idx]) - np.mean(loss_a[idx]))
        lo, hi = np.quantile(boots, [0.025, 0.975])
        out["pairs"][f"{a}_over_{b}"] = {
            "improvement_point": observed,
            "bootstrap_se": float(np.std(boots, ddof=1)),
            "ci95_low": float(lo),
            "ci95_high": float(hi),
            "definition": "MeanDailyBrier(B) - MeanDailyBrier(A); positive => A better",
        }
    return out


def bootstrap_scalar_differences(
    values: dict[str, np.ndarray],
    *,
    n_boot: int,
    seed: int,
    pairs: list[tuple[str, str]],
) -> dict[str, Any]:
    """Bootstrap mean(value_B) - mean(value_A) for customer-level scalars (e.g. H150 squared error)."""
    rng = np.random.default_rng(seed)
    n = len(next(iter(values.values())))
    out: dict[str, Any] = {"n_boot": n_boot, "seed": seed, "pairs": {}}
    for a, b in pairs:
        va = np.asarray(values[a], dtype=float)
        vb = np.asarray(values[b], dtype=float)
        observed = float(np.mean(vb) - np.mean(va))
        boots = np.empty(n_boot, dtype=float)
        for i in range(n_boot):
            idx = rng.integers(0, n, size=n)
            boots[i] = float(np.mean(vb[idx]) - np.mean(va[idx]))
        lo, hi = np.quantile(boots, [0.025, 0.975])
        out["pairs"][f"{a}_over_{b}"] = {
            "difference_point": observed,
            "bootstrap_se": float(np.std(boots, ddof=1)),
            "ci95_low": float(lo),
            "ci95_high": float(hi),
        }
    return out


def bootstrap_calibration_gaps(
    predicted: dict[str, np.ndarray],
    observed_y: np.ndarray,
    *,
    n_boot: int,
    seed: int,
) -> dict[str, Any]:
    """Bootstrap CI for mean(pred) - mean(y) for each model."""
    rng = np.random.default_rng(seed)
    y = np.asarray(observed_y, dtype=float)
    n = len(y)
    out: dict[str, Any] = {"n_boot": n_boot, "seed": seed, "models": {}}
    for name, s in predicted.items():
        s = np.asarray(s, dtype=float)
        observed = float(np.mean(s) - np.mean(y))
        boots = np.empty(n_boot, dtype=float)
        for i in range(n_boot):
            idx = rng.integers(0, n, size=n)
            boots[i] = float(np.mean(s[idx]) - np.mean(y[idx]))
        lo, hi = np.quantile(boots, [0.025, 0.975])
        out["models"][name] = {
            "signed_gap_point": observed,
            "signed_gap_pp_point": observed * 100.0,
            "bootstrap_se": float(np.std(boots, ddof=1)),
            "ci95_low": float(lo),
            "ci95_high": float(hi),
            "ci95_low_pp": float(lo * 100.0),
            "ci95_high_pp": float(hi * 100.0),
        }
    return out


def bootstrap_auc_differences(
    predicted_risk: dict[str, np.ndarray],
    observed_churn: np.ndarray,
    *,
    n_boot: int,
    seed: int,
    pairs: list[tuple[str, str]],
) -> dict[str, Any]:
    """Optional bootstrap for H150 ROC AUC differences (skip if single-class draws)."""
    rng = np.random.default_rng(seed)
    y = np.asarray(observed_churn, dtype=float)
    n = len(y)
    out: dict[str, Any] = {"n_boot": n_boot, "seed": seed, "pairs": {}, "note": "skips replicates with single class"}

    def _auc(risk: np.ndarray, yy: np.ndarray) -> float | None:
        if len(np.unique(yy)) < 2:
            return None
        if np.allclose(risk, risk[0]):
            return 0.5
        return float(roc_auc_score(yy, risk))

    for a, b in pairs:
        ra = np.asarray(predicted_risk[a], dtype=float)
        rb = np.asarray(predicted_risk[b], dtype=float)
        base_a = _auc(ra, y)
        base_b = _auc(rb, y)
        if base_a is None or base_b is None:
            out["pairs"][f"{a}_minus_{b}"] = {"auc_diff_point": None, "status": "undefined"}
            continue
        observed = base_a - base_b
        boots = []
        for _ in range(n_boot):
            idx = rng.integers(0, n, size=n)
            aa = _auc(ra[idx], y[idx])
            bb = _auc(rb[idx], y[idx])
            if aa is None or bb is None:
                continue
            boots.append(aa - bb)
        if len(boots) < max(50, n_boot // 5):
            out["pairs"][f"{a}_minus_{b}"] = {
                "auc_diff_point": observed,
                "status": "insufficient_valid_replicates",
                "n_valid": len(boots),
            }
            continue
        arr = np.asarray(boots, dtype=float)
        lo, hi = np.quantile(arr, [0.025, 0.975])
        out["pairs"][f"{a}_minus_{b}"] = {
            "auc_diff_point": float(observed),
            "bootstrap_se": float(np.std(arr, ddof=1)),
            "ci95_low": float(lo),
            "ci95_high": float(hi),
            "n_valid": int(len(boots)),
            "status": "ok",
        }
    return out
