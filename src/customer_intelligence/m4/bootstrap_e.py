"""Paired customer-level bootstrap for monetary RMSE differences."""

from __future__ import annotations

from typing import Any

import numpy as np


def rmse(y: np.ndarray, pred: np.ndarray) -> float:
    e = np.asarray(pred, dtype=float) - np.asarray(y, dtype=float)
    return float(np.sqrt(np.mean(e**2)))


def mse(y: np.ndarray, pred: np.ndarray) -> float:
    e = np.asarray(pred, dtype=float) - np.asarray(y, dtype=float)
    return float(np.mean(e**2))


def paired_delta_rmse_bootstrap(
    y: np.ndarray,
    pred_a: np.ndarray,
    pred_b: np.ndarray,
    *,
    n_boot: int,
    seed: int,
) -> dict[str, Any]:
    """Delta_RMSE = RMSE_A - RMSE_B. Negative favors A. Paired customer resample."""
    y = np.asarray(y, dtype=float)
    a = np.asarray(pred_a, dtype=float)
    b = np.asarray(pred_b, dtype=float)
    n = len(y)
    if not (len(a) == n and len(b) == n):
        raise ValueError("Length mismatch in paired bootstrap")
    point = rmse(y, a) - rmse(y, b)
    rng = np.random.default_rng(seed)
    boots = np.empty(n_boot, dtype=float)
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        boots[i] = rmse(y[idx], a[idx]) - rmse(y[idx], b[idx])
    lo, hi = np.quantile(boots, [0.025, 0.975])
    return {
        "delta_rmse_point": float(point),
        "bootstrap_mean": float(np.mean(boots)),
        "bootstrap_se": float(np.std(boots, ddof=1)),
        "ci95_low": float(lo),
        "ci95_high": float(hi),
        "ci_contains_zero": bool(lo <= 0.0 <= hi),
        "n": n,
        "n_boot": n_boot,
        "seed": seed,
        "definition": "Delta_RMSE = RMSE_A - RMSE_B; negative favors A",
    }


def cross_landmark_d2_bootstrap(
    y30: np.ndarray,
    pred30: np.ndarray,
    y60: np.ndarray,
    pred60: np.ndarray,
    *,
    baseline_mse_30: float,
    baseline_mse_60: float,
    n_boot: int,
    seed: int,
) -> dict[str, Any]:
    """Resample identical F customers jointly for L30 and L60 D2 comparisons."""
    y30 = np.asarray(y30, dtype=float)
    y60 = np.asarray(y60, dtype=float)
    p30 = np.asarray(pred30, dtype=float)
    p60 = np.asarray(pred60, dtype=float)
    n = len(y30)
    if not (len(y60) == n and len(p30) == n and len(p60) == n):
        raise ValueError("Cross-landmark arrays must share identical customer order/length")
    delta_point = rmse(y60, p60) - rmse(y30, p30)
    mse_red_point = 1.0 - mse(y60, p60) / mse(y30, p30)
    skill30 = 1.0 - mse(y30, p30) / baseline_mse_30
    skill60 = 1.0 - mse(y60, p60) / baseline_mse_60
    skill_diff_point = skill60 - skill30

    rng = np.random.default_rng(seed)
    d_rmse = np.empty(n_boot)
    d_mse_red = np.empty(n_boot)
    d_skill = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        r30 = rmse(y30[idx], p30[idx])
        r60 = rmse(y60[idx], p60[idx])
        m30 = mse(y30[idx], p30[idx])
        m60 = mse(y60[idx], p60[idx])
        d_rmse[i] = r60 - r30
        d_mse_red[i] = 1.0 - m60 / m30 if m30 > 0 else np.nan
        s30 = 1.0 - m30 / baseline_mse_30
        s60 = 1.0 - m60 / baseline_mse_60
        d_skill[i] = s60 - s30

    def summarize(point: float, boots: np.ndarray, name: str) -> dict[str, Any]:
        lo, hi = np.quantile(boots, [0.025, 0.975])
        return {
            "name": name,
            "point": float(point),
            "bootstrap_mean": float(np.nanmean(boots)),
            "bootstrap_se": float(np.nanstd(boots, ddof=1)),
            "ci95_low": float(lo),
            "ci95_high": float(hi),
            "ci_contains_zero": bool(lo <= 0.0 <= hi),
        }

    return {
        "n": n,
        "n_boot": n_boot,
        "seed": seed,
        "delta_rmse_L60_minus_L30": summarize(delta_point, d_rmse, "RMSE_L60 - RMSE_L30"),
        "mse_reduction": summarize(mse_red_point, d_mse_red, "1 - MSE_L60/MSE_L30"),
        "skill_change": summarize(skill_diff_point, d_skill, "Skill_L60 - Skill_L30"),
    }
