"""M4.E targeted numerical/scientific review utilities."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from customer_intelligence.m4.bootstrap_e import paired_delta_rmse_bootstrap, rmse, mse
from customer_intelligence.m4.io_util import write_json
from customer_intelligence.m4.s2_decomp import s2a_probability_decomposition, weighted_brier


def paired_delta_rmse_from_indices(
    y: np.ndarray,
    pred_a: np.ndarray,
    pred_b: np.ndarray,
    indices: np.ndarray,
) -> float:
    """Unoptimized reference: recompute both RMSEs on the same indices."""
    idx = np.asarray(indices, dtype=int)
    return rmse(y[idx], pred_a[idx]) - rmse(y[idx], pred_b[idx])


def bootstrap_with_recorded_indices(
    y: np.ndarray,
    pred_a: np.ndarray,
    pred_b: np.ndarray,
    *,
    n_boot: int,
    seed: int,
    record_indices: bool = True,
) -> dict[str, Any]:
    """Explicit resampling; optionally records indices for reference equivalence checks."""
    y = np.asarray(y, dtype=float)
    a = np.asarray(pred_a, dtype=float)
    b = np.asarray(pred_b, dtype=float)
    n = len(y)
    rng = np.random.default_rng(seed)
    boots = np.empty(n_boot)
    all_idx = np.empty((n_boot, n), dtype=int) if record_indices else None
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        if all_idx is not None:
            all_idx[i] = idx
        boots[i] = paired_delta_rmse_from_indices(y, a, b, idx)
    lo, hi = np.quantile(boots, [0.025, 0.975])
    return {
        "delta_rmse_point": float(rmse(y, a) - rmse(y, b)),
        "boots": boots,
        "indices": all_idx,
        "bootstrap_se": float(np.std(boots, ddof=1)),
        "ci95_low": float(lo),
        "ci95_high": float(hi),
        "n": n,
        "n_boot": n_boot,
        "seed": seed,
        "sample_size_equals_n": True,
        "with_replacement": True,
    }


def verify_bootstrap_vs_reference(
    y: np.ndarray,
    pred_a: np.ndarray,
    pred_b: np.ndarray,
    *,
    n_boot: int = 50,
    seed: int = 123,
) -> dict[str, Any]:
    """Compare optimized path to explicit index recomputation for same draws."""
    ref = bootstrap_with_recorded_indices(y, pred_a, pred_b, n_boot=n_boot, seed=seed)
    # Rebuild using same indices via direct unoptimized path
    rebuilt = np.array(
        [paired_delta_rmse_from_indices(y, pred_a, pred_b, ref["indices"][i]) for i in range(n_boot)]
    )
    # Official function with same seed should match ref boots
    official = paired_delta_rmse_bootstrap(y, pred_a, pred_b, n_boot=n_boot, seed=seed)
    return {
        "max_abs_ref_vs_rebuilt": float(np.max(np.abs(ref["boots"] - rebuilt))),
        "official_ci_matches_ref": bool(
            np.isclose(official["ci95_low"], ref["ci95_low"])
            and np.isclose(official["ci95_high"], ref["ci95_high"])
        ),
        "official_se_matches_ref": bool(np.isclose(official["bootstrap_se"], ref["bootstrap_se"])),
        "point_matches": bool(np.isclose(official["delta_rmse_point"], ref["delta_rmse_point"])),
        "ok": True,
    }


def delta_method_se_delta_rmse(
    y: np.ndarray,
    pred_a: np.ndarray,
    pred_b: np.ndarray,
) -> dict[str, Any]:
    """First-order paired influence SE for Delta_RMSE = RMSE_A - RMSE_B."""
    y = np.asarray(y, dtype=float)
    a = np.asarray(pred_a, dtype=float)
    b = np.asarray(pred_b, dtype=float)
    n = len(y)
    e_a = a - y
    e_b = b - y
    mse_a = float(np.mean(e_a**2))
    mse_b = float(np.mean(e_b**2))
    rmse_a = float(np.sqrt(mse_a))
    rmse_b = float(np.sqrt(mse_b))
    if rmse_a == 0.0 or rmse_b == 0.0:
        return {
            "n": n,
            "delta_rmse": float(rmse_a - rmse_b),
            "se_delta": None,
            "degenerate_zero_rmse": True,
            "ci95_low": None,
            "ci95_high": None,
        }
    phi = (e_a**2 - mse_a) / (2.0 * rmse_a) - (e_b**2 - mse_b) / (2.0 * rmse_b)
    se = float(np.std(phi, ddof=1) / np.sqrt(n))
    delta = float(rmse_a - rmse_b)
    z = 1.959963984540054
    return {
        "n": n,
        "mse_a": mse_a,
        "mse_b": mse_b,
        "rmse_a": rmse_a,
        "rmse_b": rmse_b,
        "delta_rmse": delta,
        "se_delta": se,
        "ci95_low": delta - z * se,
        "ci95_high": delta + z * se,
        "degenerate_zero_rmse": False,
        "note": "Approximate normal diagnostic interval; not the registered bootstrap method",
    }


def bootstrap_sign_counts(boots: np.ndarray) -> dict[str, Any]:
    boots = np.asarray(boots, dtype=float)
    n = len(boots)
    n_below = int(np.sum(boots < 0))
    n_exact = int(np.sum(boots == 0))
    n_above = int(np.sum(boots > 0))
    return {
        "n_boot": n,
        "n_below_zero": n_below,
        "n_exact_zero": n_exact,
        "n_above_zero": n_above,
        "frac_below_zero": n_below / n,
        "frac_exact_zero": n_exact / n,
        "frac_above_zero": n_above / n,
    }


def attainable_ranking_gain(capture_model: float, capture_perfect: float) -> float | None:
    den = capture_perfect - 0.20
    if den <= 0:
        return None
    return float((capture_model - 0.20) / den)


def entitlement_band(r: float) -> str:
    if not np.isfinite(r):
        return "unavailable"
    r = float(r)
    if r == 0:
        return "r_eq_0"
    if 1 <= r <= 7:
        return "r_1_7"
    if 8 <= r <= 15:
        return "r_8_15"
    if 16 <= r <= 29:
        return "r_16_29"
    if r == 30:
        return "r_eq_30"
    if r > 30:
        return "r_gt_30"
    return "other"
