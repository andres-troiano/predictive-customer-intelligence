"""Monetary evaluation primitives for M4."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def project_nonnegative(raw: np.ndarray) -> np.ndarray:
    return np.maximum(np.asarray(raw, dtype=float), 0.0)


def _safe_div(num: float, den: float) -> float | None:
    if den == 0.0:
        return None
    return float(num / den)


def monetary_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    *,
    y_total: np.ndarray | None = None,
    observed: np.ndarray | None = None,
    acquisition_month: np.ndarray | None = None,
    baseline_mse: float | None = None,
) -> dict[str, Any]:
    """Compute primary monetary metrics. error = prediction - actual."""
    y = np.asarray(y_true, dtype=float)
    p = np.asarray(y_pred, dtype=float)
    if y.shape != p.shape:
        raise ValueError("y_true and y_pred shape mismatch")
    n = int(y.size)
    err = p - y
    mse = float(np.mean(err**2)) if n else float("nan")
    mae = float(np.mean(np.abs(err))) if n else float("nan")
    rmse = float(np.sqrt(mse)) if n else float("nan")
    signed = float(np.mean(err)) if n else float("nan")
    sum_y = float(np.sum(y))
    sum_err = float(np.sum(err))
    agg_rel_remaining = _safe_div(sum_err, sum_y)
    out: dict[str, Any] = {
        "n": n,
        "mean_actual": float(np.mean(y)) if n else None,
        "mean_predicted": float(np.mean(p)) if n else None,
        "mse": mse,
        "rmse": rmse,
        "mae": mae,
        "mean_signed_error": signed,
        "aggregate_relative_error_remaining": agg_rel_remaining,
        "aggregate_relative_error_remaining_zero_denominator": sum_y == 0.0,
        "mse_skill": None,
    }
    if baseline_mse is not None:
        if baseline_mse == 0.0:
            out["mse_skill"] = None
            out["mse_skill_zero_denominator"] = True
        else:
            out["mse_skill"] = float(1.0 - mse / baseline_mse)
            out["mse_skill_zero_denominator"] = False

    if y_total is not None and observed is not None:
        yt = np.asarray(y_total, dtype=float)
        obs = np.asarray(observed, dtype=float)
        v_hat = obs + p
        err_tot = v_hat - yt
        # Identity: err_tot should equal err when obs + y = yt
        out["aggregate_relative_error_total"] = _safe_div(float(np.sum(err_tot)), float(np.sum(yt)))
        out["aggregate_relative_error_total_zero_denominator"] = float(np.sum(yt)) == 0.0
        out["remaining_vs_total_error_max_abs_diff"] = float(np.max(np.abs(err_tot - err))) if n else 0.0
    else:
        out["aggregate_relative_error_total"] = None

    if acquisition_month is not None and n:
        months = pd.Series(acquisition_month)
        tmp = pd.DataFrame({"month": months.astype(str), "err": err, "y": y})
        if y_total is not None:
            tmp["y_total"] = np.asarray(y_total, dtype=float)
        grp = tmp.groupby("month", sort=True)
        cohort_signed = grp["err"].sum()
        num = float(np.sum(np.abs(cohort_signed.to_numpy())))
        out["cohort_wape_remaining"] = _safe_div(num, sum_y)
        out["cohort_wape_remaining_zero_denominator"] = sum_y == 0.0
        out["cohort_aggregate_signed_errors"] = {
            str(k): float(v) for k, v in cohort_signed.items()
        }
        if y_total is not None:
            sum_tot = float(np.sum(tmp["y_total"]))
            out["cohort_wape_total"] = _safe_div(num, sum_tot)
            out["cohort_wape_total_zero_denominator"] = sum_tot == 0.0
        else:
            out["cohort_wape_total"] = None
    else:
        out["cohort_wape_remaining"] = None
        out["cohort_wape_total"] = None

    return out


def projection_diagnostics(y_true: np.ndarray, raw: np.ndarray) -> dict[str, Any]:
    y = np.asarray(y_true, dtype=float)
    r = np.asarray(raw, dtype=float)
    scored = project_nonnegative(r)
    neg = r < 0
    n_neg = int(neg.sum())
    raw_m = monetary_metrics(y, r)
    proj_m = monetary_metrics(y, scored)
    # For nonnegative targets, projection cannot increase |e| or e^2 for those rows
    if n_neg and (y >= 0).all():
        # On negative-pred rows, scored=0; |0-y|=y <= |r-y| when r<0 and y>=0
        abs_ok = bool(np.all(np.abs(scored[neg] - y[neg]) <= np.abs(r[neg] - y[neg]) + 1e-12))
        sq_ok = bool(np.all((scored[neg] - y[neg]) ** 2 <= (r[neg] - y[neg]) ** 2 + 1e-12))
    else:
        abs_ok = True
        sq_ok = True
    return {
        "n": int(y.size),
        "n_negative_raw": n_neg,
        "negative_rate": float(n_neg / y.size) if y.size else None,
        "mean_magnitude_among_negative": float(np.mean(-r[neg])) if n_neg else None,
        "min_raw_prediction": float(np.min(r)) if y.size else None,
        "raw": {k: raw_m[k] for k in ("rmse", "mae", "mean_signed_error", "aggregate_relative_error_remaining")},
        "projected": {
            k: proj_m[k]
            for k in ("rmse", "mae", "mean_signed_error", "aggregate_relative_error_remaining")
        },
        "projection_does_not_increase_abs_or_sq_error_on_negatives": abs_ok and sq_ok,
    }


def cross_landmark_reduction(mse_l30: float, mse_l60: float, skill_l30: float | None, skill_l60: float | None) -> dict[str, Any]:
    return {
        "mse_reduction_L60_vs_L30": None if mse_l30 == 0 else float(1.0 - mse_l60 / mse_l30),
        "mse_skill_diff_L60_minus_L30": (
            None if skill_l30 is None or skill_l60 is None else float(skill_l60 - skill_l30)
        ),
    }
