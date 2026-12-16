"""Pure descriptive statistics helpers for M4.A (testable without DuckDB)."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
from typing import Any, Sequence

import numpy as np


def _as_float_array(y: Sequence[float] | np.ndarray) -> np.ndarray:
    arr = np.asarray(y, dtype=float)
    if arr.ndim != 1:
        raise ValueError("y must be 1-d")
    return arr


def summarize_continuous(
    y: Sequence[float] | np.ndarray,
    *,
    percentiles: Sequence[float],
    skewness_convention: str = "fisher_sample_g1_bias_corrected_false",
) -> dict[str, Any]:
    """Population-aware summary for a complete (non-null) numeric vector."""
    arr = _as_float_array(y)
    n = int(arr.size)
    if n == 0:
        return {
            "n": 0,
            "mean": None,
            "std": None,
            "cv": None,
            "min": None,
            "max": None,
            "iqr": None,
            "skewness": None,
            "skewness_convention": skewness_convention,
            "percentiles": {},
        }
    mean = float(np.mean(arr))
    # Population std (ddof=0) for CV consistency with variance decomposition.
    std = float(np.std(arr, ddof=0))
    cv = float(std / mean) if mean != 0 else None
    q = {
        str(p): float(np.percentile(arr, p))
        for p in percentiles
    }
    iqr = float(q.get("75", np.percentile(arr, 75)) - q.get("25", np.percentile(arr, 25)))
    skew = None
    if n >= 3 and skewness_convention == "fisher_sample_g1_bias_corrected_false":
        # scipy.stats.skew(..., bias=False) Fisher-Pearson sample skewness.
        m3 = float(np.mean((arr - mean) ** 3))
        m2 = float(np.mean((arr - mean) ** 2))
        if m2 > 0:
            g1 = m3 / (m2**1.5)
            # bias-corrected Fisher g1
            skew = float(np.sqrt(n * (n - 1)) / (n - 2) * g1) if n > 2 else float(g1)
    elif n >= 3:
        m3 = float(np.mean((arr - mean) ** 3))
        m2 = float(np.mean((arr - mean) ** 2))
        skew = float(m3 / (m2**1.5)) if m2 > 0 else None
    return {
        "n": n,
        "mean": mean,
        "std": std,
        "cv": cv,
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
        "iqr": iqr,
        "skewness": skew,
        "skewness_convention": skewness_convention,
        "percentiles": q,
    }


def zero_positive_split(y: Sequence[float] | np.ndarray) -> dict[str, Any]:
    arr = _as_float_array(y)
    n = int(arr.size)
    n_zero = int(np.sum(arr == 0))
    n_pos = int(np.sum(arr > 0))
    n_neg = int(np.sum(arr < 0))
    return {
        "n": n,
        "n_zero": n_zero,
        "n_positive": n_pos,
        "n_negative": n_neg,
        "frac_zero": (n_zero / n) if n else None,
        "frac_positive": (n_pos / n) if n else None,
    }


def concentration_shares(
    y: Sequence[float] | np.ndarray,
    *,
    fractions: Sequence[float],
    ids: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Share of total Y held by top fractions after deterministic ranking.

    Tie rule: sort by Y descending, then id ascending (or synthetic index).
    Take k = max(1, round(n * frac)) leading rows.
    """
    arr = _as_float_array(y)
    n = int(arr.size)
    total = float(np.sum(arr))
    if ids is None:
        id_arr = np.array([f"{i:08d}" for i in range(n)])
    else:
        id_arr = np.asarray(list(ids), dtype=str)
        if id_arr.size != n:
            raise ValueError("ids length must match y")
    order = np.lexsort((id_arr, -arr))
    ranked = arr[order]
    out: dict[str, Any] = {
        "n": n,
        "sum_y": total,
        "tie_rule": "sort_Y_desc_then_id_asc; k=max(1,round(n*frac))",
        "by_fraction": {},
    }
    for frac in fractions:
        k = max(1, int(round(n * float(frac)))) if n else 0
        top = ranked[:k] if k else np.array([], dtype=float)
        share = float(np.sum(top) / total) if total != 0 and k else None
        out["by_fraction"][str(frac)] = {
            "k": k,
            "inclusive_threshold_y": float(top[-1]) if k else None,
            "sum_top": float(np.sum(top)) if k else 0.0,
            "share_of_total_y": share,
        }
    return out


def variance_decomposition_by_count(
    y: Sequence[float] | np.ndarray,
    n_count: Sequence[int] | np.ndarray,
) -> dict[str, Any]:
    """Population-moment law of total variance: Var(Y)=Var(E[Y|N])+E[Var(Y|N)]."""
    y_arr = _as_float_array(y)
    n_arr = np.asarray(n_count, dtype=int)
    if y_arr.size != n_arr.size:
        raise ValueError("y and n_count length mismatch")
    n = int(y_arr.size)
    if n == 0:
        return {
            "n": 0,
            "var_y": None,
            "var_between": None,
            "var_within": None,
            "frac_between": None,
            "reconciles": True,
        }
    ybar = float(np.mean(y_arr))
    var_y = float(np.mean((y_arr - ybar) ** 2))
    var_between = 0.0
    var_within = 0.0
    groups: dict[str, Any] = {}
    for k in sorted(set(n_arr.tolist())):
        mask = n_arr == k
        yk = y_arr[mask]
        nk = int(yk.size)
        ybark = float(np.mean(yk))
        var_k = float(np.mean((yk - ybark) ** 2))
        w = nk / n
        var_between += w * (ybark - ybar) ** 2
        var_within += w * var_k
        groups[str(k)] = {
            "n_customers": nk,
            "weight": w,
            "mean_y": ybark,
            "var_y": var_k,
        }
    recon = abs((var_between + var_within) - var_y) <= 1e-9 * max(1.0, abs(var_y))
    return {
        "n": n,
        "mean_y": ybar,
        "var_y": var_y,
        "var_between": float(var_between),
        "var_within": float(var_within),
        "frac_between": (float(var_between) / var_y) if var_y > 0 else None,
        "reconciles": bool(recon),
        "absolute_recon_error": float(abs((var_between + var_within) - var_y)),
        "groups": groups,
        "convention": "population moments: mean((y-ybar)^2); weights n_k/n",
    }


def three_component_variance_decomposition(
    y: Sequence[float] | np.ndarray,
    n_count: Sequence[int] | np.ndarray,
) -> dict[str, Any]:
    """Decompose Var(Y) into zero-mass, between-positive-N, and within-positive-N.

    Let Z = 1[N > 0], q = P(Z = 1). Population-moment identity:

        Var(Y) = Var(E[Y|Z])
               + q * Var(E[Y|N] | Z=1)
               + q * E[Var(Y|N) | Z=1]

    The last two terms are computed on the N>0 subpopulation, then scaled by q.
    """
    y_arr = _as_float_array(y)
    n_arr = np.asarray(n_count, dtype=int)
    if y_arr.size != n_arr.size:
        raise ValueError("y and n_count length mismatch")
    n = int(y_arr.size)
    if n == 0:
        return {
            "n": 0,
            "var_y": None,
            "component_A_any_payment": None,
            "component_B_between_positive_counts": None,
            "component_C_within_positive_counts": None,
            "reconciles": True,
        }

    ybar = float(np.mean(y_arr))
    var_y = float(np.mean((y_arr - ybar) ** 2))

    pos_mask = n_arr > 0
    n_pos = int(pos_mask.sum())
    n_zero = n - n_pos
    q = n_pos / n

    mean_pos = float(np.mean(y_arr[pos_mask])) if n_pos else 0.0
    mean_zero = float(np.mean(y_arr[~pos_mask])) if n_zero else 0.0
    var_ez = q * (mean_pos - ybar) ** 2 + (1.0 - q) * (mean_zero - ybar) ** 2

    if n_pos:
        y_pos = y_arr[pos_mask]
        n_pos_arr = n_arr[pos_mask]
        vd_pos = variance_decomposition_by_count(y_pos, n_pos_arr)
        var_between_pos = float(vd_pos["var_between"])
        var_within_pos = float(vd_pos["var_within"])
        var_y_pos = float(vd_pos["var_y"])
    else:
        var_between_pos = 0.0
        var_within_pos = 0.0
        var_y_pos = 0.0
        vd_pos = {"n": 0, "frac_between": None, "reconciles": True}

    comp_b = q * var_between_pos
    comp_c = q * var_within_pos
    recon_err = abs((var_ez + comp_b + comp_c) - var_y)
    recon = recon_err <= 1e-9 * max(1.0, abs(var_y))

    return {
        "n": n,
        "n_positive_payment_customers": n_pos,
        "n_zero_payment_customers": n_zero,
        "q_any_payment": q,
        "mean_y": ybar,
        "mean_y_positive": mean_pos if n_pos else None,
        "mean_y_zero_n": mean_zero if n_zero else None,
        "var_y": var_y,
        "var_y_positive": var_y_pos if n_pos else None,
        "positive_only_between_share": vd_pos.get("frac_between"),
        "positive_only_decomposition": {
            "var_between": var_between_pos if n_pos else None,
            "var_within": var_within_pos if n_pos else None,
            "var_y": var_y_pos if n_pos else None,
            "frac_between": vd_pos.get("frac_between"),
            "reconciles": vd_pos.get("reconciles"),
        },
        "component_A_any_payment": float(var_ez),
        "component_B_between_positive_counts": float(comp_b),
        "component_C_within_positive_counts": float(comp_c),
        "frac_A": (float(var_ez) / var_y) if var_y > 0 else None,
        "frac_B": (float(comp_b) / var_y) if var_y > 0 else None,
        "frac_C": (float(comp_c) / var_y) if var_y > 0 else None,
        "reconciles": bool(recon),
        "absolute_recon_error": float(recon_err),
        "identity": (
            "Var(Y)=Var(E[Y|Z])+q*Var(E[Y|N]|Z=1)+q*E[Var(Y|N)|Z=1]; "
            "population moments"
        ),
    }


def constant_price_errors(
    y: Sequence[float] | np.ndarray,
    n_remaining: Sequence[int] | np.ndarray,
    price: Sequence[float] | np.ndarray,
) -> dict[str, Any]:
    """Retrospective Y_hat = N * p; error = Y_hat - Y for rows with non-null p."""
    y_arr = _as_float_array(y)
    n_arr = np.asarray(n_remaining, dtype=float)
    p_arr = _as_float_array(price)
    if not (y_arr.size == n_arr.size == p_arr.size):
        raise ValueError("length mismatch")
    valid = np.isfinite(p_arr)
    if not valid.any():
        return {
            "n_eligible": 0,
            "mean_y": None,
            "mean_y_constant": None,
            "mean_signed_error": None,
            "mae": None,
            "rmse": None,
            "aggregate_relative_error": None,
            "frac_exact_match": None,
        }
    yv = y_arr[valid]
    nv = n_arr[valid]
    pv = p_arr[valid]
    yhat = nv * pv
    err = yhat - yv
    abs_err = np.abs(err)
    sum_y = float(np.sum(yv))
    return {
        "n_eligible": int(valid.sum()),
        "n_missing_price": int((~valid).sum()),
        "mean_y": float(np.mean(yv)),
        "mean_y_constant": float(np.mean(yhat)),
        "mean_signed_error": float(np.mean(err)),
        "mae": float(np.mean(abs_err)),
        "rmse": float(np.sqrt(np.mean(err**2))),
        "aggregate_relative_error": (
            float(np.sum(err) / sum_y) if sum_y != 0 else None
        ),
        "frac_exact_match": float(np.mean(np.isclose(yhat, yv))),
        "abs_error_percentiles": {
            str(p): float(np.percentile(abs_err, p)) for p in (50, 90, 95, 99)
        },
        "y": yv,
        "yhat": yhat,
        "abs_err": abs_err,
        "n_remaining": nv.astype(int),
        "valid_mask": valid,
    }


@dataclass(frozen=True)
class HorizonSplit:
    y_early: float
    y_tail: float
    remaining: float

    @property
    def reconciles(self) -> bool:
        return self.y_early + self.y_tail == self.remaining


def split_remaining_payments(
    payments: Sequence[tuple[date, int]],
    *,
    acquisition_date: date,
    landmark_date: date,
    survival_horizon_days: int = 150,
    horizon_days: int = 180,
) -> HorizonSplit:
    """Split eligible remaining payments into (T, A+150] and (A+150, A+180].

    Landmark-day payments are excluded from remaining (require txn > T).
    Payments after A+180 are excluded. Payment exactly on A+150 is early.
    Payment exactly on A+180 is tail.
    """
    h150 = acquisition_date + timedelta(days=survival_horizon_days)
    h180 = acquisition_date + timedelta(days=horizon_days)
    early = 0
    tail = 0
    for txn, amount in payments:
        if txn <= landmark_date:
            continue
        if txn > h180:
            continue
        if txn <= h150:
            early += int(amount)
        else:
            # A+150 < txn <= A+180
            tail += int(amount)
    remaining = early + tail
    return HorizonSplit(y_early=early, y_tail=tail, remaining=remaining)


def remaining_payment_events(
    payments: Sequence[tuple[date, int]],
    *,
    acquisition_date: date,
    landmark_date: date,
    horizon_days: int = 180,
) -> list[tuple[date, int]]:
    """Eligible remaining payment events in (T, A+180]."""
    h180 = acquisition_date + timedelta(days=horizon_days)
    return [
        (txn, int(amount))
        for txn, amount in payments
        if landmark_date < txn <= h180
    ]


def hypothetical_renewal_grid(
    *,
    landmark_date: date,
    expire_at_landmark: date,
    acquisition_date: date,
    horizon_days: int = 180,
    plan_days: int = 30,
) -> list[date]:
    """E0, E0+30, ... dates strictly after T and <= A+180.

    E0 == T is retained as a conceptual expire-on-landmark case: the grid
    starts at E0, but only dates with d > T enter the remaining-opportunity set.
    """
    h180 = acquisition_date + timedelta(days=horizon_days)
    if plan_days <= 0:
        raise ValueError("plan_days must be positive")
    out: list[date] = []
    d = expire_at_landmark
    # Safety bound: at most a few years of steps
    for _ in range(40):
        if d > h180:
            break
        if d > landmark_date:
            out.append(d)
        d = d + timedelta(days=plan_days)
    return out


def classify_payment_vs_expire(
    payment_date: date, expire_date: date
) -> str:
    if payment_date < expire_date:
        return "before"
    if payment_date == expire_date:
        return "exact"
    return "after"
