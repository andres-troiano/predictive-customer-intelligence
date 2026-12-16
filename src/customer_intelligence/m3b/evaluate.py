"""Validation metrics for nested survival models vs KM baseline."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from customer_intelligence.m3a.km_daily import DailyKM, fit_daily_km


def survived_beyond(duration: int, event: int, d: int) -> int:
    """Y(d)=1 if T > d under complete follow-up conventions."""
    if event == 1:
        return int(duration > d)
    # Censored/event-free through duration inclusive
    return int(duration >= d)


def daily_brier_scores(
    survival: np.ndarray, y_matrix: np.ndarray
) -> np.ndarray:
    """BS(d) for d=0..D; survival and y are (n, D+1)."""
    return np.mean((survival - y_matrix) ** 2, axis=0)


def mean_daily_brier(survival: np.ndarray, y_matrix: np.ndarray) -> float:
    return float(np.mean(daily_brier_scores(survival, y_matrix)))


def outcome_matrix(customers: pd.DataFrame, residual_max_day: int) -> np.ndarray:
    """Build Y_i(d) for usable customers; shape (n, D+1)."""
    usable = customers.loc[customers["outcome_usable"]]
    durs = usable["residual_duration_days"].to_numpy(dtype=int)
    evs = usable["event_indicator"].to_numpy(dtype=int)
    D = residual_max_day
    days = np.arange(0, D + 1, dtype=int)[None, :]
    durs2 = durs[:, None]
    # Event: Y=1 iff duration > d; censor/event-free: Y=1 iff duration >= d
    event_mask = evs[:, None] == 1
    Y = np.where(event_mask, durs2 > days, durs2 >= days).astype(float)
    return Y


def observed_survival_curve(customers: pd.DataFrame, residual_max_day: int) -> np.ndarray:
    usable = customers.loc[customers["outcome_usable"]]
    km = fit_daily_km(
        usable["residual_duration_days"].to_numpy(dtype=int),
        usable["event_indicator"].to_numpy(dtype=int),
        residual_max_day=residual_max_day,
        landmark_days=int(usable["landmark_days"].iloc[0]),
        fit_partition="validation_reference",
    )
    return km.survival.copy()


def load_m3a_km(path: Path) -> tuple[np.ndarray, dict[str, Any]]:
    """Load frozen M3.A daily KM survival curve S(d)."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    curve = payload["curve"]
    days = np.asarray([row["residual_day"] for row in curve], dtype=int)
    surv = np.asarray([row["survival_gt_d"] for row in curve], dtype=float)
    # Ensure contiguous 0..max
    max_d = int(days.max())
    out = np.full(max_d + 1, np.nan)
    out[days] = surv
    return out, payload


def km_constant_survival_matrix(km_s: np.ndarray, n: int) -> np.ndarray:
    return np.tile(km_s.reshape(1, -1), (n, 1))


def horizon_metrics(
    survival: np.ndarray,
    y_matrix: np.ndarray,
    *,
    residual_day: int,
    landmark_days: int,
    model_name: str,
) -> dict[str, Any]:
    d = int(residual_day)
    s = survival[:, d]
    y = y_matrix[:, d]
    brier = float(np.mean((s - y) ** 2))
    pred_risk = 1.0 - s
    obs_churn = 1.0 - y
    if len(np.unique(obs_churn)) < 2:
        auc: float | None = None
        auc_note = "single_class"
    else:
        # KM-like constant predictions => AUC 0.5
        if np.allclose(pred_risk, pred_risk[0]):
            auc = 0.5
            auc_note = "noninformative_ties"
        else:
            auc = float(roc_auc_score(obs_churn, pred_risk))
            auc_note = None
    return {
        "model": model_name,
        "residual_day": d,
        "acquisition_age": int(landmark_days + d),
        "n": int(len(y)),
        "mean_predicted_survival": float(np.mean(s)),
        "observed_survival": float(np.mean(y)),
        "signed_gap_pp": float((np.mean(s) - np.mean(y)) * 100.0),
        "brier": brier,
        "roc_auc_cum_churn": auc,
        "roc_auc_note": auc_note,
    }


def summarize_predictions(survival: np.ndarray) -> dict[str, Any]:
    terminal = survival[:, -1]
    # effective distinct via rounding
    rounded = np.round(terminal, 6)
    return {
        "n": int(len(terminal)),
        "mean": float(np.mean(terminal)),
        "std": float(np.std(terminal)),
        "min": float(np.min(terminal)),
        "p10": float(np.quantile(terminal, 0.10)),
        "p25": float(np.quantile(terminal, 0.25)),
        "p50": float(np.quantile(terminal, 0.50)),
        "p75": float(np.quantile(terminal, 0.75)),
        "p90": float(np.quantile(terminal, 0.90)),
        "max": float(np.max(terminal)),
        "n_distinct_rounded_6dp": int(len(np.unique(rounded))),
    }


def top_coefficients(
    feature_names: list[str],
    coef: np.ndarray,
    *,
    exclude_prefixes: tuple[str, ...] = ("residual_day__",),
    k: int = 10,
) -> dict[str, Any]:
    coef = np.asarray(coef, dtype=float).ravel()
    items = []
    for name, c in zip(feature_names, coef):
        if any(name.startswith(p) for p in exclude_prefixes):
            continue
        items.append((name, float(c)))
    items_sorted = sorted(items, key=lambda x: x[1])
    return {
        "most_negative": items_sorted[:k],
        "most_positive": list(reversed(items_sorted[-k:])),
    }


def reconcile_km_with_m3a(
    km_s: np.ndarray, m3a_eval: dict[str, Any], *, atol: float
) -> dict[str, Any]:
    """Check loaded KM matches M3.A reported validation predicted survival."""
    diffs = []
    for m in m3a_eval["metrics"]:
        d = int(m["residual_day"])
        pred = float(m["predicted_survival"])
        diffs.append(abs(float(km_s[d]) - pred))
    max_diff = max(diffs) if diffs else 0.0
    return {
        "max_abs_diff_vs_m3a_validation_eval": float(max_diff),
        "within_tolerance": bool(max_diff <= atol),
        "atol": atol,
    }
