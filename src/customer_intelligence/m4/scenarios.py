"""Observed H150 survival scenario labels and inference probability weights."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from customer_intelligence.m4.renewal import residual_max_day


def assign_binary_Z(event_indicator: int, residual_duration_days: float, D: int) -> int:
    """Z = 1[U > D]. Censored/event-free through H150 => Z=1. Event at U => 1[U>D]."""
    if int(event_indicator) == 0:
        # Usable event-free / censored through residual max: survived beyond D
        return 1
    u = float(residual_duration_days)
    if not np.isfinite(u):
        raise RuntimeError("Event row missing residual_duration_days")
    # Event exactly on day D => U=D => U>D is False => Z=0
    return int(u > D)


def assign_interval_k(event_indicator: int, residual_duration_days: float, landmark: int) -> int:
    """Assign S2b interval index k (1-based) from observed U."""
    D = residual_max_day(landmark)
    if int(event_indicator) == 0:
        # Survived beyond D
        return 5 if landmark == 30 else 4
    u = float(residual_duration_days)
    if not np.isfinite(u):
        raise RuntimeError("Event row missing residual_duration_days")
    if landmark == 30:
        if 0 <= u <= 30:
            return 1
        if 31 <= u <= 60:
            return 2
        if 61 <= u <= 90:
            return 3
        if 91 <= u <= 120:
            return 4
        if u > 120:
            return 5
        raise RuntimeError(f"Unexpected U={u} for L30")
    if landmark == 60:
        if 0 <= u <= 30:
            return 1
        if 31 <= u <= 60:
            return 2
        if 61 <= u <= 90:
            return 3
        if u > 90:
            return 4
        raise RuntimeError(f"Unexpected U={u} for L60")
    raise ValueError(f"Unsupported landmark {landmark}")


def attach_observed_scenarios(df: pd.DataFrame) -> pd.DataFrame:
    """Require outcome columns; assign scenario_Z and scenario_k for every row."""
    required = [
        "outcome_usable",
        "event_indicator",
        "residual_duration_days",
        "followup_complete_h150",
        "landmark_days",
    ]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise RuntimeError(f"Missing survival columns for scenarios: {missing}")
    if df["outcome_usable"].isna().any() or not bool(df["outcome_usable"].astype(bool).all()):
        n_bad = int((~df["outcome_usable"].fillna(False).astype(bool)).sum())
        raise RuntimeError(f"Incomplete/unusable survival scenarios: {n_bad}")
    if not bool(df["followup_complete_h150"].astype(bool).all()):
        n_bad = int((~df["followup_complete_h150"].astype(bool)).sum())
        raise RuntimeError(f"Incomplete H150 follow-up for scenario labels: {n_bad}")

    out = df.copy()
    z_list = []
    k_list = []
    for _, row in out.iterrows():
        L = int(row["landmark_days"])
        D = residual_max_day(L)
        z_list.append(
            assign_binary_Z(int(row["event_indicator"]), float(row["residual_duration_days"]), D)
        )
        k_list.append(
            assign_interval_k(int(row["event_indicator"]), float(row["residual_duration_days"]), L)
        )
    out["scenario_Z"] = np.asarray(z_list, dtype=int)
    out["scenario_k"] = np.asarray(k_list, dtype=int)
    # Exactly one scenario each
    if out["scenario_Z"].isna().any() or out["scenario_k"].isna().any():
        raise RuntimeError("Null scenario labels after assignment")
    return out


def s2a_weights_from_S(S_row: np.ndarray, D: int) -> tuple[float, float]:
    """Return (p_Z0, p_Z1) = (1-S(D), S(D))."""
    sD = float(S_row[D])
    return 1.0 - sD, sD


def s2b_weights_from_S(S_row: np.ndarray, landmark: int) -> np.ndarray:
    """Return pi_k for k=1..K from survival curve (length D+1)."""
    if landmark == 30:
        s30, s60, s90, s120 = float(S_row[30]), float(S_row[60]), float(S_row[90]), float(S_row[120])
        pi = np.array(
            [1.0 - s30, s30 - s60, s60 - s90, s90 - s120, s120],
            dtype=float,
        )
    elif landmark == 60:
        s30, s60, s90 = float(S_row[30]), float(S_row[60]), float(S_row[90])
        pi = np.array([1.0 - s30, s30 - s60, s60 - s90, s90], dtype=float)
    else:
        raise ValueError(landmark)
    return pi


def verify_s2b_weights(pi: np.ndarray, S_row: np.ndarray, landmark: int, *, tol: float = 1e-8) -> dict[str, Any]:
    D = residual_max_day(landmark)
    sD = float(S_row[D])
    checks = {
        "finite": bool(np.isfinite(pi).all()),
        "nonnegative": bool((pi >= -tol).all()),
        "sum_near_one": bool(abs(float(pi.sum()) - 1.0) <= tol),
        "churn_mass_eq_one_minus_SD": bool(abs(float(pi[:-1].sum()) - (1.0 - sD)) <= tol),
        "terminal_eq_SD": bool(abs(float(pi[-1]) - sD) <= tol),
        "at_most_one": bool((pi <= 1.0 + tol).all()),
    }
    checks["ok"] = all(checks.values())
    return checks


def km_survival_row(km_curve: np.ndarray) -> np.ndarray:
    return np.asarray(km_curve, dtype=float)
