"""Hazard-to-survival reconstruction utilities."""

from __future__ import annotations

import numpy as np


def hazards_to_survival(hazards: np.ndarray) -> np.ndarray:
    """Convert daily hazards h(0..D) to S(0..D) with S(-1)=1 implied.

    S(d) = prod_{j=0..d} (1 - h(j)) using cumsum(log1p(-h)).
    """
    h = np.asarray(hazards, dtype=float)
    if h.ndim == 1:
        h = h.reshape(1, -1)
    if np.any(~np.isfinite(h)):
        raise ValueError("non-finite hazards")
    if np.any(h < -1e-12) or np.any(h > 1 + 1e-12):
        raise ValueError("hazards outside [0, 1]")
    h = np.clip(h, 0.0, 1.0)
    # log(1-h); exact 1 -> -inf handled by clip of survival later
    log_surv = np.cumsum(np.log1p(-h), axis=1)
    s = np.exp(log_surv)
    return np.clip(s, 0.0, 1.0)


def event_probabilities(hazards: np.ndarray, survival: np.ndarray) -> np.ndarray:
    """P(T=d) = S(d-1) * h(d) with S(-1)=1."""
    h = np.asarray(hazards, dtype=float)
    s = np.asarray(survival, dtype=float)
    if h.ndim == 1:
        h = h.reshape(1, -1)
        s = s.reshape(1, -1)
    s_prev = np.concatenate([np.ones((h.shape[0], 1)), s[:, :-1]], axis=1)
    return s_prev * h


def validate_survival_properties(
    hazards: np.ndarray, survival: np.ndarray, *, atol: float = 1e-6
) -> dict[str, bool]:
    h = np.asarray(hazards, dtype=float)
    s = np.asarray(survival, dtype=float)
    if h.ndim == 1:
        h = h.reshape(1, -1)
        s = s.reshape(1, -1)
    ev = event_probabilities(h, s)
    mass = ev.sum(axis=1) + s[:, -1]
    return {
        "hazards_in_unit_interval": bool(np.all((h >= -atol) & (h <= 1 + atol))),
        "survival_in_unit_interval": bool(np.all((s >= -atol) & (s <= 1 + atol))),
        "survival_nonincreasing": bool(np.all(np.diff(s, axis=1) <= atol)),
        "day0_matches_one_minus_h0": bool(np.all(np.abs(s[:, 0] - (1.0 - h[:, 0])) <= atol)),
        "event_probs_nonnegative": bool(np.all(ev >= -atol)),
        "mass_plus_terminal_near_one": bool(np.all(np.abs(mass - 1.0) <= 1e-5)),
    }
