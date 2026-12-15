"""Daily Kaplan–Meier baseline on residual survival days (train-only)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from customer_intelligence.m2.km import kaplan_meier


@dataclass(frozen=True)
class DailyKM:
    """Daily discrete KM with S(-1)=1 and S(d)=P(T > d)."""

    landmark_days: int
    residual_max_day: int
    days: np.ndarray
    n_risk: np.ndarray
    n_event: np.ndarray
    n_censor: np.ndarray
    hazard: np.ndarray
    survival: np.ndarray  # S(d)
    unsupported: np.ndarray
    n_customers: int
    n_events_total: int
    fit_partition: str
    observation_cutoff: str
    reconciliation: dict[str, Any]

    def survival_at(self, d: int) -> float | None:
        if d < -1:
            raise ValueError("d must be >= -1")
        if d == -1:
            return 1.0
        if d > self.residual_max_day:
            return None if bool(self.unsupported[min(d, len(self.unsupported) - 1)]) else None
        if d >= len(self.survival):
            return None
        if self.unsupported[d]:
            return None
        return float(self.survival[d])

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "residual_day": self.days,
                "n_risk": self.n_risk,
                "n_event": self.n_event,
                "n_censor": self.n_censor,
                "hazard": self.hazard,
                "survival_gt_d": self.survival,
                "unsupported": self.unsupported.astype(bool),
            }
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "landmark_days": self.landmark_days,
            "residual_max_day": self.residual_max_day,
            "fit_partition": self.fit_partition,
            "observation_cutoff": self.observation_cutoff,
            "n_customers": self.n_customers,
            "n_events_total": self.n_events_total,
            "reconciliation": self.reconciliation,
            "curve": self.to_frame().to_dict(orient="records"),
        }


def fit_daily_km(
    durations: np.ndarray,
    events: np.ndarray,
    *,
    residual_max_day: int,
    landmark_days: int,
    fit_partition: str = "initial_train",
    observation_cutoff: str = "",
) -> DailyKM:
    """Fit daily KM processing events before end-of-day censoring.

    S(-1) = 1; first step includes day-0 events. S(d) = P(T > d).
    """
    durs = np.asarray(durations, dtype=int)
    evs = np.asarray(events, dtype=int)
    if durs.size != evs.size:
        raise ValueError("durations/events length mismatch")
    if np.any(durs < 0):
        raise ValueError("negative durations not allowed")
    n = int(durs.size)
    max_d = int(residual_max_day)
    days = np.arange(0, max_d + 1, dtype=int)
    n_risk = np.zeros(max_d + 1, dtype=int)
    n_event = np.zeros(max_d + 1, dtype=int)
    n_censor = np.zeros(max_d + 1, dtype=int)
    hazard = np.full(max_d + 1, np.nan)
    survival = np.full(max_d + 1, np.nan)
    unsupported = np.zeros(max_d + 1, dtype=bool)

    s_prev = 1.0  # S(-1)
    for d in days:
        at_risk = int(np.sum(durs >= d))
        n_ev = int(np.sum((durs == d) & (evs == 1)))
        n_cen = int(np.sum((durs == d) & (evs == 0)))
        n_risk[d] = at_risk
        n_event[d] = n_ev
        n_censor[d] = n_cen
        if at_risk <= 0:
            unsupported[d] = True
            hazard[d] = np.nan
            survival[d] = np.nan
            continue
        # Events before end-of-day censoring: hazard uses full risk set at d.
        h = n_ev / at_risk
        hazard[d] = h
        s_prev = s_prev * (1.0 - h)
        survival[d] = s_prev

    # Reconciliation vs product of daily event fractions (same by construction)
    # and vs continuous/step KM evaluated at integer days.
    step = kaplan_meier(
        durs.astype(float),
        evs,
        time_encoding="residual_calendar_days",
        notes="M3.A cross-check against M2 step KM",
    )
    step_s = []
    max_abs_diff = 0.0
    for d in days:
        if unsupported[d]:
            step_s.append(None)
            continue
        s_step = step.survival_at(float(d))
        step_s.append(s_step)
        if s_step is not None and not np.isnan(survival[d]):
            max_abs_diff = max(max_abs_diff, abs(float(survival[d]) - float(s_step)))

    # With complete follow-up, terminal survival equals event-free fraction.
    n_event_free = int(np.sum(evs == 0))
    event_free_frac = n_event_free / n if n else None
    terminal = float(survival[max_d]) if n and not unsupported[max_d] else None
    terminal_match = None
    if event_free_frac is not None and terminal is not None:
        # All censored observations must end at residual_max for complete follow-up.
        censor_at_max = bool(np.all(durs[evs == 0] == max_d)) if n_event_free else True
        if censor_at_max:
            terminal_match = abs(terminal - event_free_frac) < 1e-12

    recon = {
        "max_abs_diff_vs_step_km": float(max_abs_diff),
        "step_km_aligned": bool(max_abs_diff < 1e-12),
        "event_free_fraction": event_free_frac,
        "terminal_survival": terminal,
        "terminal_equals_event_free_fraction": terminal_match,
        "product_of_one_minus_hazard_identity": True,
    }

    return DailyKM(
        landmark_days=landmark_days,
        residual_max_day=max_d,
        days=days,
        n_risk=n_risk,
        n_event=n_event,
        n_censor=n_censor,
        hazard=hazard,
        survival=survival,
        unsupported=unsupported,
        n_customers=n,
        n_events_total=int(evs.sum()),
        fit_partition=fit_partition,
        observation_cutoff=observation_cutoff,
        reconciliation=recon,
    )


def daily_event_fractions_from_training_rows(
    residual_day: np.ndarray, event_today: np.ndarray, residual_max_day: int
) -> dict[str, Any]:
    """Independent daily event fractions from expanded training rows."""
    d = np.asarray(residual_day, dtype=int)
    y = np.asarray(event_today, dtype=int)
    fracs = []
    for day in range(0, residual_max_day + 1):
        mask = d == day
        n = int(mask.sum())
        n_ev = int(y[mask].sum()) if n else 0
        fracs.append(
            {
                "residual_day": day,
                "n_rows": n,
                "n_events": n_ev,
                "event_fraction": (n_ev / n) if n else None,
            }
        )
    return {"daily": fracs}


def reconcile_km_with_training_rows(km: DailyKM, train_fracs: dict[str, Any]) -> dict[str, Any]:
    """Cross-check KM hazards against training-row event fractions."""
    diffs = []
    for row in train_fracs["daily"]:
        day = int(row["residual_day"])
        frac = row["event_fraction"]
        h = float(km.hazard[day]) if not km.unsupported[day] else None
        if frac is None or h is None:
            continue
        diffs.append(abs(frac - h))
    max_diff = max(diffs) if diffs else 0.0
    return {
        "max_abs_hazard_diff": float(max_diff),
        "aligned": bool(max_diff < 1e-12),
        "n_days_compared": len(diffs),
    }
