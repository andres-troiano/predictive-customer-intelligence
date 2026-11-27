"""Kaplan–Meier estimator supporting zero calendar-duration events."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from scipy import stats


@dataclass(frozen=True)
class KMCurve:
    """Right-continuous KM survival with Greenwood pointwise intervals."""

    times: np.ndarray
    survival: np.ndarray
    survival_ci_low: np.ndarray
    survival_ci_high: np.ndarray
    n_risk: np.ndarray
    n_event: np.ndarray
    n_censor: np.ndarray
    n_total: int
    n_events_total: int
    confidence_level: float
    time_encoding: str
    notes: str

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        for key in (
            "times",
            "survival",
            "survival_ci_low",
            "survival_ci_high",
            "n_risk",
            "n_event",
            "n_censor",
        ):
            payload[key] = [None if (isinstance(x, float) and np.isnan(x)) else _json_num(x)
                            for x in payload[key]]
        return payload

    def survival_at(self, t: float) -> float | None:
        if self.times.size == 0:
            return 1.0 if self.n_total > 0 else None
        if t < self.times[0] and self.times[0] > 0:
            return 1.0
        idx = int(np.searchsorted(self.times, t, side="right") - 1)
        if idx < 0:
            return 1.0
        return float(self.survival[idx])


def _json_num(x: Any) -> Any:
    if isinstance(x, (np.floating, float)):
        return float(x)
    if isinstance(x, (np.integer, int)):
        return int(x)
    return x


def kaplan_meier(
    durations: np.ndarray,
    events: np.ndarray,
    *,
    confidence_level: float = 0.95,
    time_encoding: str = "calendar_days",
    notes: str = "",
) -> KMCurve:
    """Estimate KM allowing event times of exactly zero.

    At each distinct event time t (including 0), the risk set is the number of
    subjects with duration >= t. Zero-duration events are retained and produce
    a survival step at calendar age / residual duration 0.
    """
    d = np.asarray(durations, dtype=float)
    e = np.asarray(events, dtype=int)
    if d.size != e.size:
        raise ValueError("durations and events must have equal length")
    if d.size == 0:
        return KMCurve(
            times=np.array([]),
            survival=np.array([]),
            survival_ci_low=np.array([]),
            survival_ci_high=np.array([]),
            n_risk=np.array([]),
            n_event=np.array([]),
            n_censor=np.array([]),
            n_total=0,
            n_events_total=0,
            confidence_level=confidence_level,
            time_encoding=time_encoding,
            notes=notes,
        )
    if np.any(d < 0):
        raise ValueError("negative durations are not allowed")
    if not np.all((e == 0) | (e == 1)):
        raise ValueError("events must be 0/1")

    order = np.argsort(d, kind="mergesort")
    d = d[order]
    e = e[order]
    n = d.size
    uniq = np.unique(d)

    times: list[float] = []
    surv: list[float] = []
    lo: list[float] = []
    hi: list[float] = []
    nr: list[int] = []
    ne: list[int] = []
    nc: list[int] = []

    s = 1.0
    var_sum = 0.0
    z = float(stats.norm.ppf(0.5 + confidence_level / 2.0))
    at = 0
    for t in uniq:
        # advance through observations strictly before t (already processed)
        while at < n and d[at] < t:
            at += 1
        # risk set: remaining subjects with duration >= t
        risk = n - at
        # count events and censorings exactly at t
        j = at
        n_ev = 0
        n_cen = 0
        while j < n and d[j] == t:
            if e[j] == 1:
                n_ev += 1
            else:
                n_cen += 1
            j += 1
        if n_ev > 0 and risk > 0:
            s *= 1.0 - (n_ev / risk)
            if risk > n_ev:
                var_sum += n_ev / (risk * (risk - n_ev))
            se = s * np.sqrt(var_sum) if s > 0 else 0.0
            # log-log / plain Greenwood clamp
            low = max(0.0, s - z * se)
            high = min(1.0, s + z * se)
            times.append(float(t))
            surv.append(float(s))
            lo.append(float(low))
            hi.append(float(high))
            nr.append(int(risk))
            ne.append(int(n_ev))
            nc.append(int(n_cen))
        at = j

    return KMCurve(
        times=np.asarray(times, dtype=float),
        survival=np.asarray(surv, dtype=float),
        survival_ci_low=np.asarray(lo, dtype=float),
        survival_ci_high=np.asarray(hi, dtype=float),
        n_risk=np.asarray(nr, dtype=int),
        n_event=np.asarray(ne, dtype=int),
        n_censor=np.asarray(nc, dtype=int),
        n_total=int(n),
        n_events_total=int(e.sum()),
        confidence_level=confidence_level,
        time_encoding=time_encoding,
        notes=notes,
    )


def empirical_hazard_table(
    durations: np.ndarray,
    events: np.ndarray,
    *,
    bin_edges: np.ndarray,
) -> list[dict[str, Any]]:
    """Compact event-time / discrete hazard diagnostic on fixed bins."""
    d = np.asarray(durations, dtype=float)
    e = np.asarray(events, dtype=int)
    rows: list[dict[str, Any]] = []
    for i in range(len(bin_edges) - 1):
        left = float(bin_edges[i])
        right = float(bin_edges[i + 1])
        # at risk entering the interval: duration >= left
        at_risk = int(np.sum(d >= left))
        in_bin = (d >= left) & (d < right)
        n_ev = int(np.sum(e[in_bin] == 1))
        n_cen = int(np.sum(e[in_bin] == 0))
        hazard = (n_ev / at_risk) if at_risk else None
        rows.append(
            {
                "interval_left": left,
                "interval_right": right,
                "n_risk_enter": at_risk,
                "n_events": n_ev,
                "n_censored": n_cen,
                "empirical_hazard": hazard,
            }
        )
    return rows
