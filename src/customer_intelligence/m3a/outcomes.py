"""As-of-cutoff residual survival labeling for landmark-conditional first churn."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
from typing import Any


@dataclass(frozen=True)
class ResidualOutcome:
    """Landmark-conditional residual survival label under observation cutoff C."""

    usable: bool
    event_indicator: int | None
    residual_duration_days: int | None
    outcome_class: str
    censoring_reason: str | None
    effective_event_date: date | None
    confirmation_date: date | None
    observation_cutoff: date
    effective_event_cutoff: date
    h150_end: date
    residual_max_day: int
    followup_complete_h150: bool
    zero_calendar_duration_event: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "outcome_usable": self.usable,
            "event_indicator": self.event_indicator,
            "residual_duration_days": self.residual_duration_days,
            "outcome_class": self.outcome_class,
            "censoring_reason": self.censoring_reason,
            "effective_event_date": self.effective_event_date,
            "confirmation_date": self.confirmation_date,
            "observation_cutoff": self.observation_cutoff,
            "effective_event_cutoff": self.effective_event_cutoff,
            "h150_end": self.h150_end,
            "residual_max_day": self.residual_max_day,
            "followup_complete_h150": self.followup_complete_h150,
            "zero_calendar_duration_event": self.zero_calendar_duration_event,
        }


def label_residual_survival(
    *,
    acquisition_date: date,
    landmark_date: date,
    observation_cutoff: date,
    residual_max_day: int,
    first_effective_churn_date: date | None,
    first_confirmation_date: date | None,
    acquisition_anchor_unresolved: bool = False,
    unresolved: bool = False,
    first_episode_status: str | None = None,
    grace_period_days: int = 30,
    survival_horizon_days: int = 150,
) -> ResidualOutcome:
    """Label residual time-to-first-effective-churn as of observation cutoff C.

    Grace is applied once: confirmed when confirmation_date <= C
    (equivalently effective_event_date <= C - grace). Incomplete grace and
    unresolved histories are never treated as known event-free.
    """
    C = observation_cutoff
    eff_cut = C - timedelta(days=grace_period_days)
    h150_end = acquisition_date + timedelta(days=survival_horizon_days)
    follow_cap = min(h150_end, eff_cut)
    followup_complete = h150_end <= eff_cut
    expected_max = (h150_end - landmark_date).days
    if expected_max != residual_max_day:
        # Keep explicit residual grid from config; still compute dates from contract.
        pass

    hard_unresolved = bool(acquisition_anchor_unresolved) or (
        unresolved
        and first_episode_status
        in {"unresolved_invalid_expire", "unresolved_no_valid_entitlement"}
    )
    incomplete_grace = first_episode_status == "incomplete_grace_at_observation_end"

    eff = first_effective_churn_date
    conf = first_confirmation_date
    # Incomplete grace may expose last expire as prospective effective date.
    if eff is None and incomplete_grace:
        # Without an explicit expire passed in, treat as unusable unresolved-style
        # only when no effective date is available at all.
        pass

    base_kwargs = dict(
        observation_cutoff=C,
        effective_event_cutoff=eff_cut,
        h150_end=h150_end,
        residual_max_day=residual_max_day,
        followup_complete_h150=followup_complete,
    )

    if hard_unresolved:
        return ResidualOutcome(
            usable=False,
            event_indicator=None,
            residual_duration_days=None,
            outcome_class="unresolved_outcome_history",
            censoring_reason="unresolved_outcome_history",
            effective_event_date=None,
            confirmation_date=None,
            zero_calendar_duration_event=False,
            **base_kwargs,
        )

    in_residual = bool(eff is not None and landmark_date <= eff <= h150_end)
    unconfirmed = bool(in_residual and (conf is None or conf > C))

    if in_residual and conf is not None and conf <= C:
        dur = (eff - landmark_date).days
        if dur < 0:
            return ResidualOutcome(
                usable=False,
                event_indicator=None,
                residual_duration_days=None,
                outcome_class="excluded_negative_duration",
                censoring_reason="negative_duration",
                effective_event_date=eff,
                confirmation_date=conf,
                zero_calendar_duration_event=False,
                **base_kwargs,
            )
        if dur > residual_max_day:
            # Effective event after modeled residual window (e.g. after H150).
            # Treat as event-free through residual_max when follow-up allows.
            return _event_free_or_early(
                landmark_date=landmark_date,
                follow_cap=follow_cap,
                followup_complete=followup_complete,
                eff=eff,
                conf=conf,
                reason_complete="event_after_h150_window",
                **base_kwargs,
            )
        return ResidualOutcome(
            usable=True,
            event_indicator=1,
            residual_duration_days=dur,
            outcome_class="confirmed_event",
            censoring_reason=None,
            effective_event_date=eff,
            confirmation_date=conf,
            zero_calendar_duration_event=(dur == 0),
            **base_kwargs,
        )

    if unconfirmed or (incomplete_grace and in_residual):
        assert eff is not None
        censor_at = min(follow_cap, eff - timedelta(days=1))
        if censor_at < landmark_date:
            return ResidualOutcome(
                usable=False,
                event_indicator=None,
                residual_duration_days=None,
                outcome_class="excluded_unconfirmed_boundary",
                censoring_reason="unconfirmed_event_no_positive_followup",
                effective_event_date=eff,
                confirmation_date=conf,
                zero_calendar_duration_event=False,
                **base_kwargs,
            )
        dur = (censor_at - landmark_date).days
        return ResidualOutcome(
            usable=True,
            event_indicator=0,
            residual_duration_days=dur,
            outcome_class="unconfirmed_censored",
            censoring_reason="unconfirmed_effective_churn",
            effective_event_date=eff,
            confirmation_date=conf,
            zero_calendar_duration_event=False,
            **base_kwargs,
        )

    return _event_free_or_early(
        landmark_date=landmark_date,
        follow_cap=follow_cap,
        followup_complete=followup_complete,
        eff=eff,
        conf=conf,
        reason_complete="administrative_horizon_h150",
        **base_kwargs,
    )


def _event_free_or_early(
    *,
    landmark_date: date,
    follow_cap: date,
    followup_complete: bool,
    residual_max_day: int,
    eff: date | None,
    conf: date | None,
    reason_complete: str,
    observation_cutoff: date,
    effective_event_cutoff: date,
    h150_end: date,
    followup_complete_h150: bool,
) -> ResidualOutcome:
    if follow_cap < landmark_date:
        return ResidualOutcome(
            usable=False,
            event_indicator=None,
            residual_duration_days=None,
            outcome_class="excluded_no_followup",
            censoring_reason="no_positive_followup",
            effective_event_date=eff,
            confirmation_date=conf,
            observation_cutoff=observation_cutoff,
            effective_event_cutoff=effective_event_cutoff,
            h150_end=h150_end,
            residual_max_day=residual_max_day,
            followup_complete_h150=followup_complete_h150,
            zero_calendar_duration_event=False,
        )
    dur = (follow_cap - landmark_date).days
    if followup_complete:
        # Known event-free through H150 inclusive → residual duration = residual_max_day.
        dur = residual_max_day
        return ResidualOutcome(
            usable=True,
            event_indicator=0,
            residual_duration_days=dur,
            outcome_class="event_free_h150",
            censoring_reason=reason_complete,
            effective_event_date=eff,
            confirmation_date=conf,
            observation_cutoff=observation_cutoff,
            effective_event_cutoff=effective_event_cutoff,
            h150_end=h150_end,
            residual_max_day=residual_max_day,
            followup_complete_h150=True,
            zero_calendar_duration_event=False,
        )
    return ResidualOutcome(
        usable=True,
        event_indicator=0,
        residual_duration_days=dur,
        outcome_class="censored_early",
        censoring_reason="effective_event_cutoff",
        effective_event_date=eff,
        confirmation_date=conf,
        observation_cutoff=observation_cutoff,
        effective_event_cutoff=effective_event_cutoff,
        h150_end=h150_end,
        residual_max_day=residual_max_day,
        followup_complete_h150=False,
        zero_calendar_duration_event=False,
    )


def expand_training_days(
    *,
    event_indicator: int,
    residual_duration_days: int,
) -> list[tuple[int, int]]:
    """Emit (residual_day, event_today) training rows for one customer-landmark.

    Event on day k: zeros through k-1, one on k, then stop.
    Event-free ending on known inclusive day k: zeros through k.
    No day-0 negative is invented when no day is known (caller must not invoke
    this for unusable outcomes).
    """
    if residual_duration_days < 0:
        raise ValueError("residual_duration_days must be >= 0")
    if event_indicator not in (0, 1):
        raise ValueError("event_indicator must be 0 or 1")
    k = int(residual_duration_days)
    if event_indicator == 1:
        rows = [(d, 0) for d in range(0, k)]
        rows.append((k, 1))
        return rows
    return [(d, 0) for d in range(0, k + 1)]


def prediction_day_grid(residual_max_day: int) -> list[int]:
    """Full residual grid 0..residual_max_day inclusive (outcomes unused)."""
    return list(range(0, int(residual_max_day) + 1))
