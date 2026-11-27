"""Frozen chronological evaluation protocol for M1.C."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import date, timedelta
from enum import Enum
from typing import Any


class TemporalPartition(str, Enum):
    INITIAL_TRAIN = "initial_train"
    VALIDATION = "validation"
    HELD_OUT = "held_out"
    OUTSIDE_PRIMARY = "outside_primary"


@dataclass(frozen=True)
class FrozenProtocol:
    name: str
    observation_end: date
    grace_days: int
    horizon_days: int
    survival_horizon_days: int
    landmarks: tuple[int, ...]
    initial_train_acq_start: date
    initial_train_acq_end: date
    initial_fitting_date: date
    validation_acq_start: date
    validation_acq_end: date
    selection_and_final_refit_date: date
    held_out_acq_start: date
    held_out_acq_end: date
    march_coverage_sensitivity_heldout_acq_end: date

    @property
    def final_refit_partitions(self) -> frozenset[TemporalPartition]:
        return frozenset(
            {TemporalPartition.INITIAL_TRAIN, TemporalPartition.VALIDATION}
        )

    def h180_end(self, acquisition_date: date) -> date:
        return acquisition_date + timedelta(days=self.horizon_days)

    def h150_end(self, acquisition_date: date) -> date:
        return acquisition_date + timedelta(days=self.survival_horizon_days)

    def monetary_mature(self, acquisition_date: date) -> bool:
        return self.h180_end(acquisition_date) <= self.observation_end

    def observation_cutoff(self, as_of: date | None = None) -> date:
        """Latest date through which outcomes may be observed (C)."""
        return as_of if as_of is not None else self.observation_end

    def effective_event_cutoff(self, observation_cutoff: date | None = None) -> date:
        """Latest effective-event date ascertainable by observation_cutoff.

        Under the 30-day confirmation contract, an effective event E is
        ascertainable iff confirmation E+30 <= C, equivalently E <= C-30.
        Do not require confirmation before C-30 (that would apply grace twice).
        """
        c = self.observation_cutoff(observation_cutoff)
        return c - timedelta(days=self.grace_days)

    def admin_ascertainment_cutoff(self) -> date:
        """Deprecated alias for effective_event_cutoff(observation_end).

        Prefer observation_cutoff / effective_event_cutoff. Kept for callers that
        previously used this name for the effective-event bound.
        """
        return self.effective_event_cutoff(self.observation_end)

    def monetary_label_available_at(self, acquisition_date: date, cutoff: date) -> bool:
        return self.h180_end(acquisition_date) <= cutoff

    def confirmation_ascertainable(
        self,
        confirmation_date: date | None,
        *,
        observation_cutoff: date | None = None,
    ) -> bool:
        """True when confirmation is observed by C (not by C-30)."""
        if confirmation_date is None:
            return False
        return confirmation_date <= self.observation_cutoff(observation_cutoff)

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["observation_cutoff"] = self.observation_cutoff().isoformat()
        payload["effective_event_cutoff"] = self.effective_event_cutoff().isoformat()
        payload["ascertainment_note"] = (
            "Confirmed event ascertainable iff confirmation_date <= observation_cutoff C; "
            "equivalently effective_event_date <= C - grace_days. "
            "Do not require confirmation_date <= C - grace_days."
        )
        return payload


def frozen_protocol(
    *,
    observation_end: date = date(2017, 3, 31),
    grace_days: int = 30,
    horizon_days: int = 180,
    survival_horizon_days: int = 150,
    landmarks: tuple[int, ...] = (30, 60),
    name: str = "h180_acquisition_cohort_calendar_v1",
) -> FrozenProtocol:
    return FrozenProtocol(
        name=name,
        observation_end=observation_end,
        grace_days=grace_days,
        horizon_days=horizon_days,
        survival_horizon_days=survival_horizon_days,
        landmarks=landmarks,
        initial_train_acq_start=date(2015, 1, 1),
        initial_train_acq_end=date(2015, 4, 30),
        initial_fitting_date=date(2015, 11, 1),
        validation_acq_start=date(2015, 11, 1),
        validation_acq_end=date(2015, 12, 31),
        selection_and_final_refit_date=date(2016, 7, 1),
        held_out_acq_start=date(2016, 7, 1),
        held_out_acq_end=date(2016, 9, 30),
        march_coverage_sensitivity_heldout_acq_end=date(2016, 8, 31),
    )


def assign_partition(acquisition_date: date, proto: FrozenProtocol) -> TemporalPartition:
    if proto.initial_train_acq_start <= acquisition_date <= proto.initial_train_acq_end:
        return TemporalPartition.INITIAL_TRAIN
    if proto.validation_acq_start <= acquisition_date <= proto.validation_acq_end:
        return TemporalPartition.VALIDATION
    if proto.held_out_acq_start <= acquisition_date <= proto.held_out_acq_end:
        return TemporalPartition.HELD_OUT
    return TemporalPartition.OUTSIDE_PRIMARY


def acquisition_month(acquisition_date: date) -> date:
    return acquisition_date.replace(day=1)
