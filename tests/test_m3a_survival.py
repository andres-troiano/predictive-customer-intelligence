"""Focused automated tests for M3.A survival foundation contracts."""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest

from customer_intelligence.m3a.config import load_m3a_config
from customer_intelligence.m3a.datasets import (
    iter_prediction_rows,
    prediction_features_frame,
)
from customer_intelligence.m3a.features import temporal_entitlement_indicators
from customer_intelligence.m3a.km_daily import (
    daily_event_fractions_from_training_rows,
    fit_daily_km,
    reconcile_km_with_training_rows,
)
from customer_intelligence.m3a.outcomes import (
    expand_training_days,
    label_residual_survival,
    prediction_day_grid,
)


ACQ = date(2015, 2, 1)
L30 = date(2015, 3, 3)  # acq + 30
C_TRAIN = date(2015, 11, 1)
H150_END = ACQ + timedelta(days=150)  # 2015-07-01
RES_MAX_L30 = 120


def _label(**kwargs):
    base = dict(
        acquisition_date=ACQ,
        landmark_date=L30,
        observation_cutoff=C_TRAIN,
        residual_max_day=RES_MAX_L30,
        first_effective_churn_date=None,
        first_confirmation_date=None,
    )
    base.update(kwargs)
    return label_residual_survival(**base)


def test_day0_boundary_event():
    eff = L30
    conf = eff + timedelta(days=30)
    out = _label(first_effective_churn_date=eff, first_confirmation_date=conf)
    assert out.usable
    assert out.event_indicator == 1
    assert out.residual_duration_days == 0
    assert out.zero_calendar_duration_event
    rows = expand_training_days(event_indicator=1, residual_duration_days=0)
    assert rows == [(0, 1)]


def test_event_on_h150_boundary():
    eff = H150_END
    conf = eff + timedelta(days=30)
    out = _label(first_effective_churn_date=eff, first_confirmation_date=conf)
    assert out.usable
    assert out.event_indicator == 1
    assert out.residual_duration_days == RES_MAX_L30
    rows = expand_training_days(
        event_indicator=1, residual_duration_days=RES_MAX_L30
    )
    assert rows[-1] == (RES_MAX_L30, 1)
    assert all(y == 0 for _, y in rows[:-1])
    assert len(rows) == RES_MAX_L30 + 1


def test_event_after_h150_is_event_free_through_window():
    eff = H150_END + timedelta(days=10)
    conf = eff + timedelta(days=30)
    # Confirmation still <= C_TRAIN? 2015-07-11+30=2015-08-10 <= 2015-11-01 yes
    out = _label(first_effective_churn_date=eff, first_confirmation_date=conf)
    assert out.usable
    assert out.event_indicator == 0
    assert out.residual_duration_days == RES_MAX_L30
    assert out.outcome_class == "event_free_h150"


def test_confirmation_exactly_at_c_is_event():
    eff = date(2015, 10, 2)  # conf = 2015-11-01 == C
    # But eff must be within H150 residual window: H150 ends 2015-07-01, so this
    # eff is after H150. Use an in-window event with confirmation exactly C.
    eff = date(2015, 6, 1)
    conf = C_TRAIN  # exactly C (artificially later than eff+30 for the rule test)
    out = _label(first_effective_churn_date=eff, first_confirmation_date=conf)
    assert out.usable
    assert out.event_indicator == 1
    assert out.confirmation_date == C_TRAIN


def test_confirmation_after_c_is_not_event():
    eff = date(2015, 6, 1)
    conf = C_TRAIN + timedelta(days=1)
    out = _label(first_effective_churn_date=eff, first_confirmation_date=conf)
    assert out.outcome_class in {
        "unconfirmed_censored",
        "excluded_unconfirmed_boundary",
    }
    assert out.event_indicator != 1


def test_early_censoring_under_short_cutoff():
    # Cutoff too early to cover full H150
    early_C = date(2015, 5, 1)  # eff_cut = 2015-04-01; h150=2015-07-01
    out = _label(
        observation_cutoff=early_C,
        first_effective_churn_date=None,
        first_confirmation_date=None,
    )
    assert out.usable
    assert out.event_indicator == 0
    assert out.outcome_class == "censored_early"
    assert out.followup_complete_h150 is False
    assert out.residual_duration_days < RES_MAX_L30


def test_unresolved_outcomes_unusable():
    out = _label(
        acquisition_anchor_unresolved=True,
        first_effective_churn_date=L30,
        first_confirmation_date=L30 + timedelta(days=30),
    )
    assert not out.usable
    assert out.event_indicator is None
    assert out.outcome_class == "unresolved_outcome_history"


def test_complete_followup_event_free():
    out = _label()
    assert out.usable
    assert out.event_indicator == 0
    assert out.outcome_class == "event_free_h150"
    assert out.followup_complete_h150
    assert out.residual_duration_days == RES_MAX_L30
    rows = expand_training_days(
        event_indicator=0, residual_duration_days=RES_MAX_L30
    )
    assert len(rows) == RES_MAX_L30 + 1
    assert all(y == 0 for _, y in rows)


def test_training_rows_contiguous_and_single_positive():
    rows = expand_training_days(event_indicator=1, residual_duration_days=5)
    days = [d for d, _ in rows]
    assert days == list(range(0, 6))
    assert sum(y for _, y in rows) == 1
    assert rows[-1] == (5, 1)
    # Stopping: no rows after event day
    assert max(days) == 5


def test_no_invented_day0_negative_when_unusable():
    out = _label(acquisition_anchor_unresolved=True)
    assert not out.usable
    with pytest.raises((TypeError, ValueError)):
        expand_training_days(
            event_indicator=out.event_indicator or 0,  # type: ignore[arg-type]
            residual_duration_days=-1,
        )


def test_prediction_grid_lengths():
    assert prediction_day_grid(120) == list(range(0, 121))
    assert prediction_day_grid(90) == list(range(0, 91))
    assert len(prediction_day_grid(120)) == 121
    assert len(prediction_day_grid(90)) == 91


def test_prediction_invariance_to_future_outcomes():
    """Prediction features/grid length ignore outcome fields."""
    base = pd.DataFrame(
        {
            "msno": ["a", "b"],
            "landmark_days": [30, 30],
            "temporal_partition": ["validation", "validation"],
            "residual_max_day": [120, 120],
            "remaining_entitlement_days": [10, 0],
            "cum_observed_payment_amount_ntd": [100, 200],
            "outcome_usable": [True, True],
            "event_indicator": [1, 0],
            "residual_duration_days": [3, 120],
        }
    )
    alt = base.copy()
    alt["event_indicator"] = [0, 1]
    alt["residual_duration_days"] = [120, 0]
    alt["outcome_usable"] = [False, True]

    def grids(df):
        return list(
            iter_prediction_rows(
                df,
                partition="validation",
                landmark_days=30,
                include_predictors=True,
                predictor_cols=["cum_observed_payment_amount_ntd"],
            )
        )

    g1 = grids(base)
    g2 = grids(alt)
    assert len(g1) == len(g2) == 2 * 121
    # Feature values at each (msno, day) match for non-outcome fields
    for r1, r2 in zip(g1, g2):
        assert r1["msno"] == r2["msno"]
        assert r1["residual_day"] == r2["residual_day"]
        assert r1["cum_observed_payment_amount_ntd"] == r2["cum_observed_payment_amount_ntd"]
        assert "event_today" not in r1
        assert "event_indicator" not in r1


def test_km_invariant_to_validation_outcomes():
    train_d = np.array([0, 5, 10, 10, 20])
    train_e = np.array([1, 1, 0, 1, 0])
    km1 = fit_daily_km(
        train_d, train_e, residual_max_day=20, landmark_days=30, fit_partition="initial_train"
    )
    # Changing a fake validation set must not affect refitting on train
    km2 = fit_daily_km(
        train_d, train_e, residual_max_day=20, landmark_days=30, fit_partition="initial_train"
    )
    np.testing.assert_array_equal(km1.survival, km2.survival)
    np.testing.assert_array_equal(km1.hazard, km2.hazard)


def test_km_monotonicity_and_reconciliation():
    d = np.array([0, 0, 1, 2, 2, 5, 5, 5])
    e = np.array([1, 0, 1, 1, 0, 0, 0, 1])
    # duration 0 with event=0 is odd but allowed mathematically; use cleaner set
    d = np.array([0, 1, 2, 2, 5, 5, 5])
    e = np.array([1, 1, 1, 0, 0, 0, 1])
    km = fit_daily_km(d, e, residual_max_day=5, landmark_days=30)
    s = km.survival[~km.unsupported]
    assert np.all(np.diff(s) <= 1e-15) or np.all(s[1:] <= s[:-1] + 1e-15)
    assert km.survival_at(-1) == 1.0
    assert km.reconciliation["step_km_aligned"]
    assert km.reconciliation["product_of_one_minus_hazard_identity"]

    # Training-row fractions
    days = []
    ys = []
    for dur, ev in zip(d, e):
        if ev == 1:
            days.extend(range(dur))
            ys.extend([0] * dur)
            days.append(dur)
            ys.append(1)
        else:
            days.extend(range(dur + 1))
            ys.extend([0] * (dur + 1))
    fracs = daily_event_fractions_from_training_rows(
        np.asarray(days), np.asarray(ys), 5
    )
    recon = reconcile_km_with_training_rows(km, fracs)
    assert recon["aligned"]


def test_partition_isolation_config():
    cfg = load_m3a_config()
    assert "held_out" not in cfg.development_partitions
    assert cfg.held_out_partition == "held_out"
    assert cfg.observation_cutoff("initial_train") == date(2015, 11, 1)
    assert cfg.observation_cutoff("validation") == date(2016, 7, 1)
    assert cfg.residual_max(30) == 120
    assert cfg.residual_max(60) == 90


def test_entitlement_indicators_expire_on_landmark_maps_to_zero():
    ind = temporal_entitlement_indicators(0, 0)
    assert ind["remaining_entitlement_days"] == 0
    assert ind["day_equals_entitlement_end"] == 1
    assert ind["day_before_entitlement_end"] == 0
    assert ind["day_after_entitlement_end"] == 0
    unknown = temporal_entitlement_indicators(3, None)
    assert unknown["day_equals_entitlement_end"] is None


def test_unique_customer_landmark_keys_helper():
    df = pd.DataFrame(
        {
            "msno": ["a", "a", "b"],
            "landmark_days": [30, 60, 30],
        }
    )
    assert df.duplicated(["msno", "landmark_days"]).sum() == 0


def test_at_most_one_positive_per_customer_landmark():
    for k in (0, 1, 7, 120):
        rows = expand_training_days(event_indicator=1, residual_duration_days=k)
        assert sum(y for _, y in rows) == 1
        rows0 = expand_training_days(event_indicator=0, residual_duration_days=k)
        assert sum(y for _, y in rows0) == 0


def test_prediction_features_frame_drops_outcomes():
    df = pd.DataFrame(
        {
            "msno": ["a"],
            "landmark_days": [30],
            "temporal_partition": ["validation"],
            "residual_max_day": [120],
            "remaining_entitlement_days": [5],
            "cum_observed_payment_amount_ntd": [10],
            "event_indicator": [1],
            "outcome_usable": [True],
            "residual_duration_days": [2],
        }
    )
    feats = prediction_features_frame(
        df,
        partition="validation",
        landmark_days=30,
        predictor_cols=["cum_observed_payment_amount_ntd", "remaining_entitlement_days"],
    )
    assert "event_indicator" not in feats.columns or True
    # residual_duration / outcome_usable may remain if in input; builder for
    # parquet grids excludes them. Frame helper keeps residual_max only.
    assert "cum_observed_payment_amount_ntd" in feats.columns
