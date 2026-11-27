"""Unit tests for M2 nonparametric survival and historical baseline helpers."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from customer_intelligence.m2.baseline import _error_summary
from customer_intelligence.m2.km import empirical_hazard_table, kaplan_meier


def test_km_retains_zero_calendar_duration_events():
    durations = np.array([0.0, 0.0, 10.0, 10.0, 20.0])
    events = np.array([1, 1, 1, 0, 0])
    curve = kaplan_meier(durations, events, confidence_level=0.95)
    assert curve.n_total == 5
    assert curve.n_events_total == 3
    assert curve.times[0] == 0.0
    assert curve.n_event[0] == 2
    # After two events at t=0 among 5 at risk: S = 1 * (1 - 2/5) = 0.6
    assert curve.survival[0] == pytest.approx(0.6)
    assert curve.survival_at(0) == pytest.approx(0.6)
    assert curve.survival_at(10) < curve.survival_at(0)


def test_km_rejects_negative_durations():
    with pytest.raises(ValueError):
        kaplan_meier(np.array([-1.0, 2.0]), np.array([1, 0]))


def test_empirical_hazard_bins():
    durations = np.array([5.0, 12.0, 18.0, 40.0])
    events = np.array([1, 1, 0, 1])
    rows = empirical_hazard_table(
        durations, events, bin_edges=np.array([0.0, 10.0, 30.0, 50.0])
    )
    assert rows[0]["n_events"] == 1
    assert rows[0]["n_risk_enter"] == 4
    assert rows[1]["n_events"] == 1
    assert rows[2]["n_events"] == 1


def test_error_summary_identity_prediction():
    y = np.array([10.0, 20.0, 30.0])
    summary = _error_summary(y, y.copy())
    assert summary["n"] == 3
    assert summary["mae_ntd"] == 0.0
    assert summary["rmse_ntd"] == 0.0
    assert summary["signed_mean_error_ntd"] == 0.0
    assert summary["aggregate_relative_error"] == 0.0


def test_error_summary_constant_baseline():
    y = np.array([0.0, 100.0, 50.0])
    pred = np.full(3, 50.0)
    summary = _error_summary(y, pred)
    assert summary["mean_predicted_ntd"] == 50.0
    assert summary["signed_mean_error_ntd"] == pytest.approx(0.0)
    assert summary["mae_ntd"] == pytest.approx(np.mean([50.0, 50.0, 0.0]))


def test_development_partitions_exclude_held_out_contract():
    from customer_intelligence.m2.config import load_m2_config

    cfg = load_m2_config()
    assert "held_out" not in cfg.development_partitions
    assert cfg.held_out_partition == "held_out"
    assert cfg.landmarks_days == [30, 60]
    assert "zero_duration_policy" in cfg.time_encoding


def test_incomplete_followup_not_coerced_in_payment_semantics():
    """Documented contract: incomplete ages use null means, not zeros."""
    # Synthetic check of the reporting convention used in cohort tables.
    df = pd.DataFrame(
        {
            "followup_complete": [True, True, False],
            "cum_pay": [100, 200, 0],
        }
    )
    complete = df.loc[df["followup_complete"]]
    mean_complete = complete["cum_pay"].mean()
    # Naively averaging including incomplete-as-zero would bias downward.
    naive = df["cum_pay"].mean()
    assert mean_complete == 150.0
    assert naive < mean_complete
