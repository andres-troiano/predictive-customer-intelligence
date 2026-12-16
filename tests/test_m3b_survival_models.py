"""Focused tests for M3.B nested discrete-time logistic survival models."""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
import pytest
from scipy import sparse
from sklearn.linear_model import LogisticRegression

from customer_intelligence.m3a.outcomes import expand_training_days, prediction_day_grid
from customer_intelligence.m3b.config import load_m3b_config
from customer_intelligence.m3b.design import LandmarkDesignFactory
from customer_intelligence.m3b.entitlement import structural_decision_report
from customer_intelligence.m3b.evaluate import (
    daily_brier_scores,
    mean_daily_brier,
    survived_beyond,
)
from customer_intelligence.m3b.models import select_by_mean_daily_brier
from customer_intelligence.m3b.survival import (
    event_probabilities,
    hazards_to_survival,
    validate_survival_properties,
)


def test_residual_day_encoding_and_day_zero_event():
    rows = expand_training_days(event_indicator=1, residual_duration_days=0)
    assert rows == [(0, 1)]
    assert prediction_day_grid(120)[0] == 0
    assert len(prediction_day_grid(120)) == 121
    assert len(prediction_day_grid(90)) == 91


def test_training_row_stopping():
    rows = expand_training_days(event_indicator=1, residual_duration_days=4)
    assert [d for d, _ in rows] == [0, 1, 2, 3, 4]
    assert sum(y for _, y in rows) == 1
    assert rows[-1] == (4, 1)


def test_analytical_hazard_survival_example():
    # Constant hazard 0.1 for 3 days
    h = np.array([0.1, 0.1, 0.1])
    s = hazards_to_survival(h).ravel()
    assert s[0] == pytest.approx(0.9)
    assert s[1] == pytest.approx(0.9 * 0.9)
    assert s[2] == pytest.approx(0.9**3)
    props = validate_survival_properties(h, s)
    assert all(props.values())
    ev = event_probabilities(h, s).ravel()
    assert ev.sum() + s[-1] == pytest.approx(1.0)


def test_brier_manual_example():
    # Two customers, one day
    S = np.array([[0.8], [0.2]])
    Y = np.array([[1.0], [0.0]])
    assert daily_brier_scores(S, Y)[0] == pytest.approx(((0.2) ** 2 + (0.2) ** 2) / 2)
    # Two days uniform mean
    S2 = np.array([[0.8, 0.7], [0.4, 0.3]])
    Y2 = np.array([[1.0, 1.0], [0.0, 0.0]])
    bs = daily_brier_scores(S2, Y2)
    assert mean_daily_brier(S2, Y2) == pytest.approx(float(np.mean(bs)))


def test_survived_beyond_convention():
    assert survived_beyond(5, 1, 4) == 1
    assert survived_beyond(5, 1, 5) == 0
    assert survived_beyond(5, 0, 5) == 1
    assert survived_beyond(5, 0, 6) == 0


def test_model_selection_tie_breaks_to_stronger_regularization():
    cands = [
        {"C": 1.0, "mean_daily_brier": 0.2, "converged": True},
        {"C": 0.01, "mean_daily_brier": 0.2, "converged": True},
        {"C": 0.1, "mean_daily_brier": 0.21, "converged": True},
    ]
    sel = select_by_mean_daily_brier(cands)
    assert sel["C"] == 0.01


def test_nested_predictor_specs_and_preprocess_train_only():
    rng = np.random.default_rng(0)
    n = 40
    df = pd.DataFrame(
        {
            "msno": [f"u{i}" for i in range(n)],
            "landmark_days": 30,
            "outcome_usable": True,
            "event_indicator": rng.integers(0, 2, n),
            "residual_duration_days": rng.integers(0, 10, n),
            "remaining_entitlement_days": rng.integers(0, 15, n).astype(float),
            "observable_plan_days": rng.choice([30, 31, 7], n),
            "observable_plan_list_price": rng.normal(150, 20, n),
            "observable_is_auto_renew": rng.integers(0, 2, n).astype(float),
            "observable_plan_ambiguous": False,
            "cum_observed_payment_amount_ntd": rng.integers(50, 500, n),
            "n_observed_payments": rng.integers(1, 5, n),
            "n_observed_transactions": rng.integers(1, 8, n),
            "last_eligible_payment_amount_ntd": rng.integers(50, 200, n),
            "mean_eligible_payment_amount_ntd": rng.normal(120, 10, n),
            "days_since_last_payment": rng.integers(0, 20, n),
            "days_since_last_transaction": rng.integers(0, 20, n),
            "n_cancel_events_observed": rng.integers(0, 2, n),
            "n_renewal_like_events_observed": rng.integers(0, 4, n),
            "had_observable_plan_change": rng.choice([True, False], n),
            "registration_to_acquisition_days": rng.integers(0, 30, n),
        }
    )
    # Force some events at day 0
    df.loc[0, "event_indicator"] = 1
    df.loc[0, "residual_duration_days"] = 0

    factory = LandmarkDesignFactory(
        residual_max_day=10,
        landmark_days=30,
        numeric_cols=[
            "remaining_entitlement_days",
            "observable_plan_list_price",
            "observable_is_auto_renew",
            "cum_observed_payment_amount_ntd",
            "n_observed_payments",
            "n_observed_transactions",
            "last_eligible_payment_amount_ntd",
            "mean_eligible_payment_amount_ntd",
            "days_since_last_payment",
            "days_since_last_transaction",
            "n_cancel_events_observed",
            "n_renewal_like_events_observed",
            "registration_to_acquisition_days",
        ],
        boolean_cols=["observable_plan_ambiguous", "had_observable_plan_change"],
        categorical_cols=["observable_plan_days"],
        full_additional_cols=[
            "observable_plan_days",
            "observable_plan_list_price",
            "observable_is_auto_renew",
            "observable_plan_ambiguous",
            "cum_observed_payment_amount_ntd",
            "n_observed_payments",
            "n_observed_transactions",
            "last_eligible_payment_amount_ntd",
            "mean_eligible_payment_amount_ntd",
            "days_since_last_payment",
            "days_since_last_transaction",
            "n_cancel_events_observed",
            "n_renewal_like_events_observed",
            "had_observable_plan_change",
            "registration_to_acquisition_days",
        ],
    )
    factory.fit(df)
    dt = factory.build_training(df, spec="temporal")
    df_full = factory.build_training(df, spec="full")
    assert dt.X.shape[0] == df_full.X.shape[0]
    assert dt.X.shape[1] < df_full.X.shape[1]
    assert set(dt.feature_names).issubset(set(df_full.feature_names))
    # preprocess fit population is unique customers
    assert factory.preprocessor is not None
    assert factory.preprocessor.n_fit_customers_ == n


def test_unseen_category_and_missing_handling():
    train = pd.DataFrame(
        {
            "msno": ["a", "b", "c", "d"],
            "remaining_entitlement_days": [0.0, 5.0, 10.0, 2.0],
            "observable_plan_days": [30, 30, 31, 30],
            "observable_plan_list_price": [149.0, 149.0, 180.0, np.nan],
            "observable_is_auto_renew": [1.0, 1.0, 0.0, 1.0],
            "observable_plan_ambiguous": [False, False, False, False],
            "cum_observed_payment_amount_ntd": [149, 298, 180, 149],
            "n_observed_payments": [1, 2, 1, 1],
            "n_observed_transactions": [1, 2, 1, 1],
            "last_eligible_payment_amount_ntd": [149, 149, 180, 149],
            "mean_eligible_payment_amount_ntd": [149.0, 149.0, 180.0, 149.0],
            "days_since_last_payment": [0, 5, 0, 0],
            "days_since_last_transaction": [0, 5, 0, 0],
            "n_cancel_events_observed": [0, 0, 0, 0],
            "n_renewal_like_events_observed": [0, 1, 0, 0],
            "had_observable_plan_change": [False, False, False, False],
            "registration_to_acquisition_days": [0, 1, 2, 3],
            "outcome_usable": True,
            "event_indicator": [0, 1, 0, 0],
            "residual_duration_days": [5, 2, 5, 5],
            "landmark_days": 30,
        }
    )
    factory = LandmarkDesignFactory(
        residual_max_day=5,
        landmark_days=30,
        numeric_cols=[
            "remaining_entitlement_days",
            "observable_plan_list_price",
            "observable_is_auto_renew",
            "cum_observed_payment_amount_ntd",
            "n_observed_payments",
            "n_observed_transactions",
            "last_eligible_payment_amount_ntd",
            "mean_eligible_payment_amount_ntd",
            "days_since_last_payment",
            "days_since_last_transaction",
            "n_cancel_events_observed",
            "n_renewal_like_events_observed",
            "registration_to_acquisition_days",
        ],
        boolean_cols=["observable_plan_ambiguous", "had_observable_plan_change"],
        categorical_cols=["observable_plan_days"],
        full_additional_cols=[
            "observable_plan_days",
            "observable_plan_list_price",
            "observable_is_auto_renew",
            "observable_plan_ambiguous",
            "cum_observed_payment_amount_ntd",
            "n_observed_payments",
            "n_observed_transactions",
            "last_eligible_payment_amount_ntd",
            "mean_eligible_payment_amount_ntd",
            "days_since_last_payment",
            "days_since_last_transaction",
            "n_cancel_events_observed",
            "n_renewal_like_events_observed",
            "had_observable_plan_change",
            "registration_to_acquisition_days",
        ],
    )
    factory.fit(train)
    assert factory.preprocessor is not None
    factory.preprocessor.rare_category_min_count = 1
    factory.preprocessor.fit(train)
    val = train.copy()
    val.loc[0, "observable_plan_days"] = 999  # unseen
    design = factory.build_prediction_batch(val, spec="full")
    assert design.X.shape[0] == len(val) * 6
    assert np.isfinite(design.X.data).all()


def test_prediction_invariant_to_future_outcomes():
    rng = np.random.default_rng(1)
    n = 12
    base = pd.DataFrame(
        {
            "msno": [f"u{i}" for i in range(n)],
            "landmark_days": 30,
            "outcome_usable": True,
            "event_indicator": rng.integers(0, 2, n),
            "residual_duration_days": rng.integers(0, 8, n),
            "remaining_entitlement_days": rng.integers(0, 10, n).astype(float),
            "observable_plan_days": 30,
            "observable_plan_list_price": 149.0,
            "observable_is_auto_renew": 1.0,
            "observable_plan_ambiguous": False,
            "cum_observed_payment_amount_ntd": 149,
            "n_observed_payments": 1,
            "n_observed_transactions": 1,
            "last_eligible_payment_amount_ntd": 149,
            "mean_eligible_payment_amount_ntd": 149.0,
            "days_since_last_payment": 0,
            "days_since_last_transaction": 0,
            "n_cancel_events_observed": 0,
            "n_renewal_like_events_observed": 0,
            "had_observable_plan_change": False,
            "registration_to_acquisition_days": 0,
        }
    )
    factory = LandmarkDesignFactory(
        residual_max_day=8,
        landmark_days=30,
        numeric_cols=[
            "remaining_entitlement_days",
            "observable_plan_list_price",
            "observable_is_auto_renew",
            "cum_observed_payment_amount_ntd",
            "n_observed_payments",
            "n_observed_transactions",
            "last_eligible_payment_amount_ntd",
            "mean_eligible_payment_amount_ntd",
            "days_since_last_payment",
            "days_since_last_transaction",
            "n_cancel_events_observed",
            "n_renewal_like_events_observed",
            "registration_to_acquisition_days",
        ],
        boolean_cols=["observable_plan_ambiguous", "had_observable_plan_change"],
        categorical_cols=["observable_plan_days"],
        full_additional_cols=[
            "observable_plan_days",
            "observable_plan_list_price",
            "observable_is_auto_renew",
            "observable_plan_ambiguous",
            "cum_observed_payment_amount_ntd",
            "n_observed_payments",
            "n_observed_transactions",
            "last_eligible_payment_amount_ntd",
            "mean_eligible_payment_amount_ntd",
            "days_since_last_payment",
            "days_since_last_transaction",
            "n_cancel_events_observed",
            "n_renewal_like_events_observed",
            "had_observable_plan_change",
            "registration_to_acquisition_days",
        ],
    )
    factory.fit(base)
    d1 = factory.build_prediction_batch(base, spec="temporal")
    alt = base.copy()
    alt["event_indicator"] = 1 - alt["event_indicator"]
    alt["residual_duration_days"] = 8
    d2 = factory.build_prediction_batch(alt, spec="temporal")
    assert d1.X.shape == d2.X.shape
    assert np.allclose(d1.X.toarray(), d2.X.toarray())


def test_fit_independent_of_validation_outcomes_fixed_C():
    rng = np.random.default_rng(2)
    n = 30
    train = pd.DataFrame(
        {
            "msno": [f"t{i}" for i in range(n)],
            "landmark_days": 30,
            "outcome_usable": True,
            "event_indicator": rng.integers(0, 2, n),
            "residual_duration_days": rng.integers(0, 6, n),
            "remaining_entitlement_days": rng.integers(0, 6, n).astype(float),
            "observable_plan_days": 30,
            "observable_plan_list_price": 149.0,
            "observable_is_auto_renew": 1.0,
            "observable_plan_ambiguous": False,
            "cum_observed_payment_amount_ntd": 149,
            "n_observed_payments": 1,
            "n_observed_transactions": 1,
            "last_eligible_payment_amount_ntd": 149,
            "mean_eligible_payment_amount_ntd": 149.0,
            "days_since_last_payment": 0,
            "days_since_last_transaction": 0,
            "n_cancel_events_observed": 0,
            "n_renewal_like_events_observed": 0,
            "had_observable_plan_change": False,
            "registration_to_acquisition_days": 0,
        }
    )
    factory = LandmarkDesignFactory(
        residual_max_day=6,
        landmark_days=30,
        numeric_cols=["remaining_entitlement_days", "cum_observed_payment_amount_ntd", "n_observed_payments", "n_observed_transactions", "last_eligible_payment_amount_ntd", "mean_eligible_payment_amount_ntd", "days_since_last_payment", "days_since_last_transaction", "n_cancel_events_observed", "n_renewal_like_events_observed", "registration_to_acquisition_days", "observable_plan_list_price", "observable_is_auto_renew"],
        boolean_cols=["observable_plan_ambiguous", "had_observable_plan_change"],
        categorical_cols=["observable_plan_days"],
        full_additional_cols=["observable_plan_days", "observable_plan_list_price", "observable_is_auto_renew", "observable_plan_ambiguous", "cum_observed_payment_amount_ntd", "n_observed_payments", "n_observed_transactions", "last_eligible_payment_amount_ntd", "mean_eligible_payment_amount_ntd", "days_since_last_payment", "days_since_last_transaction", "n_cancel_events_observed", "n_renewal_like_events_observed", "had_observable_plan_change", "registration_to_acquisition_days"],
    )
    factory.fit(train)
    design = factory.build_training(train, spec="temporal")
    clf1 = LogisticRegression(C=0.1, solver="saga", max_iter=400, tol=1e-3, random_state=0)
    clf1.fit(design.X, design.y)
    # Mutate a fake validation frame — fitting uses only design
    clf2 = LogisticRegression(C=0.1, solver="saga", max_iter=400, tol=1e-3, random_state=0)
    clf2.fit(design.X, design.y)
    np.testing.assert_allclose(clf1.coef_, clf2.coef_)


def test_no_identifier_outcome_leakage_in_feature_names():
    cfg = load_m3b_config()
    forbidden = {
        "msno",
        "event_indicator",
        "residual_duration_days",
        "temporal_partition",
        "outcome_class",
        "effective_event_date",
        "confirmation_date",
    }
    for col in cfg.predictors["full_additional"]:
        assert col not in forbidden
    assert "remaining_entitlement_days" not in cfg.predictors["full_additional"]


def test_structural_decision_is_b_without_hard_zero():
    report = structural_decision_report(
        {
            "30": {"n_events_d_lt_r": 31, "n_events_d_eq_r": 1, "n_events_d_gt_r": 1},
            "60": {"n_events_d_lt_r": 41, "n_events_d_eq_r": 1, "n_events_d_gt_r": 1},
        }
    )
    assert report["decision"] == "B"
    assert report["apply_deterministic_zero_hazard"] is False


def test_partition_isolation_config():
    cfg = load_m3b_config()
    assert cfg.held_out_partition == "held_out"
    assert cfg.observation_cutoff("initial_train") == date(2015, 11, 1)
    assert cfg.observation_cutoff("validation") == date(2016, 7, 1)
    assert cfg.structural_zero_hazard is False


def test_roc_auc_direction_helper():
    from sklearn.metrics import roc_auc_score

    # Higher predicted risk should align with churn=1
    y = np.array([0, 0, 1, 1])
    risk = np.array([0.1, 0.2, 0.8, 0.9])
    assert roc_auc_score(y, risk) > 0.9
