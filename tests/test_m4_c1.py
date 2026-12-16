"""Focused tests for M4.C1 monetary infrastructure and models."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import Ridge

from customer_intelligence.m4.features import (
    ALL_PREDICTOR_NAMES,
    EXCLUDED_FROM_PREDICTORS,
    RIDGE_PREDICTOR_NAMES,
    add_derived_indicators,
)
from customer_intelligence.m4.gbr import expand_gb_grid
from customer_intelligence.m4.metrics import (
    cross_landmark_reduction,
    monetary_metrics,
    project_nonnegative,
    projection_diagnostics,
)
from customer_intelligence.m4.preprocess_gb import GBPreprocessor
from customer_intelligence.m4.preprocess_ridge import RidgePreprocessor
from customer_intelligence.m4.selection import select_gb_index, select_ridge_index


def _toy_frame(n: int = 40, landmark: int = 30, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    r = rng.integers(0, 60, size=n).astype(float)
    r[::7] = np.nan
    plan = rng.choice([7, 30, 31, np.nan], size=n)
    df = pd.DataFrame(
        {
            "msno": [f"c{i:03d}" for i in range(n)],
            "landmark_days": landmark,
            "acquisition_month": ["2015-01-01"] * (n // 2) + ["2015-02-01"] * (n - n // 2),
            "registration_to_acquisition_days": rng.integers(0, 100, size=n),
            "cum_observed_payment_amount_ntd": rng.integers(100, 500, size=n),
            "n_observed_payments": rng.integers(1, 5, size=n),
            "n_observed_transactions": rng.integers(1, 8, size=n),
            "last_eligible_payment_amount_ntd": rng.integers(100, 200, size=n),
            "mean_eligible_payment_amount_ntd": rng.uniform(100, 200, size=n),
            "days_since_last_payment": rng.integers(0, 30, size=n),
            "days_since_last_transaction": rng.integers(0, 30, size=n),
            "observable_plan_days": plan,
            "observable_plan_list_price": rng.choice([149, 180, np.nan], size=n),
            "observable_is_auto_renew": rng.choice([0, 1, np.nan], size=n),
            "observable_plan_ambiguous": False,
            "n_cancel_events_observed": 0,
            "n_renewal_like_events_observed": rng.integers(0, 3, size=n),
            "had_observable_plan_change": False,
            "remaining_entitlement_days": r,
            "landmark_lifecycle_state": rng.choice(["active", "in_grace"], size=n),
            "remaining_payments_ntd": rng.uniform(0, 800, size=n),
            "observed_payments_ntd": rng.uniform(100, 400, size=n),
            "total_h180_payments_ntd": np.nan,
            "survival_risk_set_eligible": True,
            "structured_comparator_eligible": True,
        }
    )
    df["total_h180_payments_ntd"] = df["observed_payments_ntd"] + df["remaining_payments_ntd"]
    return add_derived_indicators(df)


def test_allowlist_excludes_forbidden_and_episode_count():
    assert "n_historical_episodes_before_acquisition" not in ALL_PREDICTOR_NAMES
    for name in EXCLUDED_FROM_PREDICTORS:
        assert name not in ALL_PREDICTOR_NAMES
    assert "observable_plan_is_30" not in RIDGE_PREDICTOR_NAMES
    assert "observable_plan_is_30" in ALL_PREDICTOR_NAMES
    assert "landmark_lifecycle_state" in ALL_PREDICTOR_NAMES


def test_derived_indicators_preserve_undefinedness():
    df = _toy_frame(20)
    assert df.loc[df["remaining_entitlement_days"].isna(), "expire_equals_landmark"].isna().all()
    assert df.loc[df["remaining_entitlement_days"].isna(), "entitlement_covers_h180"].isna().all()
    known = df["remaining_entitlement_days"].notna()
    assert (
        df.loc[known, "entitlement_covers_h180"]
        == (df.loc[known, "remaining_entitlement_days"] >= (180 - 30)).astype(float)
    ).all()
    assert df.loc[df["observable_plan_days"].isna(), "observable_plan_is_30"].isna().all()


def test_zero_entitlement_vs_missing():
    df = pd.DataFrame(
        {
            "landmark_days": [30, 30],
            "remaining_entitlement_days": [0.0, np.nan],
            "observable_plan_days": [30.0, 30.0],
        }
    )
    out = add_derived_indicators(df)
    assert out.loc[0, "expire_equals_landmark"] == 1.0
    assert np.isnan(out.loc[1, "expire_equals_landmark"])


def test_ridge_train_only_and_unseen_categories():
    train = _toy_frame(60, seed=1)
    val = _toy_frame(30, seed=2)
    val.loc[0, "landmark_lifecycle_state"] = "brand_new_state"
    prep = RidgePreprocessor().fit(train)
    Xtr = prep.transform(train)
    Xva = prep.transform(val)
    assert Xtr.shape[1] == Xva.shape[1] == len(prep.feature_names_)
    assert prep.unseen_counts_.get("landmark_lifecycle_state", 0) >= 1
    # Validation must not alter fitted medians
    med_before = dict(prep.medians_)
    prep.transform(val)
    assert prep.medians_ == med_before


def test_gb_native_missing_and_categorical_indices():
    train = _toy_frame(50, seed=3)
    val = _toy_frame(20, seed=4)
    prep = GBPreprocessor().fit(train)
    Xtr, _ = prep.transform(train)
    assert np.isnan(Xtr[:, prep.feature_names_.index("remaining_entitlement_days")]).any()
    assert prep.categorical_feature_indices_


def test_ridge_alpha_scaling_and_intercept():
    train = _toy_frame(80, seed=5)
    y = train["remaining_payments_ntd"].to_numpy(dtype=float)
    prep = RidgePreprocessor().fit(train)
    X = prep.transform(train)
    lam = 0.01
    alpha = len(train) * lam
    model = Ridge(alpha=alpha, fit_intercept=True, solver="svd").fit(X, y)
    assert model.fit_intercept is True
    assert abs(alpha - len(train) * lam) < 1e-12


def test_gb_grid_size_and_tie_break():
    grid = expand_gb_grid(
        {
            "max_iter": [100, 300],
            "max_leaf_nodes": [7, 31],
            "min_samples_leaf": [50, 200],
            "l2_regularization": [0.0, 10.0],
        }
    )
    assert len(grid) == 16
    cands = [
        {
            "projected_validation_rmse": 10.0,
            "max_leaf_nodes": 31,
            "min_samples_leaf": 50,
            "l2_regularization": 0.0,
            "max_iter": 100,
        },
        {
            "projected_validation_rmse": 10.0 + 1e-15,
            "max_leaf_nodes": 7,
            "min_samples_leaf": 200,
            "l2_regularization": 10.0,
            "max_iter": 300,
        },
        {
            "projected_validation_rmse": 11.0,
            "max_leaf_nodes": 7,
            "min_samples_leaf": 200,
            "l2_regularization": 10.0,
            "max_iter": 100,
        },
    ]
    # Second is numerically tied and simpler on leaf nodes
    assert select_gb_index(cands, rtol=1e-9, atol=1e-12) == 1


def test_ridge_tie_prefers_larger_lambda():
    cands = [
        {"projected_validation_rmse": 5.0, "lambda": 1e-3},
        {"projected_validation_rmse": 5.0, "lambda": 1e-1},
        {"projected_validation_rmse": 6.0, "lambda": 1.0},
    ]
    assert select_ridge_index(cands, rtol=1e-9, atol=1e-12) == 1


def test_projection_and_metrics_identity():
    y = np.array([0.0, 10.0, 50.0])
    raw = np.array([-5.0, 12.0, 40.0])
    scored = project_nonnegative(raw)
    assert np.array_equal(scored, np.array([0.0, 12.0, 40.0]))
    diag = projection_diagnostics(y, raw)
    assert diag["n_negative_raw"] == 1
    assert diag["projection_does_not_increase_abs_or_sq_error_on_negatives"]
    obs = np.array([100.0, 100.0, 100.0])
    total = obs + y
    m = monetary_metrics(y, scored, y_total=total, observed=obs, acquisition_month=["2015-01-01"] * 3)
    assert m["remaining_vs_total_error_max_abs_diff"] < 1e-12
    assert m["cohort_wape_remaining"] is not None


def test_cohort_wape_definition():
    y = np.array([10.0, 10.0, 10.0, 10.0])
    p = np.array([12.0, 8.0, 15.0, 5.0])
    months = np.array(["2015-01-01", "2015-01-01", "2015-02-01", "2015-02-01"])
    m = monetary_metrics(y, p, acquisition_month=months)
    # cohort Jan err sum=0, Feb err sum=0 -> WAPE num=0
    assert m["cohort_wape_remaining"] == 0.0
    p2 = np.array([20.0, 20.0, 0.0, 0.0])
    m2 = monetary_metrics(y, p2, acquisition_month=months)
    # Jan sum err=20, Feb sum err=-20, abs sum=40, sum y=40 -> 1.0
    assert abs(m2["cohort_wape_remaining"] - 1.0) < 1e-12


def test_zero_denominator_flags():
    y = np.zeros(3)
    p = np.array([1.0, 2.0, 3.0])
    m = monetary_metrics(y, p, acquisition_month=["2015-01-01"] * 3)
    assert m["aggregate_relative_error_remaining"] is None
    assert m["aggregate_relative_error_remaining_zero_denominator"]
    assert m["cohort_wape_remaining"] is None


def test_cross_landmark_formula():
    out = cross_landmark_reduction(100.0, 64.0, 0.1, 0.3)
    assert abs(out["mse_reduction_L60_vs_L30"] - 0.36) < 1e-12
    assert abs(out["mse_skill_diff_L60_minus_L30"] - 0.2) < 1e-12


def test_prediction_key_alignment_under_reorder(tmp_path):
    df = _toy_frame(25, seed=9)
    prep = RidgePreprocessor().fit(df)
    X = prep.transform(df)
    model = Ridge(alpha=1.0, solver="svd").fit(X, df["remaining_payments_ntd"])
    raw = model.predict(X)
    shuf = df.sample(frac=1.0, random_state=1).reset_index(drop=True)
    raw2 = model.predict(prep.transform(shuf))
    a = pd.DataFrame({"msno": df["msno"], "raw": raw})
    b = pd.DataFrame({"msno": shuf["msno"], "raw2": raw2})
    m = a.merge(b, on="msno")
    assert np.allclose(m["raw"], m["raw2"])
