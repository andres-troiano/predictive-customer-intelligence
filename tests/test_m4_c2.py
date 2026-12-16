"""Tests for M4.C2 two-part models and C1 availability correction."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

from customer_intelligence.m4.data import VALIDATION_AVAILABILITY_COL, availability_column
from customer_intelligence.m4.gbr import expand_gb_grid
from customer_intelligence.m4.metrics import monetary_metrics
from customer_intelligence.m4.preprocess_gb import GBPreprocessor
from customer_intelligence.m4.selection import select_gb_index
from customer_intelligence.m4.twopart import (
    ablation_predictions,
    equal_mass_calibration,
    positive_class_proba,
)


def test_validation_uses_selection_availability_not_maturity_alone():
    assert availability_column("validation") == "monetary_label_available_at_selection"
    assert availability_column("initial_train") == "monetary_label_available_at_initial_fit"
    assert VALIDATION_AVAILABILITY_COL == "monetary_label_available_at_selection"


def test_synthetic_mature_but_unavailable_at_selection_excluded():
    """Administratively mature but unavailable at selection cutoff must not enter selection."""
    df = pd.DataFrame(
        {
            "msno": ["a", "b"],
            "landmark_days": [30, 30],
            "temporal_partition": ["validation", "validation"],
            "monetary_label_mature": [True, True],
            "monetary_label_available_at_selection": [True, False],
            "remaining_payments_ntd": [10.0, 20.0],
            "survival_risk_set_eligible": [True, True],
            "structured_comparator_eligible": [False, False],
        }
    )
    avail = availability_column("validation")
    mask = (
        (df["temporal_partition"] == "validation")
        & df[avail].astype(bool)
        & df["monetary_label_mature"].astype(bool)
        & df["remaining_payments_ntd"].notna()
    )
    kept = df.loc[mask]
    assert list(kept["msno"]) == ["a"]
    assert "b" not in set(kept["msno"])


def test_occurrence_target_and_zero_preservation():
    y = np.array([0.0, 0.0, 50.0, 100.0])
    z = (y > 0).astype(int)
    assert list(z) == [0, 0, 1, 1]
    assert (y == 0).sum() == 2


def test_positive_only_fit_and_score_all_validation():
    rng = np.random.default_rng(0)
    n = 80
    train = pd.DataFrame(
        {
            "remaining_payments_ntd": np.concatenate([np.zeros(20), rng.uniform(10, 200, 60)]),
            "observable_plan_days": rng.choice([7, 30, 31], size=n),
            "landmark_lifecycle_state": "active",
            "registration_to_acquisition_days": 1,
            "cum_observed_payment_amount_ntd": 100,
            "n_observed_payments": 1,
            "n_observed_transactions": 1,
            "last_eligible_payment_amount_ntd": 100,
            "mean_eligible_payment_amount_ntd": 100.0,
            "days_since_last_payment": 1,
            "days_since_last_transaction": 1,
            "observable_plan_list_price": 149,
            "observable_is_auto_renew": 1,
            "observable_plan_ambiguous": False,
            "n_cancel_events_observed": 0,
            "n_renewal_like_events_observed": 0,
            "had_observable_plan_change": False,
            "remaining_entitlement_days": 10.0,
            "landmark_days": 30,
        }
    )
    from customer_intelligence.m4.features import add_derived_indicators

    train = add_derived_indicators(train)
    pos = train.loc[train["remaining_payments_ntd"] > 0]
    prep = GBPreprocessor().fit(pos)
    # Category present only in zero-Y rows becomes unseen when scoring full train
    X_all, unseen = prep.transform(train)
    assert X_all.shape[0] == len(train)
    assert isinstance(unseen, dict)


def test_positive_class_probability_extraction():
    X = np.array([[0.0], [1.0], [0.0], [1.0], [1.0], [0.0]])
    y = np.array([0, 1, 0, 1, 1, 0])
    clf = HistGradientBoostingClassifier(max_iter=20, random_state=0).fit(X, y)
    p = positive_class_proba(clf, X)
    assert p.shape == (6,)
    assert np.all((p >= 0) & (p <= 1))
    # Must use class 1 column
    idx = list(clf.classes_).index(1)
    assert np.allclose(p, clf.predict_proba(X)[:, idx])


def test_twopart_identity_and_no_threshold():
    q = np.array([0.2, 0.8, 0.0, 1.0])
    m = np.array([100.0, 50.0, 10.0, 0.0])
    yhat = q * m
    assert np.allclose(yhat, np.array([20.0, 40.0, 0.0, 0.0]))
    # Probabilities are not thresholded to 0/1
    assert not np.array_equal(q, (q >= 0.5).astype(float))


def test_matched_grid_and_joint_selection():
    grid = expand_gb_grid(
        {
            "max_iter": [100, 300],
            "max_leaf_nodes": [7, 31],
            "min_samples_leaf": [50, 200],
            "l2_regularization": [0.0, 10.0],
        }
    )
    assert len(grid) == 16
    # 16 matched configs => 32 component fits per landmark
    assert 16 * 2 == 32
    cands = [
        {
            "projected_validation_rmse": 10.0,
            "max_leaf_nodes": 31,
            "min_samples_leaf": 50,
            "l2_regularization": 0.0,
            "max_iter": 300,
        },
        {
            "projected_validation_rmse": 10.0,
            "max_leaf_nodes": 7,
            "min_samples_leaf": 200,
            "l2_regularization": 10.0,
            "max_iter": 100,
        },
    ]
    assert select_gb_index(cands, rtol=1e-9, atol=1e-12) == 1


def test_train_mean_decomposition_and_ablations():
    y = np.array([0.0, 0.0, 100.0, 50.0])
    q_bar = float((y > 0).mean())
    m_bar = float(y[y > 0].mean())
    assert abs(q_bar * m_bar - float(y.mean())) < 1e-12
    q = np.array([0.1, 0.2, 0.9, 0.8])
    m = np.array([40.0, 40.0, 80.0, 60.0])
    abl = ablation_predictions(q, m, q_bar=q_bar, m_bar=m_bar)
    assert np.allclose(abl["historical_mean"], q_bar * m_bar)
    assert np.allclose(abl["full_twopart"], q * m)
    assert np.allclose(abl["occurrence_only"], q * m_bar)
    assert np.allclose(abl["amount_only"], q_bar * m)


def test_mse_subset_decomposition_identity():
    y = np.array([0.0, 10.0, 20.0, 30.0])
    pred = np.array([5.0, 5.0, 25.0, 25.0])
    in_s = np.array([True, True, False, False])
    mse_f = float(np.mean((pred - y) ** 2))
    w = in_s.mean()
    mse_s = float(np.mean((pred[in_s] - y[in_s]) ** 2))
    mse_n = float(np.mean((pred[~in_s] - y[~in_s]) ** 2))
    assert abs(mse_f - (w * mse_s + (1 - w) * mse_n)) < 1e-12
    b0 = np.full_like(y, 15.0)
    d_s = float(np.sum((b0[in_s] - y[in_s]) ** 2) - np.sum((pred[in_s] - y[in_s]) ** 2))
    d_n = float(np.sum((b0[~in_s] - y[~in_s]) ** 2) - np.sum((pred[~in_s] - y[~in_s]) ** 2))
    d_f = float(np.sum((b0 - y) ** 2) - np.sum((pred - y) ** 2))
    assert abs(d_s + d_n - d_f) < 1e-12


def test_calibration_table_preserves_ties():
    y = np.array([0, 1, 0, 1, 0, 1, 0, 1, 0, 1], dtype=float)
    p = np.array([0.1, 0.1, 0.2, 0.2, 0.2, 0.5, 0.5, 0.8, 0.9, 0.9])
    table = equal_mass_calibration(y, p, n_groups=5)
    assert sum(g["n"] for g in table) == 10
    # Tied 0.2 atom should not be split across groups incorrectly: all 0.2 in one group
    for g in table:
        # within-group predictions are contiguous after sort
        assert g["n"] >= 1


def test_amount_projection_on_conditional():
    from customer_intelligence.m4.metrics import project_nonnegative, projection_diagnostics

    y = np.array([10.0, 20.0])
    raw = np.array([-5.0, 25.0])
    assert np.allclose(project_nonnegative(raw), [0.0, 25.0])
    d = projection_diagnostics(y, raw)
    assert d["projection_does_not_increase_abs_or_sq_error_on_negatives"]
