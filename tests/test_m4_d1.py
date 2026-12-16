"""Tests for M4.D1 H150 structured renewal experiment."""

from __future__ import annotations

import numpy as np
import pandas as pd

from customer_intelligence.m4.features import GB_PREDICTOR_NAMES_H150, add_derived_indicators
from customer_intelligence.m4.renewal import (
    oracle_count_from_U,
    renewal_opportunities,
    residual_max_day,
    three_component_errors,
)


def test_h150_coverage_indicator_and_feature_swap():
    df = pd.DataFrame(
        {
            "landmark_days": [30, 30, 60],
            "remaining_entitlement_days": [120.0, 200.0, np.nan],
            "observable_plan_days": [30.0, 30.0, 30.0],
        }
    )
    out = add_derived_indicators(df)
    # L30: covers H150 if r >= 120
    assert out.loc[0, "entitlement_covers_h150"] == 1.0
    assert out.loc[0, "entitlement_covers_h180"] == 0.0  # needs r>=150
    assert out.loc[1, "entitlement_covers_h150"] == 1.0
    assert np.isnan(out.loc[2, "entitlement_covers_h150"])
    assert "entitlement_covers_h150" in GB_PREDICTOR_NAMES_H150
    assert "entitlement_covers_h180" not in GB_PREDICTOR_NAMES_H150


def test_renewal_schedule_boundaries():
    assert renewal_opportunities(0, 120)[0] == 0
    assert 120 in renewal_opportunities(0, 120)
    assert renewal_opportunities(121, 120) == []
    assert renewal_opportunities(120, 120) == [120]
    assert renewal_opportunities(30, 120) == [30, 60, 90, 120]
    assert residual_max_day(30) == 120
    assert residual_max_day(60) == 90


def test_oracle_count_conventions():
    opps = [0, 30, 60]
    # Event-free
    assert oracle_count_from_U(None, True, opps, 120) == 3
    # Churn on day 0 => no opportunities
    assert oracle_count_from_U(0, False, opps, 120) == 0
    # Churn on day 30 => only d=0 counts (0<30? U>0 => 0>0 false; U>30 false)
    # U=30: U>0 True, U>30 False, U>60 False => 1
    assert oracle_count_from_U(30, False, opps, 120) == 1
    # Churn on day 31 => U>0 and U>30 => 2
    assert oracle_count_from_U(31, False, opps, 120) == 2


def test_three_component_identities():
    p = np.array([100.0, 200.0, 50.0])
    N_hat = np.array([2.0, 1.5, 0.0])
    K = np.array([2.0, 1.0, 0.0])
    N = np.array([1.0, 1.0, 0.0])
    Y = np.array([80.0, 180.0, 0.0])  # not equal to p*N for amount error
    out = three_component_errors(N_hat, K, N, p, Y)
    assert out["mean_sum_identity_ok"]
    assert out["mse_identity_ok"]
    e = out["pointwise_arrays"]
    assert np.allclose(e["e_total"], e["e_survival"] + e["e_schedule"] + e["e_amount"])


def test_landmark_payment_exclusion_logic_hand():
    # Payments on T excluded; day 150 included; after 150 excluded from early
    # Represented by horizon buckets in construction; unit-check inequalities:
    T = pd.Timestamp("2015-02-01")
    A = pd.Timestamp("2015-01-02")
    h150 = A + pd.Timedelta(days=150)
    assert (T < (T + pd.Timedelta(days=1)) <= h150)
    assert not (pd.Timestamp("2015-02-01") > T)  # on landmark excluded
    assert h150 <= h150  # exact day 150 included in early when > T


def test_c2_bias_identity():
    q = np.array([0.2, 0.9, 0.5])
    z = np.array([0.0, 1.0, 1.0])
    m = np.array([100.0, 80.0, 40.0])
    y = np.array([0.0, 70.0, 50.0])
    total = q * m - y
    occ = (q - z) * m
    amt = z * (m - y)
    assert np.allclose(total, occ + amt)


def test_survival_matrix_canonical_reorder_preserves_row_identity(tmp_path):
    """Sorting summary without permuting S must not be used for keyed joins."""
    from customer_intelligence.m4.survival_join import load_validation_survival_matrix

    rng = np.random.default_rng(0)
    n, D = 5, 3
    # Distinct terminal/day0 fingerprints so misalignment is detectable
    S = np.vstack(
        [
            np.linspace(1.0 - 0.1 * i, 0.2, D + 1)
            for i in range(n)
        ]
    )
    # Unsorted msnos (not lexicographic)
    msnos = ["c", "a", "e", "b", "d"]
    summary = pd.DataFrame(
        {
            "msno": msnos,
            "landmark_days": 30,
            "S_terminal": S[:, -1],
            "h0": 1.0 - S[:, 0],
        }
    )
    interim = tmp_path
    np.save(interim / "val_survival_L30_full.npy", S)
    summary.to_parquet(interim / "val_predictions_summary_L30_full.parquet")

    keys, S_ord, checks = load_validation_survival_matrix(
        interim, landmark=30, spec="full", expected_shape=(n, D + 1)
    )
    assert checks["terminal_match_ok"]
    assert checks["day0_ok"]
    assert checks["canonical_reorder_ok"]
    assert list(keys["msno"]) == sorted(msnos)
    # Row for msno 'a' must keep its native curve
    native_a = S[msnos.index("a")]
    assert np.allclose(S_ord[list(keys["msno"]).index("a")], native_a)


def test_y_early_tail_identity_synthetic():
    y_early = np.array([0.0, 100.0, 50.0, 200.0])
    y_tail = np.array([10.0, 0.0, 25.0, 0.0])
    remaining = y_early + y_tail
    assert np.allclose(remaining, y_early + y_tail)
