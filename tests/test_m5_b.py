"""Focused M5.B tests — synthetic / development only; no real held-out outcomes."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from customer_intelligence.m0.config import find_repo_root
from customer_intelligence.m4.features import add_derived_indicators
from customer_intelligence.m4.renewal import residual_max_day
from customer_intelligence.m5.config_b import load_m5_b_config
from customer_intelligence.m5.freeze_b import verify_prediction_freeze
from customer_intelligence.m5.heldout_contract import (
    ALLOWED_COLUMNS,
    FORBIDDEN_OUTCOME_COLUMNS,
    assert_no_forbidden_columns,
    assert_only_allowed_columns,
)
from customer_intelligence.m5.heldout_data import stable_replay_sample


ROOT = find_repo_root(Path(__file__).resolve())


def test_forbidden_and_allowed_disjoint():
    assert not (set(ALLOWED_COLUMNS) & set(FORBIDDEN_OUTCOME_COLUMNS))
    assert "remaining_payments_ntd" in FORBIDDEN_OUTCOME_COLUMNS
    assert "effective_churn_event_indicator" in FORBIDDEN_OUTCOME_COLUMNS
    assert "remaining_entitlement_days" in ALLOWED_COLUMNS
    assert "survival_risk_set_eligible" in ALLOWED_COLUMNS
    assert "monetary_label_mature" in ALLOWED_COLUMNS


def test_assert_only_allowed_rejects_outcomes():
    with pytest.raises(RuntimeError, match="Forbidden"):
        assert_no_forbidden_columns(["msno", "remaining_payments_ntd"], context="t")
    with pytest.raises(RuntimeError, match="Unexpected"):
        assert_only_allowed_columns(["msno", "not_a_real_col"], context="t")


def test_landmark_isolation_l30_cannot_use_l60_payments_conceptually():
    """L30 features use days_since_* / cum through L30 only; L60 remaining days differ."""
    # Synthetic: same customer, different remaining entitlement at L30 vs L60
    rows = []
    for L, r in ((30, 0.0), (60, 30.0)):
        rows.append(
            {
                "msno": "c001",
                "landmark_days": L,
                "remaining_entitlement_days": r,
                "observable_plan_days": 30,
                "cum_observed_payment_amount_ntd": 149 if L == 30 else 298,
            }
        )
    df = pd.DataFrame(rows)
    assert df.loc[df.landmark_days == 30, "cum_observed_payment_amount_ntd"].iloc[0] != df.loc[
        df.landmark_days == 60, "cum_observed_payment_amount_ntd"
    ].iloc[0]


def test_inclusive_expire_at_landmark_r_equals_zero():
    df = pd.DataFrame(
        {
            "remaining_entitlement_days": [0.0, 1.0, np.nan],
            "landmark_days": [30, 30, 30],
            "observable_plan_days": [30, 30, 30],
        }
    )
    df = add_derived_indicators(df)
    assert df.loc[0, "expire_equals_landmark"] == 1.0
    assert df.loc[1, "expire_equals_landmark"] == 0.0
    assert np.isnan(df.loc[2, "expire_equals_landmark"])


def test_survival_curve_length_includes_day_zero():
    assert residual_max_day(30) + 1 == 121
    assert residual_max_day(60) + 1 == 91


def test_s2_scenario_probs_sum_to_one():
    from customer_intelligence.m4.scenarios import s2a_weights_from_S, s2b_weights_from_S, verify_s2b_weights

    S = np.linspace(1.0, 0.4, 121)
    p0, p1 = s2a_weights_from_S(S, 120)
    assert abs(p0 + p1 - 1.0) < 1e-12
    pi = s2b_weights_from_S(S, 30)
    assert verify_s2b_weights(pi, S, 30)["ok"]


def test_hybrid_routing_identity_toy():
    d2 = np.array([1.0, 2.0, 3.0, 4.0])
    s2 = np.array([10.0, 20.0])
    in_r = np.array([True, False, True, False])
    hybrid = d2.copy()
    hybrid[in_r] = s2
    assert np.allclose(hybrid[in_r], s2)
    assert np.allclose(hybrid[~in_r], d2[~in_r])


def test_h150_h180_isolation_in_config():
    cfg = load_m5_b_config(repo_root=ROOT)
    assert cfg.raw["held_out"]["horizon_h180"] == 180
    assert cfg.raw["held_out"]["horizon_h150"] == 150
    assert cfg.raw["scope"]["held_out_outcome_access"] is False
    assert cfg.raw["scope"]["performance_evaluation"] is False


def test_stable_replay_sample_independent_of_fake_outcomes():
    df = pd.DataFrame(
        {
            "msno": [f"c{i:03d}" for i in range(100)],
            "landmark_days": 30,
            "fake_outcome": np.arange(100),
        }
    )
    s1 = stable_replay_sample(df, size=10, hash_mod=97)
    df2 = df.copy()
    df2["fake_outcome"] = -df2["fake_outcome"]
    s2 = stable_replay_sample(df2, size=10, hash_mod=97)
    assert list(s1["msno"]) == list(s2["msno"])


def test_overwrite_protection_config_path():
    cfg = load_m5_b_config(repo_root=ROOT)
    assert cfg.path("freeze_lock").name == "FREEZE_COMPLETE.lock"


def test_verify_prediction_freeze_fails_without_freeze():
    # Use a temp empty dir semantics via missing default — if freeze not present, ok=False
    # Only run negative path when freeze not yet created OR when lock missing in a fake root
    fake = ROOT / "artifacts" / "m5" / "_b_test_missing"
    fake.mkdir(parents=True, exist_ok=True)
    result = verify_prediction_freeze(ROOT, artifacts_dir=fake)
    assert result["ok"] is False
    assert any("missing" in i.lower() or "FREEZE" in i for i in result["issues"])


def test_d3_product_and_s2_reconstruction_numeric():
    q = np.array([0.2, 0.8])
    m = np.array([100.0, 200.0])
    assert np.allclose(q * m, np.array([20.0, 160.0]))
    m0, m1 = np.array([10.0, 20.0]), np.array([30.0, 40.0])
    p0, p1 = np.array([0.25, 0.1]), np.array([0.75, 0.9])
    y = p0 * m0 + p1 * m1
    assert np.allclose(y, np.array([0.25 * 10 + 0.75 * 30, 0.1 * 20 + 0.9 * 40]))
