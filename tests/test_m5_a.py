"""Focused tests for M5.A protocol verification and frozen refit helpers."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from customer_intelligence.m0.config import find_repo_root
from customer_intelligence.m4.features import add_derived_indicators
from customer_intelligence.m5.config import load_m5_a_config
from customer_intelligence.m5.protocol import verify_protocol
from customer_intelligence.m5.refit_frozen import fit_gb_frozen, fit_ridge_frozen, fit_twopart_frozen


ROOT = find_repo_root(Path(__file__).resolve())


def _toy(n: int = 60, landmark: int = 30, seed: int = 1) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    r = rng.integers(0, 80, size=n).astype(float)
    r[::8] = np.nan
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
    # Ensure some positives for D3
    df.loc[df.index[: max(5, n // 3)], "remaining_payments_ntd"] = 0.0
    df["total_h180_payments_ntd"] = df["observed_payments_ntd"] + df["remaining_payments_ntd"]
    return add_derived_indicators(df)


def test_m5_a_config_scope_forbids_held_out():
    cfg = load_m5_a_config(repo_root=ROOT)
    assert cfg.raw["scope"]["held_out_inspection"] is False
    assert cfg.raw["scope"]["held_out_prediction_generation"] is False
    assert cfg.raw["scope"]["held_out_evaluation"] is False
    assert "held_out" in cfg.raw["excluded_partitions"]


def test_m5_a_expected_pooled_counts_match_protocol_table():
    cfg = load_m5_a_config(repo_root=ROOT)
    assert cfg.raw["expected_pooled_counts"]["30"] == {"F": 115339, "R": 113183, "S": 85452}
    assert cfg.raw["expected_pooled_counts"]["60"] == {"F": 115339, "R": 98232, "S": 68319}


def test_m5_a_preserves_explicit_zero_l2():
    cfg = load_m5_a_config(repo_root=ROOT)
    # L30 D2 selected l2=0.0 must remain exactly 0.0
    assert cfg.selected("D2", 30)["l2_regularization"] == 0.0
    assert cfg.selected("D2_R", 60)["l2_regularization"] == 0.0
    assert cfg.selected("S2b", 30)["l2_regularization"] == 0.0
    assert cfg.selected("D2_150", 60)["l2_regularization"] == 0.0


def test_ridge_alpha_refit_scaling_matches_expected_full_population():
    cfg = load_m5_a_config(repo_root=ROOT)
    for L, n, exp in ((30, 115339, 115339.0), (60, 115339, 0.115339)):
        lam = float(cfg.selected("D1", L)["lambda"])
        alpha = n * lam
        assert abs(alpha - float(cfg.selected("D1", L)["expected_alpha_refit"])) < 1e-12
        assert abs(alpha - exp) < 1e-12


def test_fit_ridge_frozen_uses_n_times_lambda():
    df = _toy(80, landmark=30)
    out = fit_ridge_frozen(df, lam=1.0, solver="svd")
    assert out["n_fit"] == 80
    assert abs(out["alpha"] - 80.0) < 1e-12
    assert out["coef_finite"]


def test_fit_gb_frozen_keeps_zero_l2():
    df = _toy(80, landmark=30)
    cfg = {
        "max_iter": 10,
        "max_leaf_nodes": 7,
        "min_samples_leaf": 5,
        "l2_regularization": 0.0,
        "learning_rate": 0.05,
        "max_bins": 255,
        "early_stopping": False,
        "random_state": 20251216,
    }
    out = fit_gb_frozen(df, cfg=cfg)
    assert out["config"]["l2_regularization"] == 0.0
    assert out["model"].l2_regularization == 0.0


def test_fit_twopart_frozen_positive_only_training():
    df = _toy(100, landmark=30)
    cfg = {
        "max_iter": 10,
        "max_leaf_nodes": 7,
        "min_samples_leaf": 5,
        "l2_regularization": 10.0,
        "learning_rate": 0.05,
        "max_bins": 255,
        "early_stopping": False,
        "random_state": 20251216,
    }
    out = fit_twopart_frozen(df, cfg=cfg)
    n_pos = int((df["remaining_payments_ntd"] > 0).sum())
    assert out["n_positive"] == n_pos
    assert out["train_mean_decomp_ok"]


def test_protocol_verification_against_freeze_artifacts():
    cfg = load_m5_a_config(repo_root=ROOT)
    # Skip if development selected artifacts are absent (CI without data)
    required = [
        cfg.path("m4_freeze"),
        cfg.path("selected_c1"),
        cfg.path("selected_d3"),
        cfg.path("selected_d2"),
        cfg.path("selected_d2150"),
        cfg.path("m3_corrected_primary_results"),
    ]
    if not all(p.exists() for p in required):
        pytest.skip("M4/M3 selected artifacts not present")
    result = verify_protocol(cfg)
    assert result["ok"] is True
    assert result["stop_before_fit"] is False
    assert not result["ambiguities"]
    assert not result["issues"]


def test_m5_a_paths_isolated_from_m3_m4():
    cfg = load_m5_a_config(repo_root=ROOT)
    assert "m5/a" in str(cfg.interim_dir)
    assert "m5/a" in str(cfg.artifacts_dir)
    assert "m3_corrected" not in str(cfg.interim_dir)
    assert "m4/" not in str(cfg.interim_dir).replace("m5/a", "")


def test_resolved_selected_matches_authoritative_artifacts():
    cfg = load_m5_a_config(repo_root=ROOT)
    paths = [
        cfg.path("selected_c1"),
        cfg.path("selected_d3"),
        cfg.path("selected_d2"),
        cfg.path("selected_d2150"),
    ]
    if not all(p.exists() for p in paths):
        pytest.skip("selected artifacts missing")
    c1 = json.loads(cfg.path("selected_c1").read_text())
    assert c1["30"]["D2"]["l2_regularization"] == cfg.selected("D2", 30)["l2_regularization"]
    assert c1["60"]["D1"]["lambda"] == cfg.selected("D1", 60)["lambda"]
    d2 = json.loads(cfg.path("selected_d2").read_text())
    assert d2["S2b_L30"]["max_leaf_nodes"] == cfg.selected("S2b", 30)["max_leaf_nodes"]
    assert d2["D2R_L60"]["l2_regularization"] == 0.0
