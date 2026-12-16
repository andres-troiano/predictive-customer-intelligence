"""M5.C tests — synthetic data plus outcome-blind checks of frozen M5.B artifacts."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from datetime import date, timedelta
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import pytest

from customer_intelligence.m0.config import find_repo_root
from customer_intelligence.m3b.evaluate import outcome_matrix
from customer_intelligence.m4.bootstrap_e import cross_landmark_d2_bootstrap, paired_delta_rmse_bootstrap
from customer_intelligence.m4.ranking_e import value_capture_at_fraction
from customer_intelligence.m4.scenarios import assign_binary_Z
from customer_intelligence.m4.seeds_e import load_bootstrap_seed_manifest
from customer_intelligence.m5.bootstrap_c import (
    cross_landmark_bootstrap,
    index_batches,
    paired_rmse_bootstrap,
    resolve_seed,
    tail_sensitivity,
)
from customer_intelligence.m5.common_c import FROZEN_MODELS, one_to_one_merge, stable_sample
from customer_intelligence.m5.config_c import M5CConfig, load_m5_c_config
from customer_intelligence.m5.diagnostics_c import _partition_delta, cohorts, l30_vs_l60
from customer_intelligence.m5.evaluate_c import _aligned
from customer_intelligence.m5.outcomes_c import assert_preflight_gate, outcome_reconciliation, payment_windows, plan_price_flags
from customer_intelligence.m5.reconcile_c import classify
from customer_intelligence.m5.spec_c import PRIMARY, build_evaluation_specification

ROOT = find_repo_root(Path(__file__).resolve())
FROZEN_AVAILABLE = (ROOT / "artifacts/m5/b/prediction_freeze_manifest.json").exists()


def _toy(n: int = 2001, seed: int = 0):
    rng = np.random.default_rng(seed)
    y = rng.gamma(0.8, 400.0, size=n)
    y[rng.random(n) < 0.2] = 0.0
    a = np.maximum(y + rng.normal(0, 180, n), 0)
    b = np.maximum(y + rng.normal(0, 200, n), 0)
    return y, a, b


# --- bootstrap procedure -------------------------------------------------------------


@pytest.mark.parametrize("batch", [1, 7, 64, 500])
def test_batched_bootstrap_identical_to_m4_reference(batch):
    y, a, b = _toy(n=1001)
    ref = paired_delta_rmse_bootstrap(y, a, b, n_boot=300, seed=31210593)
    mine, boots = paired_rmse_bootstrap(y, a, b, n_boot=300, seed=31210593, batch_size=batch)
    assert mine["nominal_ci_low"] == ref["ci95_low"]
    assert mine["nominal_ci_high"] == ref["ci95_high"]
    assert mine["bootstrap_se"] == ref["bootstrap_se"]
    assert mine["point"] == pytest.approx(ref["delta_rmse_point"], abs=1e-12)
    assert len(boots) == 300


def test_index_batches_consume_identical_stream_odd_n():
    n = 80799
    rng = np.random.default_rng(5)
    seq = np.stack([rng.integers(0, n, size=n) for _ in range(9)])
    bat = np.concatenate(list(index_batches(n, n_boot=9, seed=5, batch_size=4)))
    assert np.array_equal(seq, bat)


def test_bonferroni_construction_from_config():
    cfg = load_m5_c_config(repo_root=ROOT)
    b = cfg.raw["bootstrap"]
    k, alpha = b["bonferroni_k"], b["family_alpha"]
    assert k == 9 and alpha == 0.05
    assert b["bonferroni_ci"][0] == pytest.approx(alpha / (2 * k), abs=1e-15)
    assert b["bonferroni_ci"][1] == pytest.approx(1 - alpha / (2 * k), abs=1e-15)
    y, a, bb = _toy()
    s, boots = paired_rmse_bootstrap(y, a, bb, n_boot=2000, seed=1, nominal_q=tuple(b["nominal_ci"]), bonferroni_q=tuple(b["bonferroni_ci"]))
    lo, hi = np.quantile(boots, b["bonferroni_ci"])
    assert s["bonferroni_ci_low"] == lo and s["bonferroni_ci_high"] == hi
    assert s["bonferroni_ci_low"] <= s["nominal_ci_low"] <= s["nominal_ci_high"] <= s["bonferroni_ci_high"]
    assert s["n_boot"] == 2000 and s["n_invalid_replicates"] == 0


def test_rmse_contrast_orientation_and_delta_method():
    y, a, b = _toy(n=20000)
    s, _ = paired_rmse_bootstrap(y, a, b, n_boot=500, seed=3)
    rmse = lambda p: float(np.sqrt(np.mean((p - y) ** 2)))  # noqa: E731
    assert s["point"] == pytest.approx(rmse(a) - rmse(b), abs=1e-12)
    assert s["point"] < 0  # A has smaller noise
    assert 0.85 < s["se_ratio_boot_over_delta_method"] < 1.15


def test_tail_sensitivity_flags_near_boundary():
    boots = np.concatenate([np.full(28, 0.5), np.full(9972, -1.0)])
    t = tail_sensitivity(boots, point=-1.0, q_low=0.05 / 18, mc_mult=2.0)
    assert t["n_replicates_opposite_side_of_zero"] == 28 and t["tail_sensitive"]
    t2 = tail_sensitivity(np.full(10000, -1.0), point=-1.0, q_low=0.05 / 18, mc_mult=2.0)
    assert not t2["tail_sensitive"]


def test_cross_landmark_pairing_matches_m4_reference_and_skill():
    rng = np.random.default_rng(2)
    n = 3001
    y30 = rng.gamma(0.8, 400, n)
    y60 = np.maximum(y30 - rng.gamma(0.5, 100, n), 0)
    p30 = y30 + rng.normal(0, 250, n)
    p60 = y60 + rng.normal(0, 160, n)
    b30 = np.full(n, 410.0)
    b60 = np.full(n, 327.0)
    bm30 = float(np.mean((b30 - y30) ** 2))
    bm60 = float(np.mean((b60 - y60) ** 2))
    ref = cross_landmark_d2_bootstrap(y30, p30, y60, p60, baseline_mse_30=bm30, baseline_mse_60=bm60, n_boot=200, seed=30307008)
    mine, boots = cross_landmark_bootstrap(y30, p30, b30, y60, p60, b60, n_boot=200, seed=30307008, batch_size=33)
    st = mine["statistics"]
    assert st["delta_rmse_L60_minus_L30"]["nominal_ci_low"] == pytest.approx(ref["delta_rmse_L60_minus_L30"]["ci95_low"], abs=1e-9)
    assert st["mse_reduction"]["bootstrap_se"] == pytest.approx(ref["mse_reduction"]["bootstrap_se"], rel=1e-9)
    assert st["skill_change_fixed_baseline"]["nominal_ci_high"] == pytest.approx(ref["skill_change"]["ci95_high"], abs=1e-9)
    m30, m60 = np.mean((p30 - y30) ** 2), np.mean((p60 - y60) ** 2)
    assert st["mse_reduction"]["point"] == pytest.approx(1 - m60 / m30)
    assert st["skill_change"]["point"] == pytest.approx((1 - m60 / bm60) - (1 - m30 / bm30))
    assert set(boots) >= {"delta_rmse_L60_minus_L30", "mse_reduction", "skill_change"}


def test_portable_seeds_and_no_python_hash():
    man = load_bootstrap_seed_manifest(ROOT / "configs/m4_bootstrap_seeds.json")
    cfg = load_m5_c_config(repo_root=ROOT)
    recorded = man["m5"]["seeds_by_label"]
    assert [p["label"] for p in PRIMARY] == list(recorded.keys())
    for p in PRIMARY:
        assert resolve_seed(p["label"], family="primary", cfg_bootstrap=cfg.raw["bootstrap"], manifest_path=ROOT / "configs/m4_bootstrap_seeds.json")["seed"] == recorded[p["label"]]
    with pytest.raises(KeyError):
        resolve_seed("not a primary", family="primary", cfg_bootstrap=cfg.raw["bootstrap"], manifest_path=ROOT / "configs/m4_bootstrap_seeds.json")
    code = (
        "from customer_intelligence.m5.bootstrap_c import resolve_seed;"
        "import json;cfg=json.load(open('configs/m5_c.json'));"
        "print(resolve_seed('L30: D1 vs B0 on F', family='secondary', cfg_bootstrap=cfg['bootstrap'])['seed'])"
    )
    outs = set()
    for hs in ("1", "2"):
        env = dict(os.environ, PYTHONHASHSEED=hs, PYTHONPATH=str(ROOT / "src"))
        outs.add(subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=env, capture_output=True, text=True, check=True).stdout.strip())
    assert len(outs) == 1


def test_stable_sample_is_order_independent():
    df = pd.DataFrame({"msno": [f"c{i:04d}" for i in range(500)], "x": range(500)})
    a = stable_sample(df, size=20, salt="s")
    b = stable_sample(df.sample(frac=1.0, random_state=3), size=20, salt="s")
    assert a["msno"].tolist() == b["msno"].tolist()


# --- joins / alignment ---------------------------------------------------------------


def test_one_to_one_merge_ignores_row_order_and_fails_loudly():
    left = pd.DataFrame({"msno": ["a", "b", "c"], "landmark_days": [30] * 3, "p": [1.0, 2.0, 3.0]})
    right = pd.DataFrame({"msno": ["c", "a", "b"], "landmark_days": [30] * 3, "y": [30.0, 10.0, 20.0]})
    m = one_to_one_merge(left, right, on=["msno", "landmark_days"], context="t")
    assert m.set_index("msno").loc["a", "y"] == 10.0 and m.set_index("msno").loc["c", "p"] == 3.0
    with pytest.raises(RuntimeError, match="duplicate"):
        one_to_one_merge(left, pd.concat([right, right.iloc[:1]]), on=["msno", "landmark_days"], context="t")
    with pytest.raises(RuntimeError, match="key sets differ"):
        one_to_one_merge(left, right.iloc[:2], on=["msno", "landmark_days"], context="t")


def test_aligned_predictions_by_key_not_position():
    pred = pd.DataFrame({"msno": ["b", "a"], "landmark_days": [60, 60], "prediction_scored": [2.0, 1.0], "prediction_raw": [2.0, 1.0]})
    out = _aligned(pred, pd.Series(["a", "b"]), ["prediction_scored"], landmark=60)
    assert out["prediction_scored"].tolist() == [1.0, 2.0]
    with pytest.raises(RuntimeError):
        _aligned(pred, pd.Series(["a", "z"]), ["prediction_scored"], landmark=60)
    with pytest.raises(RuntimeError):
        _aligned(pred, pd.Series(["a", "b"]), ["prediction_scored"], landmark=30)


# --- gate / freeze -------------------------------------------------------------------


def test_preflight_gate_refuses_outcome_access_without_record(tmp_path):
    cfg = M5CConfig(repo_root=tmp_path, raw={"paths": {"artifacts_dir": "a", "eval_spec": "a/spec.json", "m5_b_manifest": "m.json"}, "owner_expected_manifest_sha256": "0" * 64})
    with pytest.raises(RuntimeError, match="PREFLIGHT_COMPLETE"):
        assert_preflight_gate(cfg)
    (tmp_path / "a").mkdir()
    (tmp_path / "a" / "spec.json").write_text("{}")
    (tmp_path / "a" / "PREFLIGHT_COMPLETE.json").write_text(json.dumps({"preflight_complete": True, "evaluation_specification_sha256": "bad"}))
    with pytest.raises(RuntimeError, match="specification changed"):
        assert_preflight_gate(cfg)


@pytest.mark.skipif(not FROZEN_AVAILABLE, reason="M5.B freeze artifacts not present")
def test_freeze_verification_and_external_digest():
    from customer_intelligence.m5.freeze_b import verify_prediction_freeze
    from customer_intelligence.m5.preflight_c import rehash_manifest_files, verify_manifest_digest

    cfg = load_m5_c_config(repo_root=ROOT)
    d = verify_manifest_digest(cfg)
    assert d["matches_owner_expected"] and d["lock_file_contains_digest"]
    assert verify_prediction_freeze(ROOT)["ok"]
    assert rehash_manifest_files(cfg)["ok"]


@pytest.mark.skipif(not FROZEN_AVAILABLE, reason="M5.B freeze artifacts not present")
def test_population_and_horizon_reconciliation_from_frozen_files():
    from customer_intelligence.m5.preflight_c import load_frozen, reconcile_populations

    cfg = load_m5_c_config(repo_root=ROOT)
    frozen = {L: {m: load_frozen(cfg, L, m) for m in FROZEN_MODELS} for L in (30, 60)}
    pops = reconcile_populations(cfg, frozen)
    assert pops["ok"], pops["issues"]
    assert pops["identical_F_across_landmarks"]["identical"]
    for L in (30, 60):
        for m, (_, _, horizon) in FROZEN_MODELS.items():
            assert (frozen[L][m]["horizon"] == horizon).all()


@pytest.mark.skipif(not (ROOT / "artifacts/m5/c/freeze_verification_after_evaluation.json").exists(), reason="M5.C evaluation not yet run")
def test_freeze_immutable_after_evaluation():
    rec = json.loads((ROOT / "artifacts/m5/c/freeze_verification_after_evaluation.json").read_text())
    assert rec["all_frozen_files_unchanged"] and rec["matches_owner_expected"] and rec["verify_prediction_freeze_ok"]


# --- outcome windows / identities ----------------------------------------------------


def _payments_db(tmp_path: Path, rows: list[tuple]) -> M5CConfig:
    db = tmp_path / "m1a.duckdb"
    con = duckdb.connect(str(db))
    con.execute("CREATE SCHEMA main_intermediate")
    con.execute(
        "CREATE TABLE main_intermediate.int_payment_events (msno VARCHAR, transaction_date DATE, actual_amount_paid INTEGER, payment_plan_days INTEGER, plan_list_price INTEGER)"
    )
    con.executemany("INSERT INTO main_intermediate.int_payment_events VALUES (?, ?, ?, ?, ?)", rows)
    con.close()
    return M5CConfig(repo_root=tmp_path, raw={"paths": {"m1a_duckdb": "m1a.duckdb"}, "resources": {}})


def test_plan_price_window_is_T_to_A_plus_180_null_safe(tmp_path):
    A = date(2016, 7, 1)
    T = A + timedelta(days=30)
    rows = [
        ("a", T, 149, 30, 149),                        # at T: excluded
        ("a", A + timedelta(days=181), 99, 90, 99),    # after A+180: excluded
        ("b", A + timedelta(days=180), 99, 90, 129),   # at A+180: included; plan/price change, longer
        ("c", A + timedelta(days=60), 149, None, None),  # null-safe: no change
    ]
    cfg = _payments_db(tmp_path, rows)
    frame = pd.DataFrame({"msno": ["a", "b", "c"], "landmark_days": [30] * 3, "landmark_date": [T] * 3, "acquisition_date": [A] * 3,
                          "observable_plan_days": [30, 30, 30], "observable_plan_list_price": [149, 149, 149]})
    f = plan_price_flags(cfg, frame, 30).set_index("msno")
    assert not f.loc["a", "plan_chg"] and not f.loc["a", "price_chg"] and f.loc["a", "n_future_payments"] == 0
    assert f.loc["b", "plan_chg"] and f.loc["b", "price_chg"] and f.loc["b", "longer_plan"]
    assert not f.loc["c", "plan_chg"] and not f.loc["c", "price_chg"] and f.loc["c", "n_future_payments"] == 1


def test_payment_windows_and_monetary_identities(tmp_path):
    A = date(2016, 8, 1)
    rows = [("a", A, 149, 30, 149), ("a", A + timedelta(days=30), 149, 30, 149), ("a", A + timedelta(days=45), 149, 30, 149),
            ("a", A + timedelta(days=150), 149, 30, 149), ("a", A + timedelta(days=151), 149, 30, 149), ("a", A + timedelta(days=180), 149, 30, 149)]
    cfg = _payments_db(tmp_path, rows)
    cust = pd.DataFrame({"msno": ["a", "b"], "acquisition_date": [A, A]})
    w = payment_windows(cfg, cust).set_index("msno")
    assert w.loc["a", "p180"] == 6 * 149 and w.loc["a", "obs_l30"] == 2 * 149 and w.loc["a", "rem180_l30"] == 4 * 149
    assert w.loc["a", "rem150_l30"] == 2 * 149 and w.loc["a", "tail_150_180"] == 2 * 149
    assert w.loc["a", "between_l30_l60"] == 149 and w.loc["a", "rem180_l60"] == 3 * 149
    assert w.loc["b", "p180"] == 0
    df = pd.DataFrame({
        "msno": ["a", "a", "b", "b"], "landmark_days": [30, 60, 30, 60], "monetary_label_mature": [True] * 4,
        "remaining_payments_ntd": [4 * 149, 3 * 149, 0, 0], "observed_payments_ntd": [2 * 149, 3 * 149, 0, 0],
        "total_h180_payments_ntd": [6 * 149, 6 * 149, 0, 0], "monetary_reconciliation_ok": [True] * 4,
        "target_observed_remaining_disjoint": [True] * 4, "acquisition_date": [A] * 4,
    })
    rec = outcome_reconciliation(df, w.reset_index(), {"30": {"F": 2}, "60": {"F": 2}})
    assert rec["ok"], rec["issues"]
    assert rec["cross_landmark_identity"]["remaining_L30_eq_between_plus_remaining_L60_max_abs"] == 0.0
    bad = df.copy()
    bad.loc[0, "remaining_payments_ntd"] = 1
    assert not outcome_reconciliation(bad, w.reset_index(), {"30": {"F": 2}, "60": {"F": 2}})["ok"]


def test_survival_day_zero_and_terminal_scenario():
    D = 120
    cust = pd.DataFrame({"outcome_usable": [True, True, True], "event_indicator": [1, 0, 1], "residual_duration_days": [0, D, D]})
    Y = outcome_matrix(cust, D)
    assert Y.shape == (3, D + 1)
    assert Y[0, 0] == 0.0  # event on landmark day -> not surviving beyond day 0
    assert Y[1].min() == 1.0  # event-free through H150
    assert Y[2, D] == 0.0 and Y[2, D - 1] == 1.0  # event on day D
    z = [assign_binary_Z(e, u, D) for e, u in zip(cust["event_indicator"], cust["residual_duration_days"])]
    assert np.array_equal(Y[:, D], np.array(z, float))


# --- diagnostics -----------------------------------------------------------------------


def test_partition_delta_additivity_and_orientation():
    y, a, b = _toy(n=500)
    m = np.arange(500) % 3
    parts = {"x": m == 0, "y": m == 1, "z": m == 2}
    out = _partition_delta(y, a, b, parts)
    assert abs(out["additivity_residual"]) < 1e-6
    assert out["Delta_SSE_total"] == pytest.approx(np.sum((a - y) ** 2) - np.sum((b - y) ** 2))


def test_s2a_decomposition_identity_synthetic():
    from customer_intelligence.m4.s2_decomp import s2a_probability_decomposition

    rng = np.random.default_rng(4)
    n = 4000
    z = (rng.random(n) < 0.7).astype(float)
    m0 = rng.gamma(1, 50, n)
    m1 = m0 + rng.gamma(1, 300, n)
    y = m0 + z * (m1 - m0) + rng.normal(0, 50, n)
    s_f = np.clip(z * 0.8 + 0.1 + rng.normal(0, 0.05, n), 0, 1)
    s_t = np.clip(np.full(n, 0.7) + rng.normal(0, 0.05, n), 0, 1)
    d = s2a_probability_decomposition(y, z, m0, m1, {"Full": s_f, "Temporal": s_t})
    ft = d["full_minus_temporal"]
    assert ft["identity_ok"] and abs(ft["mse_diff"] - ft["sum_terms"]) < 1e-6


def test_fractional_ranking_ties():
    y = np.array([10.0, 0.0, 5.0, 5.0])
    pred = np.array([1.0, 1.0, 1.0, 1.0])
    c = value_capture_at_fraction(y, pred, fraction=0.5, ids=np.array(["a", "b", "c", "d"]))
    assert c["capture"] == pytest.approx(0.5)  # all tied: budget spread equally, outcome-independent


def _frames_synthetic():
    rng = np.random.default_rng(9)
    n = 900
    msno = [f"c{i:04d}" for i in range(n)]
    months = np.array(["2016-07", "2016-08", "2016-09"])[np.arange(n) % 3]
    y30 = rng.gamma(0.8, 400, n)
    between = np.minimum(y30, rng.gamma(0.5, 80, n))
    y60 = y30 - between
    fr = {}
    for L, y in ((30, y30), (60, y60)):
        F = pd.DataFrame({"msno": msno, "y": y, "acq_month": months, "observed_payments_ntd": np.full(n, 149.0), "between_l30_l60": between})
        for m, noise in (("B0", None), ("D1", 260), ("D2", 220), ("D3", 210), ("Hybrid-S2a", 230), ("Hybrid-S2b", 230)):
            F[f"pred::{m}"] = np.full(n, y.mean() * 1.02) if noise is None else np.maximum(y + rng.normal(0, noise, n), 0)
        fr[L] = {"F": F}
    return fr


def test_cohort_aggregation_and_cancellation():
    fr = _frames_synthetic()
    for L in fr:
        fr[L]["R"] = fr[L]["F"].assign(**{f"pred::{m}": fr[L]["F"]["pred::D2"] for m in ("B0-R", "D2-R", "S2a-Full", "S2a-Temporal", "S2b-Full")})
        fr[L]["S"] = fr[L]["F"].assign(y150=fr[L]["F"]["y"], **{f"pred::{m}": fr[L]["F"]["pred::D2"] for m in ("B0-150", "D2-150", "S1-Full", "S1-Temporal")})
    out = cohorts(fr, ["2016-07", "2016-08", "2016-09"])
    m = out["30"]["F"]["models"]["D2"]
    F = fr[30]["F"]
    assert sum(c["n"] for c in m["cohorts"]) == len(F)
    assert m["aggregate_signed_error"] == pytest.approx(float((F["pred::D2"] - F["y"]).sum()))
    assert m["sum_abs_cohort_signed_error"] >= abs(m["aggregate_signed_error"]) - 1e-9
    assert out["30"]["F"]["unexpected_months"] == []


def test_l30_vs_l60_relative_reduction_and_skill_change():
    fr = _frames_synthetic()
    out = l30_vs_l60(fr)
    d2 = out["models"]["D2"]
    assert d2["relative_mse_reduction"] == pytest.approx(1 - d2["mse_L60"] / d2["mse_L30"])
    assert d2["skill_change"] == pytest.approx(d2["skill_L60"] - d2["skill_L30"])
    assert abs(d2["log_decomposition"]["residual"]) < 1e-12
    assert out["target_scale"]["identity_max_abs"] < 1e-9


# --- reconciliation rules ----------------------------------------------------------------


def test_validation_reconciliation_classification():
    ho = {"point": -2.0, "nominal_ci_excludes_zero": True, "bonferroni_ci_excludes_zero": True}
    assert classify(-3.0, ho, ratio=0.5, has_bonferroni=True)["classification"] == "supported_after_multiplicity"
    ho2 = {"point": -0.5, "nominal_ci_excludes_zero": True, "bonferroni_ci_excludes_zero": False}
    c = classify(-3.0, ho2, ratio=0.5, has_bonferroni=True)
    assert c["classification"] == "directionally_consistent_nominal_only" and c["materially_smaller"]
    assert classify(-3.0, {"point": -0.1, "nominal_ci_excludes_zero": False}, ratio=0.5, has_bonferroni=False)["classification"] == "directionally_consistent_inconclusive"
    assert classify(0.25, {"point": -0.4, "nominal_ci_excludes_zero": True}, ratio=0.5, has_bonferroni=False)["classification"] == "directional_reversal"
    assert classify(0.25, {"point": -0.4, "nominal_ci_excludes_zero": False}, ratio=0.5, has_bonferroni=False)["classification"] == "inconclusive_opposite_sign_point"


@pytest.mark.skipif(not FROZEN_AVAILABLE, reason="M5.B freeze artifacts not present")
def test_evaluation_spec_contains_nine_primary_with_recorded_seeds():
    cfg = load_m5_c_config(repo_root=ROOT)
    fake_pre = {"ok": True, "manifest_digest": {"observed_sha256": cfg.raw["owner_expected_manifest_sha256"], "matches_owner_expected": True}}
    spec = build_evaluation_specification(cfg, fake_pre)
    ids = [p["id"] for p in spec["primary_comparisons"]]
    assert ids == [f"P{i}" for i in range(1, 10)]
    assert all(p["seed_source"].endswith("m5.seeds_by_label") for p in spec["primary_comparisons"])
    assert spec["bootstrap"]["n_replicates"] == 10000 and not spec["bootstrap"]["adaptive_replicates"]
    assert spec["bootstrap"]["bonferroni_interval"]["k"] == 9
    fams = {c["family"] for c in spec["non_primary_comparisons"]}
    assert fams == {"secondary", "supplementary_h150", "exploratory", "survival"}
    assert len({c["seed"] for c in spec["non_primary_comparisons"]}) == len(spec["non_primary_comparisons"])
