"""Reproducibility tests: canonical independence from historical M3.B artifacts."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from customer_intelligence.m3_corrected.config import M3CorrectedConfig
from customer_intelligence.m3_corrected.historical_compare import (
    HistoricalArtifactsMissing,
    require_historical_paths,
    run_historical_comparison,
)
from customer_intelligence.m3_corrected.optimize import check_acceptance, fit_candidate_lbfgs
from customer_intelligence.m3_corrected.ordering import (
    ORDERING_CONVENTION,
    prepare_training_customers,
    sort_customers_canonical,
)
from customer_intelligence.m3_corrected.pipeline import run_m3_corrected
from customer_intelligence.m3_corrected.design_reduce import reduce_design
from scipy import sparse


FEATURE_COLS = {
    "remaining_entitlement_days": 0.0,
    "observable_plan_days": 30,
    "observable_plan_list_price": 149.0,
    "observable_is_auto_renew": 1.0,
    "observable_plan_ambiguous": False,
    "cum_observed_payment_amount_ntd": 149.0,
    "n_observed_payments": 1,
    "n_observed_transactions": 1,
    "last_eligible_payment_amount_ntd": 149.0,
    "mean_eligible_payment_amount_ntd": 149.0,
    "days_since_last_payment": 0,
    "days_since_last_transaction": 0,
    "n_cancel_events_observed": 0,
    "n_renewal_like_events_observed": 0,
    "had_observable_plan_change": False,
    "registration_to_acquisition_days": 0,
}


def _customer_row(msno: str, partition: str, landmark: int, **overrides) -> dict:
    row = {
        "msno": msno,
        "temporal_partition": partition,
        "landmark_days": landmark,
        "survival_risk_set_eligible": True,
        "outcome_usable": True,
        "event_indicator": 0,
        "residual_duration_days": 5,
        "acquisition_date": "2015-02-01" if partition == "initial_train" else "2015-11-15",
        **FEATURE_COLS,
    }
    row.update(overrides)
    return row


def _write_km(path: Path, residual_max: int) -> None:
    curve = [
        {"residual_day": d, "survival_gt_d": float(max(0.2, 1.0 - 0.05 * d))}
        for d in range(residual_max + 1)
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps({"landmark_days": 30, "curve": curve}), encoding="utf-8"
    )


def _build_synthetic_workspace(tmp_path: Path, *, with_historical: bool) -> M3CorrectedConfig:
    """Isolated filesystem with only canonical prerequisites (+ optional fake history)."""
    rng = np.random.default_rng(20251215)
    residual_max = 5
    landmark = 30

    # Deliberately unsorted msnos to prove canonical sort is applied.
    train_ids = [f"t{i:02d}" for i in [3, 1, 8, 2, 7, 4, 9, 0, 5, 6, 11, 10]]
    val_ids = [f"v{i:02d}" for i in [4, 0, 7, 1, 6, 2, 5, 3, 8, 9]]
    held_ids = [f"h{i:02d}" for i in range(3)]

    rows = []
    for i, msno in enumerate(train_ids):
        rows.append(
            _customer_row(
                msno,
                "initial_train",
                landmark,
                event_indicator=int(i % 3 == 0),
                residual_duration_days=int(rng.integers(0, residual_max + 1)),
                remaining_entitlement_days=float(rng.integers(0, residual_max + 3)),
                observable_plan_days=int(rng.choice([30, 31])),
                cum_observed_payment_amount_ntd=float(100 + 10 * i),
            )
        )
    for i, msno in enumerate(val_ids):
        rows.append(
            _customer_row(
                msno,
                "validation",
                landmark,
                event_indicator=int(i % 4 == 0),
                residual_duration_days=int(rng.integers(0, residual_max + 1)),
                remaining_entitlement_days=float(rng.integers(0, residual_max + 3)),
                observable_plan_days=30,
                structured_placeholder=True,
            )
        )
    for msno in held_ids:
        rows.append(
            _customer_row(
                msno,
                "held_out",
                landmark,
                event_indicator=1,
                residual_duration_days=0,
            )
        )

    customers = pd.DataFrame(rows)
    m3a_dir = tmp_path / "data" / "interim" / "m3a"
    m1c_dir = tmp_path / "data" / "interim" / "m1c"
    art_m3a = tmp_path / "artifacts" / "m3a"
    art_corr = tmp_path / "artifacts" / "m3_corrected"
    interim_corr = tmp_path / "data" / "interim" / "m3_corrected"
    for d in (m3a_dir, m1c_dir, art_m3a, art_corr, interim_corr):
        d.mkdir(parents=True, exist_ok=True)

    customers.to_parquet(m3a_dir / "survival_customers.parquet", index=False)
    _write_km(art_m3a / "km_daily_L30.json", residual_max)

    landmarks = customers.loc[
        (customers["temporal_partition"] == "validation")
        & (customers["landmark_days"] == landmark)
    ][["msno"]].copy()
    landmarks["temporal_partition"] = "validation"
    landmarks["landmark_days"] = landmark
    landmarks["survival_risk_set_eligible"] = True
    landmarks["structured_comparator_eligible"] = True
    landmarks.to_parquet(m1c_dir / "landmarks_part_0.parquet", index=False)

    raw = {
        "paths": {
            "m3a_customers": "data/interim/m3a/survival_customers.parquet",
            "m3a_km_pattern": "artifacts/m3a/km_daily_L{landmark}.json",
            "m3a_validation_eval": "artifacts/m3a/validation_evaluation.json",
            "m3b_interim_dir": "data/interim/m3b",
            "m3b_artifacts_dir": "artifacts/m3b",
            "m3b_primary_results": "artifacts/m3b/primary_results.json",
            "m1c_landmarks_glob": "data/interim/m1c/landmarks_part_*.parquet",
            "numerical_review_dir": "artifacts/m3_numerical_review",
            "artifacts_dir": "artifacts/m3_corrected",
            "figures_dir": "artifacts/m3_corrected/figures",
            "interim_dir": "data/interim/m3_corrected",
            "private_artifacts_dir": "artifacts/m3_corrected/private",
        },
        "analysis": {
            "grace_period_days": 30,
            "survival_horizon_days": 150,
            "landmarks": {"30": {"residual_max_day": residual_max}},
            "partitions": {
                "initial_train": {"observation_cutoff": "2015-11-01"},
                "validation": {"observation_cutoff": "2016-07-01"},
            },
            "held_out_partition": "held_out",
            "regularization_C": [0.1, 1.0],
            "random_seed": 20251215,
            "validation_batch_customers": 50,
            "evaluation_residual_days": {"30": [0, 2, 5]},
            "calibration_checkpoints": {
                "30": {
                    "residual_day_0": 0,
                    "H90": 2,
                    "H120": 4,
                    "H150": 5,
                }
            },
            "n_calibration_bins": 5,
            "targeting_fractions": [0.2, 0.5],
            "bootstrap_replicates": 20,
            "bootstrap_seed": 20251215,
            "min_subgroup_n": 1,
            "min_subgroup_events": 0,
            "min_subgroup_nonevents": 0,
            "optimizer": {
                "method": "L-BFGS-B",
                "maxiter": 80,
                "gtol": 1e-6,
                "ftol": 1e-12,
                "batch_rows": 10000,
                "drop_all_ones_r_known": True,
                "drop_all_zero_columns": True,
                "warm_start_ascending_C": True,
            },
            "acceptance": {
                "max_abs_intercept_grad_over_events": 0.05,
                "max_feature_grad_inf_norm": 0.5,
                "max_abs_r_known_coef": 1e-3,
                "require_finite": True,
                "objective_not_worse_than_prior_rel": 1e-6,
            },
            "structural_zero_hazard": False,
        },
        "predictors": {
            "full_additional": [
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
            "categorical": ["observable_plan_days"],
            "boolean": ["observable_plan_ambiguous", "had_observable_plan_change"],
            "numeric": [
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
        },
    }
    cfg_path = tmp_path / "configs" / "m3_corrected.json"
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    cfg_path.write_text(json.dumps(raw), encoding="utf-8")

    if with_historical:
        m3b_i = tmp_path / "data" / "interim" / "m3b"
        m3b_a = tmp_path / "artifacts" / "m3b"
        m3b_i.mkdir(parents=True, exist_ok=True)
        m3b_a.mkdir(parents=True, exist_ok=True)
        # Historical encounter order reversed relative to canonical sort.
        hist_order = sorted(val_ids, reverse=True)
        n = len(hist_order)
        grid = residual_max + 1
        for spec in ("temporal", "full"):
            S = np.linspace(0.9, 0.5, n * grid, dtype=np.float64).reshape(n, grid)
            np.save(m3b_i / f"val_survival_L{landmark}_{spec}.npy", S)
            pd.DataFrame(
                {
                    "msno": hist_order,
                    "landmark_days": landmark,
                    "S_terminal": S[:, -1],
                    "h0": S[:, 0],
                }
            ).to_parquet(
                m3b_i / f"val_predictions_summary_L{landmark}_{spec}.parquet",
                index=False,
            )
            # Poisonous warm-start object: would bias results if canonical loaded it.
            clf = LogisticRegression()
            clf.classes_ = np.array([0, 1])
            clf.coef_ = np.full((1, 50), 99.0)
            clf.intercept_ = np.array([50.0])
            joblib.dump(
                {"model": clf, "C": 0.1, "feature_names": [f"f{i}" for i in range(50)]},
                m3b_i / f"model_L{landmark}_{spec}.joblib",
            )
        (m3b_a / "primary_results.json").write_text(
            json.dumps(
                {
                    "30": {
                        "primary_comparison": [
                            {"model": "km", "selected_C": None},
                            {
                                "model": "logistic_temporal",
                                "selected_C": 0.1,
                                "mean_daily_brier": 0.2,
                            },
                            {
                                "model": "logistic_full",
                                "selected_C": 0.1,
                                "mean_daily_brier": 0.19,
                            },
                        ]
                    }
                }
            ),
            encoding="utf-8",
        )

    return M3CorrectedConfig(raw=raw, repo_root=tmp_path)


def test_canonical_ordering_is_lexicographic():
    df = pd.DataFrame(
        {
            "msno": ["b", "a", "c"],
            "temporal_partition": ["validation"] * 3,
            "landmark_days": [30] * 3,
            "survival_risk_set_eligible": [True] * 3,
            "outcome_usable": [True] * 3,
        }
    )
    ordered = sort_customers_canonical(df)
    assert ordered["msno"].tolist() == ["a", "b", "c"]
    assert ORDERING_CONVENTION["rule"] == "lexicographic_ascending"


def test_acceptance_independent_of_prior_objective_key():
    rng = np.random.default_rng(0)
    X = sparse.csr_matrix(rng.normal(size=(80, 3)))
    y = (rng.random(80) < 0.25).astype(float)
    red = reduce_design(X, y, ["a", "b", "c"], drop_all_ones=False, drop_all_zeros=False)
    fit = fit_candidate_lbfgs(
        red, C=1.0, w0_full=None, b0=0.0, maxiter=100, gtol=1e-8, ftol=1e-14, batch_rows=80
    )
    acc = check_acceptance(
        fit,
        {
            "max_abs_intercept_grad_over_events": 0.05,
            "max_feature_grad_inf_norm": 0.5,
            "max_abs_r_known_coef": 1.0,
            "objective_not_worse_than_prior_rel": 1e-6,
        },
    )
    assert "prior_objective_ok" not in acc
    assert acc["accepted"] is True


def test_canonical_runs_without_historical_artifacts(tmp_path, monkeypatch):
    monkeypatch.setenv("MPLCONFIGDIR", str(tmp_path / "mpl"))
    cfg = _build_synthetic_workspace(tmp_path, with_historical=False)
    assert not (tmp_path / "data" / "interim" / "m3b").exists()
    result = run_m3_corrected(cfg, compare_historical=False)
    assert result["status"] == "complete"
    assert result["historical_artifacts_required"] is False
    assert result["held_out"]["used_in_fitting_or_evaluation"] is False
    primary = result["results_by_landmark"]["30"]["primary_comparison"]
    assert primary[1]["model"] == "logistic_temporal"
    assert primary[2]["model"] == "logistic_full"
    assert primary[1]["accepted"] and primary[2]["accepted"]
    summary = pd.read_parquet(
        cfg.interim_dir / "val_predictions_summary_L30_temporal.parquet"
    )
    assert summary["msno"].tolist() == sorted(summary["msno"].tolist())
    # Prediction grids complete
    S = np.load(cfg.interim_dir / "val_survival_L30_full.npy")
    assert S.shape == (len(summary), 6)
    assert np.isfinite(S).all()
    # Specs share order
    s2 = pd.read_parquet(cfg.interim_dir / "val_predictions_summary_L30_full.parquet")
    assert s2["msno"].tolist() == summary["msno"].tolist()
    assert not (cfg.artifacts_dir / "original_vs_corrected.json").exists()


def test_canonical_insensitive_to_poisonous_historical_artifacts(tmp_path, monkeypatch):
    monkeypatch.setenv("MPLCONFIGDIR", str(tmp_path / "mpl"))
    cfg_clean = _build_synthetic_workspace(tmp_path / "clean", with_historical=False)
    cfg_hist = _build_synthetic_workspace(tmp_path / "hist", with_historical=True)
    r0 = run_m3_corrected(cfg_clean, compare_historical=False)
    r1 = run_m3_corrected(cfg_hist, compare_historical=False)
    for L in ("30",):
        for i in (1, 2):
            a = r0["results_by_landmark"][L]["primary_comparison"][i]
            b = r1["results_by_landmark"][L]["primary_comparison"][i]
            assert a["selected_C"] == b["selected_C"]
            assert a["mean_daily_brier"] == pytest.approx(
                b["mean_daily_brier"], rel=0, abs=1e-12
            )
            assert a["h150_roc_auc"] == b["h150_roc_auc"]
            if a["h150_roc_auc"] is not None:
                assert a["h150_roc_auc"] == pytest.approx(
                    b["h150_roc_auc"], rel=0, abs=1e-12
                )
    s0 = np.load(cfg_clean.interim_dir / "val_survival_L30_full.npy")
    s1 = np.load(cfg_hist.interim_dir / "val_survival_L30_full.npy")
    assert np.allclose(s0, s1, rtol=0, atol=1e-12)


def test_compare_historical_errors_when_missing(tmp_path, monkeypatch):
    monkeypatch.setenv("MPLCONFIGDIR", str(tmp_path / "mpl"))
    cfg = _build_synthetic_workspace(tmp_path, with_historical=False)
    run_m3_corrected(cfg, compare_historical=False)
    with pytest.raises(HistoricalArtifactsMissing):
        require_historical_paths(cfg, [30])
    with pytest.raises(HistoricalArtifactsMissing):
        run_m3_corrected(cfg, compare_historical=True)


def test_compare_historical_key_alignment(tmp_path, monkeypatch):
    monkeypatch.setenv("MPLCONFIGDIR", str(tmp_path / "mpl"))
    cfg = _build_synthetic_workspace(tmp_path, with_historical=True)
    run_m3_corrected(cfg, compare_historical=False)
    orig_vs = run_historical_comparison(cfg)
    assert "30" in orig_vs
    assert orig_vs["30"]["temporal"]["alignment"]["method"] == "msno_key"
    stats = orig_vs["30"]["full"]["h150_prediction_change"]
    assert np.isfinite(stats["mean_abs"])
    assert orig_vs["30"]["temporal"]["original_selected_C"] == 0.1


def test_cli_compare_historical_only_and_missing(tmp_path, monkeypatch):
    import importlib.util

    monkeypatch.setenv("MPLCONFIGDIR", str(tmp_path / "mpl"))
    script = Path(__file__).resolve().parents[1] / "scripts" / "run_m3_corrected.py"
    spec = importlib.util.spec_from_file_location("run_m3_corrected_cli", script)
    cli = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(cli)

    cfg = _build_synthetic_workspace(tmp_path, with_historical=True)
    cfg_path = tmp_path / "configs" / "m3_corrected.json"
    run_m3_corrected(cfg, compare_historical=False)
    rc = cli.main(["--config", str(cfg_path), "--compare-historical-only"])
    assert rc == 0
    assert (cfg.artifacts_dir / "original_vs_corrected.json").exists()

    cfg2 = _build_synthetic_workspace(tmp_path / "nohist", with_historical=False)
    run_m3_corrected(cfg2, compare_historical=False)
    cfg2_path = tmp_path / "nohist" / "configs" / "m3_corrected.json"
    rc2 = cli.main(["--config", str(cfg2_path), "--compare-historical-only"])
    assert rc2 == 2


def test_training_excludes_held_out(tmp_path):
    cfg = _build_synthetic_workspace(tmp_path, with_historical=False)
    customers = pd.read_parquet(cfg.m3a_customers)
    train = prepare_training_customers(customers, landmark=30)
    assert (train["temporal_partition"] == "initial_train").all()
    assert not train["msno"].astype(str).str.startswith("h").any()
    assert train["msno"].tolist() == sorted(train["msno"].tolist())
