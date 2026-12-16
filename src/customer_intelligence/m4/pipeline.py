"""M4.C1 end-to-end development pipeline."""

from __future__ import annotations

import platform
import sys
import time
from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd
import sklearn

from customer_intelligence.m4.baselines import baseline_predictions, fit_historical_means
from customer_intelligence.m4.config import M4C1Config
from customer_intelligence.m4.data import connect, load_development_landmarks, reconcile_populations, slice_population
from customer_intelligence.m4.features import (
    ALL_PREDICTOR_NAMES,
    BASE_FEATURE_SPECS,
    DERIVED_FEATURE_SPECS,
    feature_inventory_frame,
)
from customer_intelligence.m4.gbr import predict_gb, run_gb_grid
from customer_intelligence.m4.io_util import dump_joblib, ensure_dirs, load_joblib, write_json, write_parquet
from customer_intelligence.m4.metrics import (
    cross_landmark_reduction,
    monetary_metrics,
    project_nonnegative,
    projection_diagnostics,
)
from customer_intelligence.m4.ridge import predict_ridge, run_ridge_grid


def run_m4_c1(cfg: M4C1Config) -> dict[str, Any]:
    t_wall0 = time.perf_counter()
    ensure_dirs(cfg.artifacts_dir, cfg.interim_dir, cfg.artifacts_dir / "private")

    con = connect(cfg)
    df = load_development_landmarks(cfg, con)
    recon = reconcile_populations(df, cfg)
    write_json(cfg.artifacts_dir / "population_reconciliation.json", recon)
    if not recon["ok"]:
        raise RuntimeError(f"Population reconciliation failed: {recon}")

    # Feature inventory
    inventory: list[dict[str, Any]] = []
    lifecycle_R: dict[str, Any] = {}
    for partition in cfg.analysis["development_partitions"]:
        for L in cfg.landmarks_days:
            f = slice_population(df, partition=partition, landmark=L, population="F")
            inventory.extend(feature_inventory_frame(f, partition=partition, landmark=L))
            r = slice_population(df, partition=partition, landmark=L, population="R")
            lifecycle_R[f"{partition}_L{L}"] = {
                "n": int(len(r)),
                "levels": r["landmark_lifecycle_state"].value_counts(dropna=False).to_dict(),
                "is_constant_active": set(r["landmark_lifecycle_state"].unique()) == {"active"},
            }
    write_json(
        cfg.artifacts_dir / "feature_inventory.json",
        {
            "base_features": BASE_FEATURE_SPECS,
            "derived_features": DERIVED_FEATURE_SPECS,
            "all_predictors": ALL_PREDICTOR_NAMES,
            "cells": inventory,
            "lifecycle_state_on_R": lifecycle_R,
            "notes": {
                "ridge_drops_observable_plan_is_30": (
                    "Deterministic linear function of observable_plan_days one-hots"
                ),
                "n_historical_episodes_excluded": True,
            },
        },
    )

    baselines = fit_historical_means(df, cfg)
    write_json(cfg.artifacts_dir / "historical_baselines.json", baselines)

    analysis = cfg.analysis
    ridge_results: dict[str, Any] = {}
    gb_results: dict[str, Any] = {}
    selected_summary: dict[str, Any] = {}
    comparison_rows: list[dict[str, Any]] = []
    subset_rows: list[dict[str, Any]] = []
    cross_landmark: dict[str, Any] = {}
    replay_report: dict[str, Any] = {}

    for L in cfg.landmarks_days:
        train = slice_population(df, partition="initial_train", landmark=L, population="F")
        val = slice_population(df, partition="validation", landmark=L, population="F")

        ridge = run_ridge_grid(
            train,
            val,
            lambdas=list(analysis["ridge_lambdas"]),
            solver=str(analysis["ridge_solver"]),
            rtol=float(analysis["tie_rtol"]),
            atol=float(analysis["tie_atol"]),
        )
        # Drop non-serializable objects for JSON
        ridge_json = {
            k: v
            for k, v in ridge.items()
            if k not in {"preprocessor", "models"}
        }
        ridge_results[str(L)] = ridge_json
        sel_ridge = ridge["selected"]
        ridge_model = ridge["models"][sel_ridge["config_id"]]
        ridge_prep = ridge["preprocessor"]

        gb = run_gb_grid(
            train,
            val,
            grid_cfg=analysis["gb_grid"],
            learning_rate=float(analysis["gb_learning_rate"]),
            max_bins=int(analysis["gb_max_bins"]),
            random_state=int(analysis["random_state"]),
            rtol=float(analysis["tie_rtol"]),
            atol=float(analysis["tie_atol"]),
        )
        gb_json = {k: v for k, v in gb.items() if k not in {"preprocessor", "models"}}
        gb_results[str(L)] = gb_json
        sel_gb = gb["selected"]
        gb_model = gb["models"][sel_gb["config_id"]]
        gb_prep = gb["preprocessor"]

        # Persist selected artifacts
        dump_joblib(cfg.interim_dir / f"ridge_prep_L{L}.joblib", ridge_prep)
        dump_joblib(cfg.interim_dir / f"ridge_model_L{L}.joblib", ridge_model)
        dump_joblib(cfg.interim_dir / f"gb_prep_L{L}.joblib", gb_prep)
        dump_joblib(cfg.interim_dir / f"gb_model_L{L}.joblib", gb_model)

        means = baselines["landmarks"][str(L)]["means"]
        b_mse = {
            "B0": float(baselines["landmarks"][str(L)]["validation"]["B0"]["mse"]),
            "B0_R": float(baselines["landmarks"][str(L)]["validation"]["B0_R"]["mse"]),
            "B0_S": float(baselines["landmarks"][str(L)]["validation"]["B0_S"]["mse"]),
        }

        # Customer-level predictions on validation F (selection population)
        pred_frames: dict[str, pd.DataFrame] = {}
        for model_id, raw in [
            ("B0", np.full(len(val), means["B0"], dtype=float)),
            ("D1", predict_ridge(ridge_model, ridge_prep, val)),
            ("D2", predict_gb(gb_model, gb_prep, val)),
        ]:
            scored = project_nonnegative(raw)
            pred = pd.DataFrame(
                {
                    "msno": val["msno"].to_numpy(),
                    "landmark_days": val["landmark_days"].to_numpy(),
                    "model_id": model_id,
                    "prediction_raw": raw,
                    "prediction_scored": scored,
                    "y_remaining": val["remaining_payments_ntd"].to_numpy(dtype=float),
                    "observed_payments_ntd": val["observed_payments_ntd"].to_numpy(dtype=float),
                    "total_h180_payments_ntd": val["total_h180_payments_ntd"].to_numpy(dtype=float),
                    "acquisition_month": val["acquisition_month"].astype(str).to_numpy(),
                    "in_R": val["survival_risk_set_eligible"].astype(bool).to_numpy(),
                    "in_S": val["structured_comparator_eligible"].astype(bool).to_numpy(),
                }
            )
            write_parquet(cfg.interim_dir / f"val_predictions_L{L}_{model_id}.parquet", pred)
            pred_frames[model_id] = pred

            # Full-population metrics + projection diagnostics
            m_f = monetary_metrics(
                pred["y_remaining"].to_numpy(dtype=float),
                pred["prediction_scored"].to_numpy(dtype=float),
                y_total=pred["total_h180_payments_ntd"].to_numpy(dtype=float),
                observed=pred["observed_payments_ntd"].to_numpy(dtype=float),
                acquisition_month=pred["acquisition_month"].to_numpy(),
                baseline_mse=b_mse["B0"],
            )
            proj = projection_diagnostics(
                pred["y_remaining"].to_numpy(), pred["prediction_raw"].to_numpy()
            )
            comparison_rows.append(
                {
                    "landmark_days": L,
                    "model_id": model_id,
                    "population": "F",
                    "n": m_f["n"],
                    "rmse": m_f["rmse"],
                    "mae": m_f["mae"],
                    "mean_signed_error": m_f["mean_signed_error"],
                    "mse_skill": m_f["mse_skill"],
                    "aggregate_relative_error_remaining": m_f[
                        "aggregate_relative_error_remaining"
                    ],
                    "aggregate_relative_error_total": m_f["aggregate_relative_error_total"],
                    "cohort_wape_remaining": m_f["cohort_wape_remaining"],
                    "cohort_wape_total": m_f["cohort_wape_total"],
                    "remaining_vs_total_error_max_abs_diff": m_f.get(
                        "remaining_vs_total_error_max_abs_diff"
                    ),
                    "projection": proj,
                }
            )

            # D1/D2 (F-selected) also scored on R and S without refitting
            if model_id in ("D1", "D2"):
                for pop, mask_col, bkey in [
                    ("R", "in_R", "B0_R"),
                    ("S", "in_S", "B0_S"),
                ]:
                    sub = pred.loc[pred[mask_col]].copy()
                    m = monetary_metrics(
                        sub["y_remaining"].to_numpy(dtype=float),
                        sub["prediction_scored"].to_numpy(dtype=float),
                        y_total=sub["total_h180_payments_ntd"].to_numpy(dtype=float),
                        observed=sub["observed_payments_ntd"].to_numpy(dtype=float),
                        acquisition_month=sub["acquisition_month"].to_numpy(),
                        baseline_mse=b_mse[bkey],
                    )
                    subset_rows.append(
                        {
                            "landmark_days": L,
                            "model_id": model_id,
                            "population": pop,
                            "n": m["n"],
                            "rmse": m["rmse"],
                            "mae": m["mae"],
                            "mean_signed_error": m["mean_signed_error"],
                            "mse_skill": m["mse_skill"],
                            "aggregate_relative_error_remaining": m[
                                "aggregate_relative_error_remaining"
                            ],
                            "aggregate_relative_error_total": m[
                                "aggregate_relative_error_total"
                            ],
                            "cohort_wape_remaining": m["cohort_wape_remaining"],
                            "cohort_wape_total": m["cohort_wape_total"],
                            "note": "F-selected model evaluated on subset; not refit",
                        }
                    )

        # Population-specific baselines on R and S
        for pop, mid, mean_key, bkey in [
            ("R", "B0_R", "B0_R", "B0_R"),
            ("S", "B0_S", "B0_S", "B0_S"),
        ]:
            frame = slice_population(df, partition="validation", landmark=L, population=pop)
            pred_b = baseline_predictions(frame, means[mean_key], model_id=mid)
            write_parquet(cfg.interim_dir / f"val_predictions_L{L}_{mid}.parquet", pred_b)
            m = monetary_metrics(
                pred_b["y_remaining"].to_numpy(dtype=float),
                pred_b["prediction_scored"].to_numpy(dtype=float),
                y_total=pred_b["total_h180_payments_ntd"].to_numpy(dtype=float),
                observed=pred_b["observed_payments_ntd"].to_numpy(dtype=float),
                acquisition_month=pred_b["acquisition_month"].to_numpy(),
                baseline_mse=b_mse[bkey],
            )
            subset_rows.append(
                {
                    "landmark_days": L,
                    "model_id": mid,
                    "population": pop,
                    "n": m["n"],
                    "rmse": m["rmse"],
                    "mae": m["mae"],
                    "mean_signed_error": m["mean_signed_error"],
                    "mse_skill": m["mse_skill"],
                    "aggregate_relative_error_remaining": m[
                        "aggregate_relative_error_remaining"
                    ],
                    "aggregate_relative_error_total": m["aggregate_relative_error_total"],
                    "cohort_wape_remaining": m["cohort_wape_remaining"],
                    "cohort_wape_total": m["cohort_wape_total"],
                }
            )

        selected_summary[str(L)] = {
            "D1": sel_ridge,
            "D2": sel_gb,
            "grid_boundary_flags": {
                "D1_lambda_at_boundary": float(sel_ridge["lambda"])
                in (min(analysis["ridge_lambdas"]), max(analysis["ridge_lambdas"])),
                "D2_max_iter_at_boundary": int(sel_gb["max_iter"])
                in analysis["gb_grid"]["max_iter"],
                "D2_max_leaf_nodes_at_boundary": int(sel_gb["max_leaf_nodes"])
                in analysis["gb_grid"]["max_leaf_nodes"],
                "D2_min_samples_leaf_at_boundary": int(sel_gb["min_samples_leaf"])
                in analysis["gb_grid"]["min_samples_leaf"],
                "D2_l2_at_boundary": float(sel_gb["l2_regularization"])
                in analysis["gb_grid"]["l2_regularization"],
            },
        }

        # Prediction replay with reordered validation rows
        val_shuf = val.sample(frac=1.0, random_state=cfg.random_state + L).reset_index(drop=True)
        raw_shuf = predict_gb(gb_model, gb_prep, val_shuf)
        # Reload models
        gb_model2 = load_joblib(cfg.interim_dir / f"gb_model_L{L}.joblib")
        gb_prep2 = load_joblib(cfg.interim_dir / f"gb_prep_L{L}.joblib")
        ridge_model2 = load_joblib(cfg.interim_dir / f"ridge_model_L{L}.joblib")
        ridge_prep2 = load_joblib(cfg.interim_dir / f"ridge_prep_L{L}.joblib")
        raw_reload = predict_gb(gb_model2, gb_prep2, val_shuf)
        raw_ridge_reload = predict_ridge(ridge_model2, ridge_prep2, val_shuf)
        # Align by key against original order predictions
        base = pred_frames["D2"][["msno", "landmark_days", "prediction_raw"]].rename(
            columns={"prediction_raw": "orig"}
        )
        shuf_df = pd.DataFrame(
            {
                "msno": val_shuf["msno"].to_numpy(),
                "landmark_days": val_shuf["landmark_days"].to_numpy(),
                "shuf": raw_shuf,
                "reload": raw_reload,
            }
        )
        merged = base.merge(shuf_df, on=["msno", "landmark_days"], how="inner")
        ridge_base = pred_frames["D1"][["msno", "landmark_days", "prediction_raw"]].rename(
            columns={"prediction_raw": "orig"}
        )
        ridge_shuf = pd.DataFrame(
            {
                "msno": val_shuf["msno"].to_numpy(),
                "landmark_days": val_shuf["landmark_days"].to_numpy(),
                "reload": raw_ridge_reload,
            }
        )
        ridge_m = ridge_base.merge(ridge_shuf, on=["msno", "landmark_days"], how="inner")
        replay_report[str(L)] = {
            "n_merged_D2": int(len(merged)),
            "D2_reorder_max_abs_diff": float(np.max(np.abs(merged["orig"] - merged["shuf"]))),
            "D2_reload_max_abs_diff": float(np.max(np.abs(merged["orig"] - merged["reload"]))),
            "D1_reload_max_abs_diff": float(np.max(np.abs(ridge_m["orig"] - ridge_m["reload"]))),
            "ok": bool(
                np.allclose(merged["orig"], merged["shuf"], rtol=0, atol=1e-10)
                and np.allclose(merged["orig"], merged["reload"], rtol=0, atol=1e-10)
                and np.allclose(ridge_m["orig"], ridge_m["reload"], rtol=0, atol=1e-10)
            ),
        }

    # Cross-landmark comparison on identical F customers
    for model_id in ("B0", "D1", "D2"):
        p30 = pd.read_parquet(cfg.interim_dir / f"val_predictions_L30_{model_id}.parquet")
        p60 = pd.read_parquet(cfg.interim_dir / f"val_predictions_L60_{model_id}.parquet")
        m = p30.merge(
            p60,
            on="msno",
            suffixes=("_L30", "_L60"),
            how="inner",
        )
        assert len(m) == len(p30) == len(p60)
        y30 = m["y_remaining_L30"].to_numpy(dtype=float)
        y60 = m["y_remaining_L60"].to_numpy(dtype=float)
        s30 = m["prediction_scored_L30"].to_numpy(dtype=float)
        s60 = m["prediction_scored_L60"].to_numpy(dtype=float)
        mse30 = float(np.mean((s30 - y30) ** 2))
        mse60 = float(np.mean((s60 - y60) ** 2))
        b0_30 = float(baselines["landmarks"]["30"]["validation"]["B0"]["mse"])
        b0_60 = float(baselines["landmarks"]["60"]["validation"]["B0"]["mse"])
        skill30 = None if model_id == "B0" else float(1.0 - mse30 / b0_30)
        skill60 = None if model_id == "B0" else float(1.0 - mse60 / b0_60)
        cross_landmark[model_id] = {
            "n": int(len(m)),
            "mse_L30": mse30,
            "mse_L60": mse60,
            "mse_skill_L30": skill30,
            "mse_skill_L60": skill60,
            **cross_landmark_reduction(mse30, mse60, skill30, skill60),
        }

    write_json(cfg.artifacts_dir / "ridge_candidates.json", ridge_results)
    write_json(cfg.artifacts_dir / "gb_candidates.json", gb_results)
    write_json(cfg.artifacts_dir / "selected_models.json", selected_summary)
    write_json(cfg.artifacts_dir / "validation_comparison_F.json", comparison_rows)
    write_json(cfg.artifacts_dir / "validation_comparison_subsets.json", subset_rows)
    write_json(cfg.artifacts_dir / "cross_landmark.json", cross_landmark)
    write_json(cfg.artifacts_dir / "prediction_replay.json", replay_report)

    elapsed = time.perf_counter() - t_wall0
    env = {
        "python": sys.version,
        "platform": platform.platform(),
        "sklearn": sklearn.__version__,
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "random_state": cfg.random_state,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": elapsed,
        "n_candidate_fits": 2 * (7 + 16),
    }
    write_json(cfg.artifacts_dir / "run_environment.json", env)

    summary = {
        "milestone": "M4.C1",
        "status": "complete",
        "elapsed_seconds": elapsed,
        "population_reconciliation_ok": recon["ok"],
        "prediction_replay_ok": all(v["ok"] for v in replay_report.values()),
        "selected": {
            L: {
                "D1_lambda": selected_summary[L]["D1"]["lambda"],
                "D1_rmse": selected_summary[L]["D1"]["projected_validation_rmse"],
                "D2_config": {
                    k: selected_summary[L]["D2"][k]
                    for k in (
                        "max_iter",
                        "max_leaf_nodes",
                        "min_samples_leaf",
                        "l2_regularization",
                        "projected_validation_rmse",
                    )
                },
            }
            for L in map(str, cfg.landmarks_days)
        },
        "artifacts_dir": str(cfg.artifacts_dir),
        "interim_dir": str(cfg.interim_dir),
    }
    write_json(cfg.artifacts_dir / "m4_c1_run_summary.json", summary)
    return summary
