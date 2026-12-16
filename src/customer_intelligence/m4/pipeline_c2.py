"""M4.C2 pipeline: focused C1 checks + D3 two-part models."""

from __future__ import annotations

import json
import platform
import sys
import time
from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd
import sklearn

from customer_intelligence.m4.c1_diagnostics import run_c1_focused_diagnostics
from customer_intelligence.m4.config_c2 import M4C2Config
from customer_intelligence.m4.data import connect, load_development_landmarks, reconcile_populations, slice_population
from customer_intelligence.m4.io_util import dump_joblib, ensure_dirs, load_joblib, write_json, write_parquet
from customer_intelligence.m4.metrics import cross_landmark_reduction, monetary_metrics, project_nonnegative
from customer_intelligence.m4.twopart import ablation_predictions, positive_class_proba, run_twopart_grid


def _subset_decomp_for_model(
    val: pd.DataFrame,
    pred_scored: np.ndarray,
    *,
    global_b0: float,
) -> dict[str, Any]:
    y = val["remaining_payments_ntd"].to_numpy(dtype=float)
    in_s = val["structured_comparator_eligible"].astype(bool).to_numpy()
    pred_b0 = np.full_like(y, global_b0)

    def block(mask: np.ndarray) -> dict[str, Any]:
        yy, p, p0 = y[mask], pred_scored[mask], pred_b0[mask]
        return {
            "n": int(mask.sum()),
            "mean_y": float(yy.mean()),
            "zero_frac": float((yy == 0).mean()),
            "mean_pred": float(p.mean()),
            "B0_global_rmse": float(np.sqrt(np.mean((p0 - yy) ** 2))),
            "model_rmse": float(np.sqrt(np.mean((p - yy) ** 2))),
            "SSE_B0": float(np.sum((p0 - yy) ** 2)),
            "SSE_model": float(np.sum((p - yy) ** 2)),
            "Delta_SSE": float(np.sum((p0 - yy) ** 2) - np.sum((p - yy) ** 2)),
        }

    s, ns = block(in_s), block(~in_s)
    delta_f = s["Delta_SSE"] + ns["Delta_SSE"]
    return {
        "S": s,
        "F_minus_S": ns,
        "Delta_SSE_F": delta_f,
        "share_S": s["Delta_SSE"] / delta_f if delta_f else None,
        "share_nonS": ns["Delta_SSE"] / delta_f if delta_f else None,
    }


def run_m4_c2(cfg: M4C2Config) -> dict[str, Any]:
    t0 = time.perf_counter()
    ensure_dirs(cfg.artifacts_dir, cfg.interim_dir, cfg.artifacts_dir / "private")

    # --- Focused C1 diagnostics (frozen artifacts; selection not reopened) ---
    c1_diag = run_c1_focused_diagnostics(cfg.c1, cfg.artifacts_dir)
    if not c1_diag["selection_availability"]["membership_identical_to_frozen_c1"]:
        raise RuntimeError(
            "Selection-availability correction changed development membership; "
            "investigate before D3."
        )

    con = connect(cfg.c1)
    df = load_development_landmarks(cfg.c1, con)
    recon = reconcile_populations(df, cfg.c1)
    write_json(cfg.artifacts_dir / "population_reconciliation.json", recon)
    if not recon["ok"]:
        raise RuntimeError(f"Population reconciliation failed: {recon}")

    baselines = json.loads((cfg.c1_artifacts_dir / "historical_baselines.json").read_text())
    c1_F = json.loads((cfg.c1_artifacts_dir / "validation_comparison_F.json").read_text())

    analysis = cfg.analysis
    d3_results: dict[str, Any] = {}
    comparison_rows: list[dict[str, Any]] = []
    subset_rows: list[dict[str, Any]] = []
    ablation_rows: list[dict[str, Any]] = []
    decomp_d3: dict[str, Any] = {}
    replay: dict[str, Any] = {}
    selected_summary: dict[str, Any] = {}

    for L in cfg.landmarks_days:
        train = slice_population(df, partition="initial_train", landmark=L, population="F")
        val = slice_population(df, partition="validation", landmark=L, population="F")
        b_mse = {
            "B0": float(baselines["landmarks"][str(L)]["validation"]["B0"]["mse"]),
            "B0_R": float(baselines["landmarks"][str(L)]["validation"]["B0_R"]["mse"]),
            "B0_S": float(baselines["landmarks"][str(L)]["validation"]["B0_S"]["mse"]),
        }
        means = baselines["landmarks"][str(L)]["means"]

        tw = run_twopart_grid(
            train,
            val,
            grid_cfg=analysis["gb_grid"],
            learning_rate=float(analysis["gb_learning_rate"]),
            max_bins=int(analysis["gb_max_bins"]),
            random_state=int(analysis["random_state"]),
            rtol=float(analysis["tie_rtol"]),
            atol=float(analysis["tie_atol"]),
        )
        assert tw["n_component_fits"] == 32

        dump_joblib(cfg.interim_dir / f"d3_clf_prep_L{L}.joblib", tw["clf_preprocessor"])
        dump_joblib(cfg.interim_dir / f"d3_reg_prep_L{L}.joblib", tw["reg_preprocessor"])
        dump_joblib(cfg.interim_dir / f"d3_clf_L{L}.joblib", tw["selected_models"]["clf"])
        dump_joblib(cfg.interim_dir / f"d3_reg_L{L}.joblib", tw["selected_models"]["reg"])

        q_hat = tw["q_hat"]
        m_raw = tw["m_raw"]
        m_pos = tw["m_pos"]
        y_hat = tw["y_hat"]
        assert np.allclose(y_hat, q_hat * m_pos)

        pred = pd.DataFrame(
            {
                "msno": val["msno"].to_numpy(),
                "landmark_days": val["landmark_days"].to_numpy(),
                "model_id": "D3",
                "q_hat": q_hat,
                "m_hat_raw": m_raw,
                "m_hat_projected": m_pos,
                "prediction_raw": q_hat * m_raw,  # pre amount-projection product diagnostic
                "prediction_scored": y_hat,
                "y_remaining": val["remaining_payments_ntd"].to_numpy(dtype=float),
                "observed_payments_ntd": val["observed_payments_ntd"].to_numpy(dtype=float),
                "total_h180_payments_ntd": val["total_h180_payments_ntd"].to_numpy(dtype=float),
                "acquisition_month": val["acquisition_month"].astype(str).to_numpy(),
                "in_R": val["survival_risk_set_eligible"].astype(bool).to_numpy(),
                "in_S": val["structured_comparator_eligible"].astype(bool).to_numpy(),
                "z_actual": (val["remaining_payments_ntd"].to_numpy(dtype=float) > 0).astype(int),
            }
        )
        write_parquet(cfg.interim_dir / f"val_predictions_L{L}_D3.parquet", pred)

        # Ablations
        abl = ablation_predictions(q_hat, m_pos, q_bar=tw["q_bar"], m_bar=tw["m_bar"])
        # historical_mean must match B0
        assert abs(float(abl["historical_mean"][0]) - means["B0"]) < 1e-9
        for name, arr in abl.items():
            m = monetary_metrics(
                pred["y_remaining"].to_numpy(dtype=float),
                arr,
                y_total=pred["total_h180_payments_ntd"].to_numpy(dtype=float),
                observed=pred["observed_payments_ntd"].to_numpy(dtype=float),
                acquisition_month=pred["acquisition_month"].to_numpy(),
                baseline_mse=b_mse["B0"],
            )
            ablation_rows.append(
                {
                    "landmark_days": L,
                    "variant": name,
                    "rmse": m["rmse"],
                    "mae": m["mae"],
                    "mean_signed_error": m["mean_signed_error"],
                    "mse_skill": m["mse_skill"],
                    "aggregate_relative_error_remaining": m["aggregate_relative_error_remaining"],
                }
            )

        # Full F metrics for D3 + reuse frozen C1 rows
        m_f = monetary_metrics(
            pred["y_remaining"].to_numpy(dtype=float),
            pred["prediction_scored"].to_numpy(dtype=float),
            y_total=pred["total_h180_payments_ntd"].to_numpy(dtype=float),
            observed=pred["observed_payments_ntd"].to_numpy(dtype=float),
            acquisition_month=pred["acquisition_month"].to_numpy(),
            baseline_mse=b_mse["B0"],
        )
        comparison_rows.append(
            {
                "landmark_days": L,
                "model_id": "D3",
                "population": "F",
                **{k: m_f[k] for k in (
                    "n", "rmse", "mae", "mean_signed_error", "mse_skill",
                    "aggregate_relative_error_remaining", "aggregate_relative_error_total",
                    "cohort_wape_remaining", "cohort_wape_total", "mean_actual", "mean_predicted",
                )},
            }
        )
        for row in c1_F:
            if row["landmark_days"] == L:
                comparison_rows.append(
                    {
                        "landmark_days": L,
                        "model_id": row["model_id"],
                        "population": "F",
                        "n": row["n"],
                        "rmse": row["rmse"],
                        "mae": row["mae"],
                        "mean_signed_error": row["mean_signed_error"],
                        "mse_skill": row["mse_skill"],
                        "aggregate_relative_error_remaining": row["aggregate_relative_error_remaining"],
                        "aggregate_relative_error_total": row.get("aggregate_relative_error_total"),
                        "cohort_wape_remaining": row["cohort_wape_remaining"],
                        "cohort_wape_total": row.get("cohort_wape_total"),
                        "source": "frozen_c1",
                    }
                )

        # R / S evaluations for D3
        for pop, mask_col, bkey in [("R", "in_R", "B0_R"), ("S", "in_S", "B0_S")]:
            sub = pred.loc[pred[mask_col]]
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
                    "model_id": "D3",
                    "population": pop,
                    "n": m["n"],
                    "rmse": m["rmse"],
                    "mae": m["mae"],
                    "mean_signed_error": m["mean_signed_error"],
                    "mse_skill": m["mse_skill"],
                    "aggregate_relative_error_remaining": m["aggregate_relative_error_remaining"],
                    "cohort_wape_remaining": m["cohort_wape_remaining"],
                }
            )

        # Include frozen C1 subset rows for D1/D2/B0_*
        c1_sub = json.loads((cfg.c1_artifacts_dir / "validation_comparison_subsets.json").read_text())
        for row in c1_sub:
            if row["landmark_days"] == L:
                subset_rows.append({**row, "source": "frozen_c1"})

        decomp_d3[str(L)] = _subset_decomp_for_model(
            val, y_hat, global_b0=float(means["B0"])
        )

        # Replay
        val_shuf = val.sample(frac=1.0, random_state=cfg.random_state + L).reset_index(drop=True)
        clf2 = load_joblib(cfg.interim_dir / f"d3_clf_L{L}.joblib")
        reg2 = load_joblib(cfg.interim_dir / f"d3_reg_L{L}.joblib")
        clf_prep2 = load_joblib(cfg.interim_dir / f"d3_clf_prep_L{L}.joblib")
        reg_prep2 = load_joblib(cfg.interim_dir / f"d3_reg_prep_L{L}.joblib")
        Xc, _ = clf_prep2.transform(val_shuf)
        Xr, _ = reg_prep2.transform(val_shuf)
        q2 = positive_class_proba(clf2, Xc)
        m2 = project_nonnegative(reg2.predict(Xr))
        y2 = q2 * m2
        base = pred[["msno", "landmark_days", "prediction_scored"]].rename(
            columns={"prediction_scored": "orig"}
        )
        shuf = pd.DataFrame(
            {
                "msno": val_shuf["msno"].to_numpy(),
                "landmark_days": val_shuf["landmark_days"].to_numpy(),
                "reload": y2,
            }
        )
        merged = base.merge(shuf, on=["msno", "landmark_days"], how="inner")
        replay[str(L)] = {
            "n": int(len(merged)),
            "max_abs_diff": float(np.max(np.abs(merged["orig"] - merged["reload"]))),
            "ok": bool(np.allclose(merged["orig"], merged["reload"], rtol=0, atol=1e-10)),
        }

        d3_json = {
            k: v
            for k, v in tw.items()
            if k
            not in {
                "clf_preprocessor",
                "reg_preprocessor",
                "selected_models",
                "q_hat",
                "m_raw",
                "m_pos",
                "y_hat",
            }
        }
        d3_results[str(L)] = d3_json
        selected_summary[str(L)] = {
            "selected": tw["selected"],
            "q_bar": tw["q_bar"],
            "m_bar": tw["m_bar"],
            "train_mean_decomp_ok": tw["train_mean_decomp_ok"],
            "classifier_diagnostics": tw["classifier_diagnostics"],
            "positive_regression_diagnostics": {
                k: v
                for k, v in tw["positive_regression_diagnostics"].items()
                if k != "projection_on_val_payers"
            },
            "positive_projection": tw["positive_regression_diagnostics"]["projection_on_val_payers"],
        }

    # Cross-landmark for D3
    p30 = pd.read_parquet(cfg.interim_dir / "val_predictions_L30_D3.parquet")
    p60 = pd.read_parquet(cfg.interim_dir / "val_predictions_L60_D3.parquet")
    mrg = p30.merge(p60, on="msno", suffixes=("_L30", "_L60"), how="inner")
    assert len(mrg) == len(p30)
    mse30 = float(np.mean((mrg["prediction_scored_L30"] - mrg["y_remaining_L30"]) ** 2))
    mse60 = float(np.mean((mrg["prediction_scored_L60"] - mrg["y_remaining_L60"]) ** 2))
    b0_30 = float(baselines["landmarks"]["30"]["validation"]["B0"]["mse"])
    b0_60 = float(baselines["landmarks"]["60"]["validation"]["B0"]["mse"])
    skill30 = float(1.0 - mse30 / b0_30)
    skill60 = float(1.0 - mse60 / b0_60)
    cross = {
        "D3": {
            "n": int(len(mrg)),
            "mse_L30": mse30,
            "mse_L60": mse60,
            "mse_skill_L30": skill30,
            "mse_skill_L60": skill60,
            **cross_landmark_reduction(mse30, mse60, skill30, skill60),
        },
        "frozen_c1": json.loads((cfg.c1_artifacts_dir / "cross_landmark.json").read_text()),
    }

    # D3 vs D2 deltas on F
    d3_vs_d2 = []
    for L in cfg.landmarks_days:
        d3 = next(r for r in comparison_rows if r["landmark_days"] == L and r["model_id"] == "D3")
        d2 = next(r for r in comparison_rows if r["landmark_days"] == L and r["model_id"] == "D2")
        d3_vs_d2.append(
            {
                "landmark_days": L,
                "delta_rmse_D3_minus_D2": d3["rmse"] - d2["rmse"],
                "delta_mae_D3_minus_D2": d3["mae"] - d2["mae"],
                "delta_skill_D3_minus_D2": (d3["mse_skill"] or 0) - (d2["mse_skill"] or 0),
            }
        )

    write_json(cfg.artifacts_dir / "d3_candidates.json", d3_results)
    write_json(cfg.artifacts_dir / "selected_d3.json", selected_summary)
    write_json(cfg.artifacts_dir / "validation_comparison_F.json", comparison_rows)
    write_json(cfg.artifacts_dir / "validation_comparison_subsets.json", subset_rows)
    write_json(cfg.artifacts_dir / "ablations.json", ablation_rows)
    write_json(cfg.artifacts_dir / "structured_decomp_d3.json", decomp_d3)
    write_json(cfg.artifacts_dir / "cross_landmark.json", cross)
    write_json(cfg.artifacts_dir / "d3_vs_d2.json", d3_vs_d2)
    write_json(cfg.artifacts_dir / "prediction_replay.json", replay)

    elapsed = time.perf_counter() - t0
    env = {
        "python": sys.version,
        "platform": platform.platform(),
        "sklearn": sklearn.__version__,
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "random_state": cfg.random_state,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": elapsed,
        "n_component_fits": 64,
    }
    write_json(cfg.artifacts_dir / "run_environment.json", env)

    summary = {
        "milestone": "M4.C2",
        "status": "complete",
        "elapsed_seconds": elapsed,
        "c1_membership_unchanged": c1_diag["selection_availability"]["membership_identical_to_frozen_c1"],
        "prediction_replay_ok": all(v["ok"] for v in replay.values()),
        "selected": {
            L: {
                k: selected_summary[L]["selected"][k]
                for k in (
                    "max_iter",
                    "max_leaf_nodes",
                    "min_samples_leaf",
                    "l2_regularization",
                    "projected_validation_rmse",
                )
            }
            for L in map(str, cfg.landmarks_days)
        },
        "artifacts_dir": str(cfg.artifacts_dir),
        "interim_dir": str(cfg.interim_dir),
    }
    write_json(cfg.artifacts_dir / "m4_c2_run_summary.json", summary)
    return summary
