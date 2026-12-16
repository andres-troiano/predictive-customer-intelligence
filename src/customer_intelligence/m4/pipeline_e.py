"""M4.E integrated monetary evaluation pipeline (no model retraining)."""

from __future__ import annotations

import json
import platform
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

from customer_intelligence.m4.bootstrap_e import cross_landmark_d2_bootstrap, paired_delta_rmse_bootstrap
from customer_intelligence.m4.seeds_e import comparison_identifier, resolve_bootstrap_seed
from customer_intelligence.m4.calibration_e import monetary_equal_mass_calibration
from customer_intelligence.m4.config import M4C1Config
from customer_intelligence.m4.config_e import M4EConfig
from customer_intelligence.m4.data import connect, load_development_landmarks, slice_population
from customer_intelligence.m4.figures_e import (
    fig_bootstrap_forest,
    fig_calibration,
    fig_capture_curves,
    fig_cohort_errors,
    fig_error_concentration,
    fig_expire_case,
    fig_f_rmse_skill,
    fig_full_vs_temporal,
    fig_h150_s1,
    fig_r_comparison,
)
from customer_intelligence.m4.io_util import ensure_dirs, write_json
from customer_intelligence.m4.ranking_e import (
    capture_curve,
    perfect_ranking_capture,
    random_ranking_capture,
    value_capture_at_fraction,
)
from customer_intelligence.m4.registry_e import (
    build_registry_metadata,
    ensure_s2b_sensitivity,
    eval_block,
    load_f_predictions,
    load_r_predictions,
    load_s_h150,
    load_s_h180,
    reconcile_upstream,
)
from customer_intelligence.m4.renewal import attach_survival_labels, residual_max_day
from customer_intelligence.m4.s2_decomp import (
    s2a_probability_decomposition,
    s2b_probability_decomposition,
    weighted_brier,
)
from customer_intelligence.m4.scenarios import attach_observed_scenarios
from customer_intelligence.m4.survival_join import load_validation_survival_matrix


def _entitlement_band(r: float) -> str:
    if not np.isfinite(r):
        return "structurally_unavailable"
    r = float(r)
    if r == 0:
        return "r_eq_0"
    if 1 <= r <= 7:
        return "r_1_7"
    if 8 <= r <= 15:
        return "r_8_15"
    if 16 <= r <= 29:
        return "r_16_29"
    if r == 30:
        return "r_eq_30"
    if r > 30:
        return "r_gt_30"
    return "other"


def _segment_metrics(y: np.ndarray, pred: np.ndarray, mask: np.ndarray, total_sse: float) -> dict[str, Any]:
    if not mask.any():
        return {"n": 0}
    yy, pp = y[mask], pred[mask]
    err = pp - yy
    sse = float(np.sum(err**2))
    return {
        "n": int(mask.sum()),
        "share": float(mask.mean()),
        "mean_actual": float(np.mean(yy)),
        "mean_predicted": float(np.mean(pp)),
        "rmse": float(np.sqrt(np.mean(err**2))),
        "mae": float(np.mean(np.abs(err))),
        "mean_signed_error": float(np.mean(err)),
        "aggregate_relative_error": float(np.sum(err) / np.sum(yy)) if np.sum(yy) != 0 else None,
        "share_sse": sse / total_sse if total_sse > 0 else None,
    }


def _error_concentration(y: np.ndarray, pred: np.ndarray, ids: np.ndarray) -> dict[str, Any]:
    err = pred - y
    abs_e = np.abs(err)
    sse = err**2
    total_sse = float(np.sum(sse))
    total_abs = float(np.sum(abs_e))
    order = np.lexsort((ids, -abs_e))
    n = len(y)
    out = {}
    for frac, key in ((0.01, "top_1pct"), (0.05, "top_5pct")):
        k = max(1, int(round(n * frac)))
        top = order[:k]
        out[f"share_sse_{key}"] = float(np.sum(sse[top]) / total_sse) if total_sse else None
        out[f"share_abs_{key}"] = float(np.sum(abs_e[top]) / total_abs) if total_abs else None
        out[f"n_{key}"] = k
    return out


def run_m4_e(cfg: M4EConfig) -> dict[str, Any]:
    t0 = time.perf_counter()
    art = cfg.path("artifacts_dir")
    interim = cfg.path("interim_dir")
    figdir = cfg.path("figures_dir")
    ensure_dirs(art, interim, figdir, art / "private")

    analysis = cfg.analysis
    n_boot = int(analysis["bootstrap_replicates"])
    seed = int(analysis["bootstrap_seed"])
    expected = analysis["expected_counts"]["validation"]

    baselines = json.loads((cfg.path("c1_artifacts_dir") / "historical_baselines.json").read_text())

    # Development frame for segments / R features
    c1_raw = {
        "paths": {
            "m1c_landmarks_glob": cfg.raw["paths"]["m1c_landmarks_glob"],
            "m2_historical_baseline": "artifacts/m2/historical_baseline.json",
            "interim_dir": str(interim),
            "artifacts_dir": str(art),
        },
        "analysis": {
            "development_partitions": ["initial_train", "validation"],
            "landmarks_days": cfg.landmarks_days,
            "expected_counts": {
                "initial_train": {
                    "30": {"F": 51418, "R": 50210, "S": 28881},
                    "60": {"F": 51418, "R": 43008, "S": 20111},
                },
                "validation": expected,
            },
            "random_state": seed,
        },
        "resources": cfg.resources,
    }
    c1cfg = M4C1Config(repo_root=cfg.repo_root, raw=c1_raw)
    con = connect(c1cfg)
    try:
        frame = load_development_landmarks(c1cfg, con)
    finally:
        con.close()

    registry = build_registry_metadata()
    write_json(art / "prediction_registry.json", registry)

    table_f: list[dict[str, Any]] = []
    table_r: list[dict[str, Any]] = []
    table_s180: list[dict[str, Any]] = []
    table_s150: list[dict[str, Any]] = []
    sens_r: list[dict[str, Any]] = []
    primary_boot: list[dict[str, Any]] = []
    secondary_boot: list[dict[str, Any]] = []
    exploratory_boot: list[dict[str, Any]] = []
    calibration: dict[str, Any] = {}
    capture: dict[str, Any] = {}
    cohorts: list[dict[str, Any]] = []
    segments_obs: dict[str, Any] = {}
    segments_retro: dict[str, Any] = {}
    conc: dict[str, Any] = {}
    d3_clf: dict[str, Any] = {}
    s2a_decomp: dict[str, Any] = {}
    s2b_decomp: dict[str, Any] = {}
    survival_vs_mon: dict[str, Any] = {}
    expire_case: dict[str, Any] = {}
    pop_checks: dict[str, Any] = {}

    f_preds_by_L: dict[int, dict[str, pd.DataFrame]] = {}
    r_preds_by_L: dict[int, dict[str, pd.DataFrame]] = {}

    for L in cfg.landmarks_days:
        exp = expected[str(L)]
        f_preds = load_f_predictions(cfg.path("c1_interim_dir"), cfg.path("c2_interim_dir"), cfg.path("d2_interim_dir"), L)
        r_preds, r_keys = load_r_predictions(
            cfg.path("c1_interim_dir"), cfg.path("c2_interim_dir"), cfg.path("d2_interim_dir"), L
        )
        val_R = slice_population(frame, partition="validation", landmark=L, population="R").reset_index(drop=True)
        val_R["msno"] = val_R["msno"].astype(str)
        s2b_sens = ensure_s2b_sensitivity(
            interim_d2=cfg.path("d2_interim_dir"),
            interim_m3=cfg.path("m3_corrected_interim"),
            m3a_artifacts=cfg.path("m3a_artifacts_dir"),
            L=L,
            keys=r_keys,
            frame_r=val_R,
            cache_dir=interim,  # M4.E-owned cache; do not write into D2 interim
        )
        for k, v in s2b_sens.items():
            # Align to r_keys order
            m = r_keys.merge(v[["msno", "landmark_days", "prediction_scored"]], on=["msno", "landmark_days"], how="left")
            r_preds[k] = m

        s180 = load_s_h180(cfg.path("c1_interim_dir"), cfg.path("c2_interim_dir"), cfg.path("d2_interim_dir"), L, r_preds)
        s150 = load_s_h150(cfg.path("d1_interim_dir"), L)

        # Population checks
        nF = len(f_preds["D2"])
        nR = int(f_preds["D2"]["in_R"].astype(bool).sum())
        nS = int(f_preds["D2"]["in_S"].astype(bool).sum())
        pop_checks[str(L)] = {
            "n_F": nF,
            "n_R": nR,
            "n_S": nS,
            "expected": exp,
            "counts_ok": nF == exp["F"] and nR == exp["R"] and nS == exp["S"],
            "S_subset_R": bool(
                set(f_preds["D2"].loc[f_preds["D2"]["in_S"].astype(bool), "msno"]).issubset(
                    set(f_preds["D2"].loc[f_preds["D2"]["in_R"].astype(bool), "msno"])
                )
            ),
        }
        f_preds_by_L[L] = f_preds
        r_preds_by_L[L] = r_preds

        b0_mse = float(baselines["landmarks"][str(L)]["validation"]["B0"]["mse"])
        b0r_mse = float(baselines["landmarks"][str(L)]["validation"]["B0_R"]["mse"])
        b0s_mse = float(baselines["landmarks"][str(L)]["validation"]["B0_S"]["mse"])
        # B0-150 MSE from scored constant on S H150
        y_e = s150["B0-150"]["y_early"].to_numpy(dtype=float)
        p_e = s150["B0-150"]["prediction_scored"].to_numpy(dtype=float)
        b0150_mse = float(np.mean((p_e - y_e) ** 2))

        for mid, df in f_preds.items():
            table_f.append(
                eval_block(
                    df,
                    y_col="y_remaining",
                    baseline_mse=b0_mse,
                    model_id=mid,
                    L=L,
                    y_total_col="total_h180_payments_ntd",
                    observed_col="observed_payments_ntd",
                )
            )
        for mid in ("B0-R", "D1", "D2", "D3", "D2-R", "S2a-Full", "S2b-Full"):
            table_r.append(
                eval_block(
                    r_preds[mid],
                    y_col="y_remaining",
                    baseline_mse=b0r_mse,
                    model_id=mid,
                    L=L,
                    y_total_col="total_h180_payments_ntd",
                    observed_col="observed_payments_ntd",
                )
            )
        for mid in ("S2a-Temporal", "S2a-KM", "S2b-Temporal", "S2b-KM"):
            sens_r.append(
                eval_block(
                    r_preds[mid],
                    y_col="y_remaining",
                    baseline_mse=b0r_mse,
                    model_id=mid,
                    L=L,
                    y_total_col="total_h180_payments_ntd",
                    observed_col="observed_payments_ntd",
                )
            )
        for mid, df in s180.items():
            table_s180.append(
                eval_block(
                    df,
                    y_col="y_remaining",
                    baseline_mse=b0s_mse,
                    model_id=mid,
                    L=L,
                    y_total_col="total_h180_payments_ntd",
                    observed_col="observed_payments_ntd",
                )
            )
        for mid, df in s150.items():
            # Build total H150 if available
            ytot = "total_h150_payments_ntd" if "total_h150_payments_ntd" in df.columns else None
            obs = "observed_payments_ntd" if "observed_payments_ntd" in df.columns else None
            table_s150.append(
                eval_block(df, y_col="y_early", baseline_mse=b0150_mse, model_id=mid, L=L, y_total_col=ytot, observed_col=obs)
            )

        # --- Bootstrap primary ---
        yf = f_preds["D2"]["y_remaining"].to_numpy(dtype=float)
        ids_f = f_preds["D2"]["msno"].to_numpy()
        for a, b, label in (
            ("D2", "B0", f"L{L}: D2 vs B0 on F"),
            ("D3", "D2", f"L{L}: D3 vs D2 on F"),
        ):
            res = paired_delta_rmse_bootstrap(
                yf,
                f_preds[a]["prediction_scored"].to_numpy(dtype=float),
                f_preds[b]["prediction_scored"].to_numpy(dtype=float),
                n_boot=n_boot,
                seed=resolve_bootstrap_seed(
                    label,
                    identifier=comparison_identifier(
                        family="primary",
                        landmark_days=L,
                        model_a=a,
                        model_b=b,
                        population="F",
                    ),
                    base_seed=seed,
                    offset=L * 10,
                ),
            )
            res["label"] = label
            res["comparison"] = f"{a}_vs_{b}"
            res["population"] = "F"
            res["landmark_days"] = L
            res["family"] = "primary"
            primary_boot.append(res)

        yr = r_preds["D2-R"]["y_remaining"].to_numpy(dtype=float)
        for a, b, label in (
            ("S2a-Full", "D2-R", f"L{L}: S2a-Full vs D2-R on R"),
            ("S2b-Full", "S2a-Full", f"L{L}: S2b-Full vs S2a-Full on R"),
        ):
            res = paired_delta_rmse_bootstrap(
                yr,
                r_preds[a]["prediction_scored"].to_numpy(dtype=float),
                r_preds[b]["prediction_scored"].to_numpy(dtype=float),
                n_boot=n_boot,
                seed=resolve_bootstrap_seed(
                    label,
                    identifier=comparison_identifier(
                        family="primary",
                        landmark_days=L,
                        model_a=a,
                        model_b=b,
                        population="R",
                    ),
                    base_seed=seed,
                    offset=L * 10,
                ),
            )
            res["label"] = label
            res["comparison"] = f"{a}_vs_{b}"
            res["population"] = "R"
            res["landmark_days"] = L
            res["family"] = "primary"
            primary_boot.append(res)

        # Secondary
        for a, b, pop, preds, y, fam in (
            ("D1", "B0", "F", f_preds, yf, "secondary"),
            ("D2", "D1", "F", f_preds, yf, "secondary"),
            ("Hybrid-S2a", "D2", "F", f_preds, yf, "secondary"),
            ("Hybrid-S2b", "D2", "F", f_preds, yf, "secondary"),
            ("D2-R", "D2", "R", r_preds, yr, "secondary"),
            ("S2b-Full", "D2-R", "R", r_preds, yr, "secondary"),
        ):
            label = f"L{L}: {a} vs {b} on {pop}"
            res = paired_delta_rmse_bootstrap(
                y,
                preds[a]["prediction_scored"].to_numpy(dtype=float),
                preds[b]["prediction_scored"].to_numpy(dtype=float),
                n_boot=n_boot,
                seed=resolve_bootstrap_seed(
                    label,
                    identifier=comparison_identifier(
                        family=fam,
                        landmark_days=L,
                        model_a=a,
                        model_b=b,
                        population=pop,
                    ),
                    base_seed=seed,
                    offset=100 + L * 10,
                ),
            )
            res.update(
                {
                    "label": label,
                    "comparison": f"{a}_vs_{b}",
                    "population": pop,
                    "landmark_days": L,
                    "family": fam,
                }
            )
            secondary_boot.append(res)

        # H150 secondary
        ye = s150["S1-Full"]["y_early"].to_numpy(dtype=float)
        for a, b in (("S1-Full", "D2-150"), ("S1-Full", "S1-KM"), ("S1-Full", "S1-Temporal")):
            label = f"L{L}: {a} vs {b} on S H150"
            res = paired_delta_rmse_bootstrap(
                ye,
                s150[a]["prediction_scored"].to_numpy(dtype=float),
                s150[b]["prediction_scored"].to_numpy(dtype=float),
                n_boot=n_boot,
                seed=resolve_bootstrap_seed(
                    label,
                    identifier=comparison_identifier(
                        family="secondary",
                        landmark_days=L,
                        model_a=a,
                        model_b=b,
                        population="S",
                        horizon=150,
                    ),
                    base_seed=seed,
                    offset=200 + L * 10,
                ),
            )
            res.update(
                {
                    "label": label,
                    "comparison": f"{a}_vs_{b}",
                    "population": "S",
                    "horizon": 150,
                    "landmark_days": L,
                    "family": "secondary",
                }
            )
            secondary_boot.append(res)

        # Exploratory Temporal
        for a, b in (
            ("S2a-Temporal", "S2a-Full"),
            ("S2b-Temporal", "S2b-Full"),
            ("S2a-Temporal", "D2-R"),
            ("S2b-Temporal", "D2-R"),
        ):
            label = f"L{L}: {a} vs {b} on R (exploratory)"
            res = paired_delta_rmse_bootstrap(
                yr,
                r_preds[a]["prediction_scored"].to_numpy(dtype=float),
                r_preds[b]["prediction_scored"].to_numpy(dtype=float),
                n_boot=n_boot,
                seed=resolve_bootstrap_seed(
                    label,
                    identifier=comparison_identifier(
                        family="exploratory",
                        landmark_days=L,
                        model_a=a,
                        model_b=b,
                        population="R",
                    ),
                    base_seed=seed,
                    offset=300 + L * 10,
                ),
            )
            res.update(
                {
                    "label": label,
                    "comparison": f"{a}_vs_{b}",
                    "population": "R",
                    "landmark_days": L,
                    "family": "exploratory",
                }
            )
            exploratory_boot.append(res)

        # Calibration
        calibration[str(L)] = {
            "F": {
                mid: monetary_equal_mass_calibration(
                    yf, f_preds[mid]["prediction_scored"].to_numpy(dtype=float), n_groups=int(analysis["calibration_n_groups"])
                )
                for mid in ("D2", "D3", "B0")
            },
            "R": {
                mid: monetary_equal_mass_calibration(
                    yr, r_preds[mid]["prediction_scored"].to_numpy(dtype=float), n_groups=int(analysis["calibration_n_groups"])
                )
                for mid in ("D2-R", "S2a-Full", "S2a-Temporal", "S2b-Full")
            },
            "S_H150": {
                mid: monetary_equal_mass_calibration(
                    ye, s150[mid]["prediction_scored"].to_numpy(dtype=float), n_groups=int(analysis["calibration_n_groups"])
                )
                for mid in ("D2-150", "S1-Temporal", "S1-Full", "B0-150")
            },
        }

        # Value capture
        fracs = list(analysis["value_capture_fractions"])
        capture[str(L)] = {
            "F": {
                mid: {
                    "at_20": value_capture_at_fraction(
                        yf, f_preds[mid]["prediction_scored"].to_numpy(dtype=float), fraction=0.2, ids=ids_f
                    ),
                    "curve": capture_curve(
                        yf, f_preds[mid]["prediction_scored"].to_numpy(dtype=float), fracs, ids=ids_f
                    ),
                }
                for mid in ("B0", "D1", "D2", "D3", "Hybrid-S2a", "Hybrid-S2b")
            },
            "F_references": {
                "random": random_ranking_capture(0.2),
                "perfect": perfect_ranking_capture(yf, 0.2, ids=ids_f),
            },
            "R": {
                mid: value_capture_at_fraction(
                    yr,
                    r_preds[mid]["prediction_scored"].to_numpy(dtype=float),
                    fraction=0.2,
                    ids=r_preds[mid]["msno"].to_numpy(),
                )
                for mid in ("B0-R", "D2-R", "S2a-Full", "S2b-Full", "D2", "D3")
            },
        }
        # Verify B0 ≈ random under fractional ties
        b0_cap = capture[str(L)]["F"]["B0"]["at_20"]["capture"]
        capture[str(L)]["B0_near_random"] = abs(b0_cap - 0.2) < 1e-9

        # Cohorts (F D2 / D3)
        for mid in ("D2", "D3"):
            df = f_preds[mid]
            for month, g in df.groupby(df["acquisition_month"].astype(str)):
                y = g["y_remaining"].to_numpy(dtype=float)
                p = g["prediction_scored"].to_numpy(dtype=float)
                yt = g["total_h180_payments_ntd"].to_numpy(dtype=float)
                obs = g["observed_payments_ntd"].to_numpy(dtype=float)
                err = p - y
                cohorts.append(
                    {
                        "landmark_days": L,
                        "model_id": mid,
                        "acquisition_month": month,
                        "n": int(len(g)),
                        "total_actual_remaining": float(np.sum(y)),
                        "total_predicted_remaining": float(np.sum(p)),
                        "total_actual_h180": float(np.sum(yt)),
                        "total_predicted_h180": float(np.sum(obs + p)),
                        "signed_error_remaining": float(np.sum(err)),
                        "abs_error_remaining": float(np.sum(np.abs(err))),
                        "relative_error_remaining": float(np.sum(err) / np.sum(y)) if np.sum(y) else None,
                        "relative_error_total": float(np.sum(obs + p - yt) / np.sum(yt)) if np.sum(yt) else None,
                    }
                )

        # Observable segments (F D2/D3) — join extra landmark fields not in M4 feature allowlist
        val_F = slice_population(frame, partition="validation", landmark=L, population="F").copy()
        val_F["msno"] = val_F["msno"].astype(str)
        import duckdb as _duckdb

        extra = (
            _duckdb.connect()
            .execute(
                f"""
                SELECT CAST(msno AS VARCHAR) AS msno, landmark_days,
                       n_remaining_payment_events_h180
                FROM read_parquet('{cfg.path("m1c_landmarks_glob")}')
                WHERE temporal_partition='validation' AND landmark_days={L}
                """
            )
            .fetchdf()
        )
        feat = f_preds["D2"][["msno", "landmark_days"]].merge(
            val_F[
                [
                    "msno",
                    "landmark_days",
                    "landmark_lifecycle_state",
                    "observable_plan_days",
                    "observable_is_auto_renew",
                    "remaining_entitlement_days",
                    "structured_comparator_eligible",
                    "last_eligible_payment_amount_ntd",
                    "acquisition_month",
                ]
            ],
            on=["msno", "landmark_days"],
            how="left",
            validate="one_to_one",
        )
        feat = feat.merge(extra, on=["msno", "landmark_days"], how="left", validate="one_to_one")
        y = f_preds["D2"]["y_remaining"].to_numpy(dtype=float)
        pred_d2 = f_preds["D2"]["prediction_scored"].to_numpy(dtype=float)
        pred_d3 = f_preds["D3"]["prediction_scored"].to_numpy(dtype=float)
        total_sse_d2 = float(np.sum((pred_d2 - y) ** 2))
        bands = feat["remaining_entitlement_days"].map(_entitlement_band).to_numpy()
        seg_L: dict[str, Any] = {"D2": {}, "D3_minus_D2_sse": {}}
        for band in sorted(set(bands)):
            mask = bands == band
            seg_L["D2"][band] = _segment_metrics(y, pred_d2, mask, total_sse_d2)
            # contribution to D2-D3 SSE difference
            sse_d2 = float(np.sum((pred_d2[mask] - y[mask]) ** 2)) if mask.any() else 0.0
            sse_d3 = float(np.sum((pred_d3[mask] - y[mask]) ** 2)) if mask.any() else 0.0
            seg_L["D3_minus_D2_sse"][band] = {
                "delta_sse_D2_minus_D3": sse_d2 - sse_d3,
                "n": int(mask.sum()),
            }
        # lifecycle / expire / structured
        for level in feat["landmark_lifecycle_state"].dropna().unique():
            mask = feat["landmark_lifecycle_state"].to_numpy() == level
            seg_L.setdefault("lifecycle", {})[str(level)] = _segment_metrics(y, pred_d2, mask, total_sse_d2)
        for level in feat["structured_comparator_eligible"].dropna().unique():
            mask = feat["structured_comparator_eligible"].to_numpy() == level
            seg_L.setdefault("structured", {})[str(level)] = _segment_metrics(y, pred_d2, mask, total_sse_d2)
        for level in feat["observable_is_auto_renew"].dropna().unique():
            mask = feat["observable_is_auto_renew"].to_numpy() == level
            seg_L.setdefault("auto_renew", {})[str(level)] = _segment_metrics(y, pred_d2, mask, total_sse_d2)
        mask_r0 = feat["remaining_entitlement_days"].to_numpy(dtype=float) == 0
        seg_L["expire_at_landmark"] = {
            "r_eq_0": _segment_metrics(y, pred_d2, mask_r0, total_sse_d2),
            "r_gt_0": _segment_metrics(y, pred_d2, ~mask_r0, total_sse_d2),
        }
        segments_obs[str(L)] = seg_L

        # Retrospective
        zero = y == 0
        segments_retro[str(L)] = {
            "zero_remaining": _segment_metrics(y, pred_d2, zero, total_sse_d2),
            "positive_remaining": _segment_metrics(y, pred_d2, ~zero, total_sse_d2),
        }
        n_pay = feat["n_remaining_payment_events_h180"].to_numpy()
        for k in (0, 1, 2, 3, 4):
            if k < 4:
                mask = n_pay == k
                key = f"n_pay_eq_{k}"
            else:
                mask = n_pay >= 4
                key = "n_pay_ge_4"
            segments_retro[str(L)][key] = _segment_metrics(y, pred_d2, mask.astype(bool), total_sse_d2)
        # extremes
        q99 = np.quantile(y, 0.99)
        segments_retro[str(L)]["extreme_top_1pct_Y"] = _segment_metrics(y, pred_d2, y >= q99, total_sse_d2)

        # Error concentration
        conc[str(L)] = {}
        for mid in ("D2", "D3", "D2-R", "S2a-Full", "S2b-Full"):
            if mid in f_preds:
                conc[str(L)][mid] = _error_concentration(
                    yf, f_preds[mid]["prediction_scored"].to_numpy(dtype=float), ids_f
                )
            else:
                conc[str(L)][mid] = _error_concentration(
                    yr,
                    r_preds[mid]["prediction_scored"].to_numpy(dtype=float),
                    r_preds[mid]["msno"].to_numpy(),
                )

        # D3 occurrence by population
        d3 = f_preds["D3"]
        q = d3["q_hat"].to_numpy(dtype=float)
        z = d3["z_actual"].to_numpy(dtype=float)
        for pop, mask in (
            ("F", np.ones(len(d3), dtype=bool)),
            ("R", d3["in_R"].astype(bool).to_numpy()),
            ("S", d3["in_S"].astype(bool).to_numpy()),
            ("F_minus_S", ~d3["in_S"].astype(bool).to_numpy()),
        ):
            qq, zz = q[mask], z[mask]
            row = {
                "n": int(mask.sum()),
                "positive_rate": float(np.mean(zz)),
                "mean_q": float(np.mean(qq)),
                "brier": float(brier_score_loss(zz, qq)),
                "mean_prob_gap": float(np.mean(qq) - np.mean(zz)),
            }
            if zz.min() < zz.max():
                row["roc_auc"] = float(roc_auc_score(zz, qq))
                row["log_loss"] = float(log_loss(zz, np.clip(qq, 1e-15, 1 - 1e-15)))
            else:
                row["roc_auc"] = None
                row["log_loss"] = None
            d3_clf.setdefault(str(L), {})[pop] = row

        # S2a decomposition
        s2a = pd.read_parquet(cfg.path("d2_interim_dir") / f"val_predictions_L{L}_S2a_Full.parquet")
        s2a["msno"] = s2a["msno"].astype(str)
        labeled = attach_observed_scenarios(
            attach_survival_labels(r_keys[["msno", "landmark_days"]].merge(val_R, on=["msno", "landmark_days"], how="left"), str(cfg.path("m3a_survival_customers")))
        )
        # align to r_keys
        lab = r_keys[["msno"]].merge(labeled[["msno", "scenario_Z", "scenario_k"]], on="msno", how="left")
        s2a_m = r_keys[["msno"]].merge(s2a[["msno", "m0_hat", "m1_hat", "sD_hat"]], on="msno", how="left")
        m0 = s2a_m["m0_hat"].to_numpy(dtype=float)
        m1 = s2a_m["m1_hat"].to_numpy(dtype=float)
        g = m1 - m0
        s_full = s2a_m["sD_hat"].to_numpy(dtype=float)
        z_obs = lab["scenario_Z"].to_numpy(dtype=float)

        # M3 matrices for Temporal/KM terminal survival (authoritative; avoids g≈0 division)
        keys_s, S_mat, _ = load_validation_survival_matrix(cfg.path("m3_corrected_interim"), landmark=L, spec="full")
        keys_t, S_tmat, _ = load_validation_survival_matrix(cfg.path("m3_corrected_interim"), landmark=L, spec="temporal")
        al = r_keys[["msno", "landmark_days"]].merge(
            keys_s[["msno", "landmark_days", "row_index"]], on=["msno", "landmark_days"], how="left"
        )
        S_f = S_mat[al["row_index"].astype(int).to_numpy()]
        al_t = r_keys[["msno", "landmark_days"]].merge(
            keys_t[["msno", "landmark_days", "row_index"]], on=["msno", "landmark_days"], how="left"
        )
        S_tm = S_tmat[al_t["row_index"].astype(int).to_numpy()]
        D = residual_max_day(L)
        from customer_intelligence.m4.survival_join import load_km_survival

        km = load_km_survival(cfg.path("m3a_artifacts_dir"), L)
        s_temp = S_tm[:, D]
        s_km = np.full(len(s_full), float(km[D]))
        s2a_decomp[str(L)] = s2a_probability_decomposition(
            yr, z_obs, m0, m1, {"Full": s_full, "Temporal": s_temp, "KM": s_km}
        )

        # Weighted Brier + terminal
        wb = {}
        for name, s in (("Full", s_full), ("Temporal", s_temp), ("KM", s_km)):
            wb[name] = weighted_brier(s, z_obs, g)
        # Build Y matrix for MDB: Y(d)=1[U>d]
        Ymat = np.zeros_like(S_f)
        for i, row in lab.iterrows():
            # lab index may not align — use positional via merge order
            pass
        # Recompute from labeled aligned
        U = []
        survived = []
        lab2 = r_keys[["msno"]].merge(
            labeled[["msno", "event_indicator", "residual_duration_days", "scenario_Z"]], on="msno", how="left"
        )
        for _, row in lab2.iterrows():
            if int(row["event_indicator"]) == 1:
                U.append(float(row["residual_duration_days"]))
                survived.append(False)
            else:
                U.append(np.nan)
                survived.append(True)
        U = np.asarray(U)
        for d in range(D + 1):
            for i in range(len(U)):
                if survived[i]:
                    Ymat[i, d] = 1.0
                else:
                    Ymat[i, d] = 1.0 if U[i] > d else 0.0
        mdb_full = float(np.mean((S_f - Ymat) ** 2))
        mdb_temp = float(np.mean((S_tm - Ymat) ** 2))
        term_brier_full = float(np.mean((S_f[:, D] - z_obs) ** 2))
        term_brier_temp = float(np.mean((S_tm[:, D] - z_obs) ** 2))
        bounds = [30, 60, 90, 120] if L == 30 else [30, 60, 90]
        bound_brier = {"Full": {}, "Temporal": {}}
        for d in bounds:
            y_d = np.array(
                [1.0 if survived[i] or (np.isfinite(U[i]) and U[i] > d) else 0.0 for i in range(len(U))]
            )
            bound_brier["Full"][str(d)] = float(np.mean((S_f[:, d] - y_d) ** 2))
            bound_brier["Temporal"][str(d)] = float(np.mean((S_tm[:, d] - y_d) ** 2))

        survival_vs_mon[str(L)] = {
            "mean_daily_brier": {"Full": mdb_full, "Temporal": mdb_temp},
            "terminal_brier": {"Full": term_brier_full, "Temporal": term_brier_temp},
            "boundary_brier": bound_brier,
            "weighted_brier": wb,
            "s2a_rmse": {
                "Full": s2a_decomp[str(L)]["sources"]["Full"]["rmse"],
                "Temporal": s2a_decomp[str(L)]["sources"]["Temporal"]["rmse"],
                "KM": s2a_decomp[str(L)]["sources"]["KM"]["rmse"],
            },
        }

        # S2b decomp
        s2b = pd.read_parquet(cfg.path("d2_interim_dir") / f"val_predictions_L{L}_S2b_Full.parquet")
        s2b["msno"] = s2b["msno"].astype(str)
        s2b_m = r_keys[["msno"]].merge(s2b, on="msno", how="left")
        K = 5 if L == 30 else 4
        m_k = np.column_stack([s2b_m[f"m_k{k}"].to_numpy(dtype=float) for k in range(1, K + 1)])
        pi_f = np.column_stack([s2b_m[f"pi_k{k}"].to_numpy(dtype=float) for k in range(1, K + 1)])
        # Reconstruct Temporal/KM pi from frozen inference already done — use ensure output
        # Approximate: reload from marginalize results stored? Recompute via ensure already wrote preds;
        # recover pi from model for Temporal
        from customer_intelligence.m4.io_util import load_joblib
        from customer_intelligence.m4.conditional_gbr import marginalize_s2b

        model = load_joblib(cfg.path("d2_interim_dir") / f"s2b_model_L{L}.joblib")
        prep = load_joblib(cfg.path("d2_interim_dir") / f"s2b_prep_L{L}.joblib")
        fr = r_keys[["msno", "landmark_days"]].merge(val_R, on=["msno", "landmark_days"], how="left")
        pi_t = marginalize_s2b(model, prep, fr, S_tm)["pi"]
        pi_k = marginalize_s2b(model, prep, fr, None, km_curve=km)["pi"]
        k_obs = lab["scenario_k"].to_numpy(dtype=int)
        s2b_decomp[str(L)] = s2b_probability_decomposition(
            yr, k_obs, m_k, {"Full": pi_f, "Temporal": pi_t, "KM": pi_k}
        )

        # Expiration case study
        r_arr = r_keys[["msno"]].merge(
            val_R[["msno", "remaining_entitlement_days"]], on="msno", how="left"
        )["remaining_entitlement_days"].to_numpy(dtype=float)
        expire_case[str(L)] = {}
        for name, mask in (("r_eq_0", r_arr == 0), ("r_gt_0", r_arr > 0)):
            expire_case[str(L)][name] = {
                "n": int(mask.sum()),
                "share": float(mask.mean()),
                "S2a-Full": {
                    "rmse": float(np.sqrt(np.mean((r_preds["S2a-Full"]["prediction_scored"].to_numpy(dtype=float)[mask] - yr[mask]) ** 2))),
                    "mae": float(np.mean(np.abs(r_preds["S2a-Full"]["prediction_scored"].to_numpy(dtype=float)[mask] - yr[mask]))),
                    "mean_signed_error": float(np.mean(r_preds["S2a-Full"]["prediction_scored"].to_numpy(dtype=float)[mask] - yr[mask])),
                    "mean_pred": float(np.mean(r_preds["S2a-Full"]["prediction_scored"].to_numpy(dtype=float)[mask])),
                    "mean_actual": float(np.mean(yr[mask])),
                },
                "D2-R": {
                    "rmse": float(np.sqrt(np.mean((r_preds["D2-R"]["prediction_scored"].to_numpy(dtype=float)[mask] - yr[mask]) ** 2))),
                    "mean_signed_error": float(np.mean(r_preds["D2-R"]["prediction_scored"].to_numpy(dtype=float)[mask] - yr[mask])),
                },
                "S2b-Full": {
                    "rmse": float(np.sqrt(np.mean((r_preds["S2b-Full"]["prediction_scored"].to_numpy(dtype=float)[mask] - yr[mask]) ** 2))),
                },
                "terminal_cal_gap_Full": float(np.mean(s_full[mask]) - np.mean(z_obs[mask])),
                "terminal_cal_gap_Temporal": float(np.mean(s_temp[mask]) - np.mean(z_obs[mask])),
                "terminal_brier_Full": float(np.mean((s_full[mask] - z_obs[mask]) ** 2)),
                "terminal_brier_Temporal": float(np.mean((s_temp[mask] - z_obs[mask]) ** 2)),
                "weighted_brier_Full": weighted_brier(s_full[mask], z_obs[mask], g[mask]),
                "weighted_brier_Temporal": weighted_brier(s_temp[mask], z_obs[mask], g[mask]),
                "mean_g": float(np.mean(g[mask])),
            }
            # subset decomp contribution to Full-Temporal SSE gap
            e_pf = (s_full[mask] - z_obs[mask]) * g[mask]
            e_pt = (s_temp[mask] - z_obs[mask]) * g[mask]
            e_mon = (m0[mask] + z_obs[mask] * g[mask]) - yr[mask]
            sse_f = float(np.sum((m0[mask] + s_full[mask] * g[mask] - yr[mask]) ** 2))
            sse_t = float(np.sum((m0[mask] + s_temp[mask] * g[mask] - yr[mask]) ** 2))
            expire_case[str(L)][name]["sse_full_minus_temporal"] = sse_f - sse_t

    # Cross-landmark primary #5
    # Align F D2 L30 and L60 by msno
    d2_30 = f_preds_by_L[30]["D2"].sort_values("msno").reset_index(drop=True)
    d2_60 = f_preds_by_L[60]["D2"].sort_values("msno").reset_index(drop=True)
    if not np.array_equal(d2_30["msno"].to_numpy(), d2_60["msno"].to_numpy()):
        raise RuntimeError("F customers differ across landmarks")
    pop_checks["identical_F_across_landmarks"] = True
    cross = cross_landmark_d2_bootstrap(
        d2_30["y_remaining"].to_numpy(dtype=float),
        d2_30["prediction_scored"].to_numpy(dtype=float),
        d2_60["y_remaining"].to_numpy(dtype=float),
        d2_60["prediction_scored"].to_numpy(dtype=float),
        baseline_mse_30=float(baselines["landmarks"]["30"]["validation"]["B0"]["mse"]),
        baseline_mse_60=float(baselines["landmarks"]["60"]["validation"]["B0"]["mse"]),
        n_boot=n_boot,
        seed=seed + 999,
    )
    cross["label"] = "D2 L60 vs D2 L30 on identical F"
    cross["family"] = "primary"
    primary_boot.append(
        {
            "label": cross["label"],
            "comparison": "D2_L60_vs_D2_L30",
            "population": "F",
            "family": "primary",
            "delta_rmse_point": cross["delta_rmse_L60_minus_L30"]["point"],
            "bootstrap_mean": cross["delta_rmse_L60_minus_L30"]["bootstrap_mean"],
            "bootstrap_se": cross["delta_rmse_L60_minus_L30"]["bootstrap_se"],
            "ci95_low": cross["delta_rmse_L60_minus_L30"]["ci95_low"],
            "ci95_high": cross["delta_rmse_L60_minus_L30"]["ci95_high"],
            "ci_contains_zero": cross["delta_rmse_L60_minus_L30"]["ci_contains_zero"],
            "mse_reduction": cross["mse_reduction"],
            "skill_change": cross["skill_change"],
        }
    )

    # Upstream reconciliation
    up_r = json.loads((cfg.path("d2_artifacts_dir") / "validation_comparison_R.json").read_text())
    up_f = json.loads((cfg.path("d2_artifacts_dir") / "validation_comparison_F.json").read_text())
    recon_issues = reconcile_upstream(
        {"R": table_r, "F": table_f},
        {"R": up_r, "F": up_f},
        rtol=float(analysis["metric_rtol"]),
        atol=float(analysis["metric_atol"]),
    )

    # Seed reproducibility check (tiny)
    y_check = f_preds_by_L[30]["D2"]["y_remaining"].to_numpy(dtype=float)
    a_check = f_preds_by_L[30]["D2"]["prediction_scored"].to_numpy(dtype=float)
    b_check = f_preds_by_L[30]["B0"]["prediction_scored"].to_numpy(dtype=float)
    r1 = paired_delta_rmse_bootstrap(y_check, a_check, b_check, n_boot=50, seed=12345)
    r2 = paired_delta_rmse_bootstrap(y_check, a_check, b_check, n_boot=50, seed=12345)
    seed_ok = r1["ci95_low"] == r2["ci95_low"] and r1["ci95_high"] == r2["ci95_high"]

    # Figures
    fig_f_rmse_skill(table_f, figdir / "01_f_rmse_skill.png")
    fig_bootstrap_forest([r for r in primary_boot if "ci95_low" in r], figdir / "02_primary_bootstrap_forest.png")
    fig_calibration(
        {m: calibration["30"]["F"][m]["groups"] for m in ("D2", "D3")},
        figdir / "03_calibration_F_L30.png",
        "F H180 monetary calibration L30",
    )
    fig_capture_curves(
        {m: capture["30"]["F"][m]["curve"] for m in ("B0", "D2", "D3")},
        figdir / "04_value_capture_F_L30.png",
        "F H180 Value Capture curves L30",
    )
    fig_cohort_errors(cohorts, figdir / "05_cohort_signed_errors_D2.png")
    fig_error_concentration(conc["30"], figdir / "06_error_concentration_L30.png")
    fig_r_comparison(table_r, figdir / "07_r_survival_conditioned.png")
    fig_full_vs_temporal(s2a_decomp, figdir / "08_full_vs_temporal_decomp.png")
    fig_expire_case(expire_case, figdir / "09_expire_at_landmark.png")
    fig_h150_s1(table_s150, figdir / "10_s_h150_renewal.png")

    write_json(art / "table_F_H180.json", table_f)
    write_json(art / "table_R_H180.json", table_r)
    write_json(art / "table_S_H180.json", table_s180)
    write_json(art / "table_S_H150.json", table_s150)
    write_json(art / "sensitivity_R.json", sens_r)
    write_json(art / "bootstrap_primary.json", primary_boot)
    write_json(art / "bootstrap_secondary.json", secondary_boot)
    write_json(art / "bootstrap_exploratory.json", exploratory_boot)
    write_json(art / "cross_landmark_d2.json", cross)
    write_json(art / "calibration.json", calibration)
    write_json(art / "value_capture.json", capture)
    write_json(art / "cohorts.json", cohorts)
    write_json(art / "segments_observable.json", segments_obs)
    write_json(art / "segments_retrospective.json", segments_retro)
    write_json(art / "error_concentration.json", conc)
    write_json(art / "d3_occurrence_by_population.json", d3_clf)
    write_json(art / "s2a_probability_decomposition.json", s2a_decomp)
    write_json(art / "s2b_probability_decomposition.json", s2b_decomp)
    write_json(art / "survival_vs_monetary.json", survival_vs_mon)
    write_json(art / "expire_landmark_case_study.json", expire_case)
    write_json(art / "population_checks.json", pop_checks)
    write_json(art / "upstream_reconciliation.json", {"issues": recon_issues, "n_issues": len(recon_issues)})
    write_json(
        art / "run_environment.json",
        {"python": sys.version, "platform": platform.platform(), "numpy": np.__version__, "pandas": pd.__version__},
    )

    elapsed = time.perf_counter() - t0
    summary = {
        "milestone": "M4.E",
        "status": "complete",
        "elapsed_seconds": elapsed,
        "bootstrap_replicates": n_boot,
        "bootstrap_seed": seed,
        "seed_reproducibility_ok": seed_ok,
        "population_checks_ok": all(v.get("counts_ok", True) for k, v in pop_checks.items() if k in ("30", "60")),
        "upstream_rmse_issues": len(recon_issues),
        "n_figures": 10,
        "artifacts_dir": str(art),
    }
    write_json(art / "m4_e_run_summary.json", summary)
    return summary
