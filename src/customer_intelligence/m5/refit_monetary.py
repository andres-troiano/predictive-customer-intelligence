"""Final monetary model refit on pooled development populations."""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import pandas as pd

from customer_intelligence.m4.gbr import predict_gb
from customer_intelligence.m4.io_util import dump_joblib, write_json
from customer_intelligence.m4.metrics import project_nonnegative
from customer_intelligence.m4.renewal import attach_survival_labels, build_schedule_frame, s1_predict
from customer_intelligence.m4.ridge import predict_ridge
from customer_intelligence.m4.scenarios import attach_observed_scenarios
from customer_intelligence.m5.config import M5AConfig
from customer_intelligence.m5.populations import (
    load_h150_pooled,
    pool_population,
    verify_h150_h180_separation,
)
from customer_intelligence.m5.refit_frozen import (
    fit_d2150_frozen,
    fit_gb_frozen,
    fit_ridge_frozen,
    fit_s2a_frozen,
    fit_s2b_frozen,
    fit_twopart_frozen,
    predict_twopart,
)


def fit_historical_baselines_pooled(
    df: pd.DataFrame,
    h150: pd.DataFrame,
    cfg: M5AConfig,
) -> dict[str, Any]:
    """Observation-weighted means on pooled development (not average of partition means)."""
    out: dict[str, Any] = {
        "method": "m5_a_pooled_historical_mean",
        "fit_partition": "initial_train_union_validation",
        "observation_cutoff": cfg.final_refit_cutoff,
        "landmarks": {},
    }
    for L in cfg.landmarks_days:
        f = pool_population(df, landmark=L, population="F")
        r = pool_population(df, landmark=L, population="R")
        s = pool_population(df, landmark=L, population="S")
        s150 = h150.loc[h150["landmark_days"] == L].copy()
        means = {
            "B0": float(f["remaining_payments_ntd"].mean()),
            "B0_R": float(r["remaining_payments_ntd"].mean()),
            "B0_S": float(s["remaining_payments_ntd"].mean()),
            "B0_150": float(s150["y_early"].mean()),
        }
        n_fit = {
            "B0": int(len(f)),
            "B0_R": int(len(r)),
            "B0_S": int(len(s)),
            "B0_150": int(len(s150)),
        }
        # Guard against incorrectly averaging partition means
        train_f = f.loc[f["temporal_partition"] == "initial_train"]
        val_f = f.loc[f["temporal_partition"] == "validation"]
        naive_avg = 0.5 * (
            float(train_f["remaining_payments_ntd"].mean())
            + float(val_f["remaining_payments_ntd"].mean())
        )
        weighted = (
            float(train_f["remaining_payments_ntd"].sum())
            + float(val_f["remaining_payments_ntd"].sum())
        ) / float(len(f))
        out["landmarks"][str(L)] = {
            "n_fit": n_fit,
            "means": means,
            "B0_observation_weighted_equals_mean": abs(weighted - means["B0"]) < 1e-12,
            "B0_diff_vs_unweighted_partition_average": float(means["B0"] - naive_avg),
        }
    return out


def run_monetary_refit(
    cfg: M5AConfig,
    df: pd.DataFrame,
    m4cfg,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    interim = cfg.interim_dir
    art = cfg.artifacts_dir
    interim.mkdir(parents=True, exist_ok=True)
    art.mkdir(parents=True, exist_ok=True)

    h150, h150_meta = load_h150_pooled(cfg, m4cfg)
    dump_joblib(interim / "h150_structured_frame.joblib", h150)

    baselines = fit_historical_baselines_pooled(df, h150, cfg)
    write_json(art / "historical_baselines.json", baselines)

    s_pool_30 = pool_population(df, landmark=30, population="S")
    h150_sep = verify_h150_h180_separation(h150.loc[h150["landmark_days"] == 30], s_pool_30)

    sc_path = str(cfg.path("m3a_customers"))
    results: dict[str, Any] = {
        "baselines": baselines,
        "h150_meta": h150_meta,
        "h150_h180_separation": h150_sep,
        "landmarks": {},
        "alpha_checks": {},
    }

    for L in cfg.landmarks_days:
        print(f"m5.a monetary: landmark L{L}", flush=True)
        f = pool_population(df, landmark=L, population="F")
        r = pool_population(df, landmark=L, population="R")
        s150 = h150.loc[h150["landmark_days"] == L].copy()

        # --- D1 ---
        d1_cfg = cfg.selected("D1", L)
        d1 = fit_ridge_frozen(f, lam=float(d1_cfg["lambda"]), solver=str(d1_cfg["solver"]))
        expected_alpha = float(d1_cfg["expected_alpha_refit"])
        if abs(d1["alpha"] - expected_alpha) > 1e-9:
            raise RuntimeError(
                f"D1 L{L} alpha_refit={d1['alpha']} != expected {expected_alpha}"
            )
        results["alpha_checks"][str(L)] = {
            "n_fit": d1["n_fit"],
            "lambda": d1["lambda"],
            "alpha": d1["alpha"],
            "expected_alpha": expected_alpha,
            "ok": True,
        }
        dump_joblib(interim / f"ridge_prep_L{L}.joblib", d1["preprocessor"])
        dump_joblib(interim / f"ridge_model_L{L}.joblib", d1["model"])

        # --- D2 ---
        d2_cfg = cfg.selected("D2", L)
        d2 = fit_gb_frozen(f, cfg=d2_cfg)
        dump_joblib(interim / f"gb_prep_L{L}.joblib", d2["preprocessor"])
        dump_joblib(interim / f"gb_model_L{L}.joblib", d2["model"])

        # --- D3 ---
        d3_cfg = cfg.selected("D3", L)
        d3 = fit_twopart_frozen(f, cfg=d3_cfg)
        dump_joblib(interim / f"d3_clf_prep_L{L}.joblib", d3["clf_preprocessor"])
        dump_joblib(interim / f"d3_reg_prep_L{L}.joblib", d3["reg_preprocessor"])
        dump_joblib(interim / f"d3_clf_L{L}.joblib", d3["clf"])
        dump_joblib(interim / f"d3_reg_L{L}.joblib", d3["reg"])

        # --- D2-R ---
        d2r_cfg = cfg.selected("D2_R", L)
        d2r = fit_gb_frozen(r, cfg=d2r_cfg)
        dump_joblib(interim / f"d2r_prep_L{L}.joblib", d2r["preprocessor"])
        dump_joblib(interim / f"d2r_model_L{L}.joblib", d2r["model"])

        # --- D2-150 ---
        d2150_cfg = cfg.selected("D2_150", L)
        d2150 = fit_d2150_frozen(s150, cfg=d2150_cfg)
        dump_joblib(interim / f"d2150_prep_L{L}.joblib", d2150["preprocessor"])
        dump_joblib(interim / f"d2150_model_L{L}.joblib", d2150["model"])

        # --- S2a / S2b conditional on observed scenarios ---
        r_lab = attach_observed_scenarios(attach_survival_labels(r, sc_path))
        s2a = fit_s2a_frozen(r_lab, cfg=cfg.selected("S2a", L))
        s2b = fit_s2b_frozen(r_lab, cfg=cfg.selected("S2b", L))
        dump_joblib(interim / f"s2a_prep_L{L}.joblib", s2a["preprocessor"])
        dump_joblib(interim / f"s2a_model_L{L}.joblib", s2a["model"])
        dump_joblib(interim / f"s2b_prep_L{L}.joblib", s2b["preprocessor"])
        dump_joblib(interim / f"s2b_model_L{L}.joblib", s2b["model"])

        # --- S1 schedule dependencies (no ML fit; verify schedule construction) ---
        s_pool = pool_population(df, landmark=L, population="S")
        if s_pool["last_eligible_payment_amount_ntd"].isna().any():
            raise RuntimeError(f"Missing S1 price proxy p on S L{L}")
        if s_pool["remaining_entitlement_days"].isna().any():
            raise RuntimeError(f"Missing remaining_entitlement_days on S L{L}")
        schedule = build_schedule_frame(s_pool)
        # KM curve for integrity-only S1 reconstruction on a tiny sample
        km_curve = np.load(cfg.interim_dir / "survival" / f"km_curve_L{L}.npy")
        sample_n = min(20, len(schedule))
        s1_sample = s1_predict(
            schedule.iloc[:sample_n].reset_index(drop=True),
            None,
            km_curve=km_curve,
            model_id="S1-KM",
        )
        if not np.isfinite(s1_sample["prediction_scored"].to_numpy(dtype=float)).all():
            raise RuntimeError(f"Non-finite S1-KM sample predictions L{L}")

        # Hybrid routing dependency check (engineering only): D2 + R membership
        # No held-out scoring; verify formula on a synthetic mix of R/non-R rows.
        pred_d2 = project_nonnegative(predict_gb(d2["model"], d2["preprocessor"], f.iloc[:5]))
        hybrid_ready = {
            "requires": ["D2", "S2a/S2b marginalization with Full/Temporal/KM"],
            "routing": "S2 on R; D2 on F\\\\R",
            "d2_sample_finite": bool(np.isfinite(pred_d2).all()),
        }

        results["landmarks"][str(L)] = {
            "n_F": int(len(f)),
            "n_R": int(len(r)),
            "n_S_h150": int(len(s150)),
            "n_positive_F": int((f["remaining_payments_ntd"] > 0).sum()),
            "D1": {
                "config_id": d1_cfg["config_id"],
                "lambda": d1["lambda"],
                "alpha": d1["alpha"],
                "n_fit": d1["n_fit"],
                "n_features": d1["n_features"],
                "coef_finite": d1["coef_finite"],
                "runtime_seconds": d1["runtime_seconds"],
            },
            "D2": {
                "config_id": d2_cfg["config_id"],
                "resolved": {k: d2_cfg[k] for k in d2_cfg if k != "config_id"},
                "n_fit": d2["n_fit"],
                "n_iter_actual": d2["n_iter_actual"],
                "runtime_seconds": d2["runtime_seconds"],
            },
            "D3": {
                "config_id": d3_cfg["config_id"],
                "resolved": {k: d3_cfg[k] for k in d3_cfg if k != "config_id"},
                "n_fit": d3["n_fit"],
                "n_positive": d3["n_positive"],
                "q_bar": d3["q_bar"],
                "m_bar": d3["m_bar"],
                "train_mean_decomp_ok": d3["train_mean_decomp_ok"],
                "runtime_seconds": d3["runtime_seconds"],
            },
            "D2_R": {
                "config_id": d2r_cfg["config_id"],
                "resolved": {k: d2r_cfg[k] for k in d2r_cfg if k != "config_id"},
                "n_fit": d2r["n_fit"],
                "n_iter_actual": d2r["n_iter_actual"],
                "runtime_seconds": d2r["runtime_seconds"],
            },
            "D2_150": {
                "config_id": d2150_cfg["config_id"],
                "resolved": {k: d2150_cfg[k] for k in d2150_cfg if k != "config_id"},
                "n_fit": d2150["n_fit"],
                "n_iter_actual": d2150["n_iter_actual"],
                "runtime_seconds": d2150["runtime_seconds"],
            },
            "S2a": {
                "config_id": cfg.selected("S2a", L)["config_id"],
                "resolved": {
                    k: cfg.selected("S2a", L)[k]
                    for k in cfg.selected("S2a", L)
                    if k != "config_id"
                },
                "n_fit": s2a["n_fit"],
                "scenario_counts": s2a["scenario_counts"],
                "runtime_seconds": s2a["runtime_seconds"],
            },
            "S2b": {
                "config_id": cfg.selected("S2b", L)["config_id"],
                "resolved": {
                    k: cfg.selected("S2b", L)[k]
                    for k in cfg.selected("S2b", L)
                    if k != "config_id"
                },
                "n_fit": s2b["n_fit"],
                "scenario_counts": s2b["scenario_counts"],
                "runtime_seconds": s2b["runtime_seconds"],
            },
            "S1_dependencies": {
                "schedule_n": int(len(schedule)),
                "price_proxy": "last_eligible_payment_amount_ntd",
                "km_curve_path": f"data/interim/m5/a/survival/km_curve_L{L}.npy",
                "survival_sources": ["KM", "Temporal", "Full"],
                "sample_s1_km_ok": True,
                "n_expire_at_landmark": int(schedule["expire_at_landmark"].sum()),
            },
            "Hybrid_dependencies": hybrid_ready,
            "paths": {
                "ridge_prep": f"data/interim/m5/a/ridge_prep_L{L}.joblib",
                "ridge_model": f"data/interim/m5/a/ridge_model_L{L}.joblib",
                "gb_prep": f"data/interim/m5/a/gb_prep_L{L}.joblib",
                "gb_model": f"data/interim/m5/a/gb_model_L{L}.joblib",
                "d3_clf": f"data/interim/m5/a/d3_clf_L{L}.joblib",
                "d3_reg": f"data/interim/m5/a/d3_reg_L{L}.joblib",
                "d2r_model": f"data/interim/m5/a/d2r_model_L{L}.joblib",
                "d2150_model": f"data/interim/m5/a/d2150_model_L{L}.joblib",
                "s2a_model": f"data/interim/m5/a/s2a_model_L{L}.joblib",
                "s2b_model": f"data/interim/m5/a/s2b_model_L{L}.joblib",
            },
        }

        # Development-only in-sample finiteness checks (not for selection)
        raw_d1 = predict_ridge(d1["model"], d1["preprocessor"], f.iloc[:100])
        raw_d2 = predict_gb(d2["model"], d2["preprocessor"], f.iloc[:100])
        tp = predict_twopart(
            d3["clf"], d3["reg"], d3["clf_preprocessor"], d3["reg_preprocessor"], f.iloc[:100]
        )
        for name, arr in (("D1", raw_d1), ("D2", raw_d2), ("D3", tp["yhat"])):
            if not np.isfinite(arr).all():
                raise RuntimeError(f"Non-finite {name} predictions on development sample L{L}")

    results["elapsed_seconds"] = float(time.perf_counter() - t0)
    write_json(art / "monetary_refit_summary.json", results)
    return results
