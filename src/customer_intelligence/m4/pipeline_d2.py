"""M4.D2 pipeline: D2-R, S2a/S2b, sensitivity, hybrids, D1 corrections."""

from __future__ import annotations

import json
import platform
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from customer_intelligence.m4.conditional_gbr import (
    marginalize_s2a,
    marginalize_s2b,
    run_d2r_grid,
    run_s2a_grid,
    run_s2b_grid,
)
from customer_intelligence.m4.config_d2 import M4D2Config
from customer_intelligence.m4.d1_addendum import run_d1_addendum
from customer_intelligence.m4.data import connect, load_development_landmarks, reconcile_populations, slice_population
from customer_intelligence.m4.gbr import predict_gb
from customer_intelligence.m4.io_util import dump_joblib, ensure_dirs, load_joblib, write_json, write_parquet
from customer_intelligence.m4.m3_alignment_verify import run_m3_alignment_verification
from customer_intelligence.m4.metrics import monetary_metrics, project_nonnegative
from customer_intelligence.m4.renewal import attach_survival_labels
from customer_intelligence.m4.scenarios import attach_observed_scenarios
from customer_intelligence.m4.survival_join import (
    load_km_survival,
    load_validation_survival_matrix,
    verify_m3_selected_C,
)


def _eval(
    y: np.ndarray,
    pred: np.ndarray,
    *,
    y_tot: np.ndarray,
    obs: np.ndarray,
    months: np.ndarray,
    baseline_mse: float,
    model_id: str,
    L: int,
) -> dict[str, Any]:
    m = monetary_metrics(
        y, pred, y_total=y_tot, observed=obs, acquisition_month=months, baseline_mse=baseline_mse
    )
    m["model_id"] = model_id
    m["landmark_days"] = L
    return m


def _scenario_distribution(df: pd.DataFrame, col: str) -> list[dict[str, Any]]:
    rows = []
    y = df["remaining_payments_ntd"]
    for level, g in df.groupby(col, sort=True):
        yy = g["remaining_payments_ntd"]
        rows.append(
            {
                "scenario": int(level),
                "n": int(len(g)),
                "share": float(len(g) / len(df)),
                "mean_Y": float(yy.mean()),
                "median_Y": float(yy.median()),
                "std_Y": float(yy.std(ddof=0)),
                "zero_remaining_fraction": float((yy == 0).mean()),
            }
        )
    return rows


def run_m4_d2(cfg: M4D2Config) -> dict[str, Any]:
    t_start = time.perf_counter()
    art = cfg.path("artifacts_dir")
    interim = cfg.path("interim_dir")
    ensure_dirs(art, interim, art / "private")

    # --- D1 corrections ---
    d1_add = run_d1_addendum(
        repo_root=cfg.repo_root,
        artifacts_d1=cfg.path("d1_artifacts_dir"),
        interim_d1=cfg.path("d1_interim_dir"),
    )
    write_json(art / "d1_interpretation_addendum.json", d1_add)

    # --- Independent M3 alignment verification ---
    align = run_m3_alignment_verification(
        interim_m3=cfg.path("m3_corrected_interim"),
        survival_customers=cfg.path("m3a_survival_customers"),
        artifacts_out=art,
        do_inference_replay=True,
    )
    if not align.get("all_checks_ok", False):
        raise RuntimeError(
            "M3 survival alignment verification failed; halting S2 work. "
            f"See {art / 'm3_survival_alignment_verification.json'}"
        )

    c_check = verify_m3_selected_C(cfg.path("m3_corrected_artifacts") / "primary_results.json")
    if not c_check["matches_expected"]:
        raise RuntimeError(f"M3 selected C mismatch: {c_check}")
    write_json(art / "m3_C_verification.json", c_check)

    # --- Populations ---
    c1 = cfg.as_c1_bridge()
    con = connect(c1)
    try:
        frame = load_development_landmarks(c1, con)
        recon = reconcile_populations(frame, c1)
    finally:
        con.close()
    write_json(art / "population_reconciliation.json", recon)

    baselines = json.loads((cfg.path("c1_artifacts_dir") / "historical_baselines.json").read_text())
    sc_path = str(cfg.path("m3a_survival_customers"))

    comparison_R: list[dict[str, Any]] = []
    comparison_S: list[dict[str, Any]] = []
    comparison_F: list[dict[str, Any]] = []
    selected: dict[str, Any] = {}
    candidates_all: dict[str, Any] = {}
    scenario_diag: dict[str, Any] = {}
    sensitivity: dict[str, Any] = {}
    conditional_contrasts: dict[str, Any] = {}
    expire_diag: dict[str, Any] = {}
    pairwise: list[dict[str, Any]] = []
    hybrid_identity: dict[str, Any] = {}
    replay: dict[str, Any] = {}
    leakage: dict[str, Any] = {}

    for L in cfg.landmarks_days:
        train_R = slice_population(frame, partition="initial_train", landmark=L, population="R")
        val_R = slice_population(frame, partition="validation", landmark=L, population="R")
        val_S = slice_population(frame, partition="validation", landmark=L, population="S")
        val_F = slice_population(frame, partition="validation", landmark=L, population="F")
        train_R = train_R.reset_index(drop=True)
        val_R = val_R.reset_index(drop=True)

        # Attach survival labels + scenarios (train and val for diagnostics;
        # operational inference must not use val observed scenarios)
        train_R = attach_observed_scenarios(attach_survival_labels(train_R, sc_path))
        val_labeled = attach_observed_scenarios(attach_survival_labels(val_R, sc_path))
        # Keep a clean operational copy without relying on scenario at inference
        val_R_ops = val_R.copy()

        scenario_diag[str(L)] = {
            "train_Z": _scenario_distribution(train_R, "scenario_Z"),
            "train_k": _scenario_distribution(train_R, "scenario_k"),
            "val_Z_retrospective": _scenario_distribution(val_labeled, "scenario_Z"),
            "val_k_retrospective": _scenario_distribution(val_labeled, "scenario_k"),
        }

        # Survival matrices keyed to val_R order
        S_by: dict[str, np.ndarray] = {}
        for spec in ("full", "temporal"):
            keys, S_mat, _checks = load_validation_survival_matrix(
                cfg.path("m3_corrected_interim"), landmark=L, spec=spec
            )
            order = val_R_ops[["msno", "landmark_days"]].copy()
            order["msno"] = order["msno"].astype(str)
            aligned = order.merge(
                keys[["msno", "landmark_days", "row_index"]],
                on=["msno", "landmark_days"],
                how="left",
                validate="one_to_one",
            )
            if aligned["row_index"].isna().any():
                raise RuntimeError(f"Incomplete survival coverage for R L{L} {spec}")
            S_by[spec] = S_mat[aligned["row_index"].astype(int).to_numpy()]
        km = load_km_survival(cfg.path("m3a_artifacts_dir"), L)

        y_va = val_R_ops["remaining_payments_ntd"].to_numpy(dtype=float)
        y_tot = val_R_ops["total_h180_payments_ntd"].to_numpy(dtype=float)
        obs = val_R_ops["observed_payments_ntd"].to_numpy(dtype=float)
        months = val_R_ops["acquisition_month"].to_numpy()
        b0r_mse = float(baselines["landmarks"][str(L)]["validation"]["B0_R"]["mse"])
        mu_b0r = float(baselines["landmarks"][str(L)]["means"]["B0_R"])

        # Frozen F-trained models evaluated on R
        for mid, path in (
            ("B0-R", cfg.path("c1_interim_dir") / f"val_predictions_L{L}_B0_R.parquet"),
            ("D1", cfg.path("c1_interim_dir") / f"val_predictions_L{L}_D1.parquet"),
            ("D2", cfg.path("c1_interim_dir") / f"val_predictions_L{L}_D2.parquet"),
            ("D3", cfg.path("c2_interim_dir") / f"val_predictions_L{L}_D3.parquet"),
        ):
            p = pd.read_parquet(path)
            p["msno"] = p["msno"].astype(str)
            m = val_R_ops[["msno", "landmark_days"]].assign(msno=lambda d: d["msno"].astype(str)).merge(
                p[["msno", "landmark_days", "prediction_scored"]],
                on=["msno", "landmark_days"],
                how="left",
                validate="one_to_one",
            )
            if m["prediction_scored"].isna().any():
                raise RuntimeError(f"Missing {mid} predictions on R L{L}")
            comparison_R.append(
                _eval(
                    y_va,
                    m["prediction_scored"].to_numpy(dtype=float),
                    y_tot=y_tot,
                    obs=obs,
                    months=months,
                    baseline_mse=b0r_mse,
                    model_id=mid,
                    L=L,
                )
            )

        # --- D2-R ---
        d2r = run_d2r_grid(
            train_R,
            val_R_ops,
            grid_cfg=cfg.analysis["gb_grid"],
            learning_rate=float(cfg.analysis["gb_learning_rate"]),
            max_bins=int(cfg.analysis["gb_max_bins"]),
            random_state=int(cfg.analysis["random_state"]),
            rtol=float(cfg.analysis["tie_rtol"]),
            atol=float(cfg.analysis["tie_atol"]),
        )
        dump_joblib(interim / f"d2r_prep_L{L}.joblib", d2r["preprocessor"])
        dump_joblib(
            interim / f"d2r_model_L{L}.joblib",
            d2r["models"][d2r["selected"]["config_id"]],
        )
        raw_d2r = predict_gb(
            d2r["models"][d2r["selected"]["config_id"]], d2r["preprocessor"], val_R_ops
        )
        scored_d2r = project_nonnegative(raw_d2r)
        comparison_R.append(
            _eval(
                y_va, scored_d2r, y_tot=y_tot, obs=obs, months=months, baseline_mse=b0r_mse, model_id="D2-R", L=L
            )
        )
        write_parquet(
            interim / f"val_predictions_L{L}_D2_R.parquet",
            pd.DataFrame(
                {
                    "msno": val_R_ops["msno"].astype(str),
                    "landmark_days": L,
                    "model_id": "D2-R",
                    "prediction_raw": raw_d2r,
                    "prediction_scored": scored_d2r,
                    "y_remaining": y_va,
                }
            ),
        )
        selected[f"D2R_L{L}"] = {k: d2r["selected"][k] for k in d2r["selected"] if k != "validation_metrics_projected"}
        candidates_all[f"D2R_L{L}"] = d2r["candidates"]

        # --- S2a ---
        s2a = run_s2a_grid(
            train_R,
            val_labeled,
            S_by["full"],
            grid_cfg=cfg.analysis["gb_grid"],
            learning_rate=float(cfg.analysis["gb_learning_rate"]),
            max_bins=int(cfg.analysis["gb_max_bins"]),
            random_state=int(cfg.analysis["random_state"]),
            rtol=float(cfg.analysis["tie_rtol"]),
            atol=float(cfg.analysis["tie_atol"]),
        )
        s2a_model = s2a["models"][s2a["selected"]["config_id"]]
        dump_joblib(interim / f"s2a_prep_L{L}.joblib", s2a["preprocessor"])
        dump_joblib(interim / f"s2a_model_L{L}.joblib", s2a_model)
        # Leakage test: operational inference without outcome/scenario columns
        val_leak = val_R_ops.drop(
            columns=[c for c in val_R_ops.columns if c.startswith("scenario_")], errors="ignore"
        )
        out_full = marginalize_s2a(s2a_model, s2a["preprocessor"], val_leak, S_by["full"])
        if not np.allclose(out_full["yhat"], s2a["yhat"]):
            raise RuntimeError("S2a leakage/inference mismatch vs selection path")
        comparison_R.append(
            _eval(
                y_va,
                out_full["yhat"],
                y_tot=y_tot,
                obs=obs,
                months=months,
                baseline_mse=b0r_mse,
                model_id="S2a-Full",
                L=L,
            )
        )
        write_parquet(
            interim / f"val_predictions_L{L}_S2a_Full.parquet",
            pd.DataFrame(
                {
                    "msno": val_R_ops["msno"].astype(str),
                    "landmark_days": L,
                    "model_id": "S2a-Full",
                    "prediction_scored": out_full["yhat"],
                    "m0_hat": out_full["m0"],
                    "m1_hat": out_full["m1"],
                    "sD_hat": out_full["sD"],
                    "y_remaining": y_va,
                }
            ),
        )
        selected[f"S2a_L{L}"] = {
            k: s2a["selected"][k] for k in s2a["selected"] if k != "validation_metrics_projected"
        }
        candidates_all[f"S2a_L{L}"] = s2a["candidates"]

        # Sensitivity S2a
        sens_L: dict[str, Any] = {}
        for name, Ssrc, km_c in (
            ("S2a-Temporal", S_by["temporal"], None),
            ("S2a-KM", None, km),
        ):
            o = marginalize_s2a(s2a_model, s2a["preprocessor"], val_leak, Ssrc, km_curve=km_c)
            # Conditional amounts identical
            if not (np.allclose(o["m0"], out_full["m0"]) and np.allclose(o["m1"], out_full["m1"])):
                raise RuntimeError(f"{name} changed conditional monetary predictions")
            sens_L[name] = _eval(
                y_va, o["yhat"], y_tot=y_tot, obs=obs, months=months, baseline_mse=b0r_mse, model_id=name, L=L
            )
            write_parquet(
                interim / f"val_predictions_L{L}_{name.replace('-', '_')}.parquet",
                pd.DataFrame(
                    {
                        "msno": val_R_ops["msno"].astype(str),
                        "landmark_days": L,
                        "model_id": name,
                        "prediction_scored": o["yhat"],
                        "y_remaining": y_va,
                    }
                ),
            )
        # Identity: Y_Full - Y_Temporal = (S_F - S_T) * (m1 - m0)
        o_t = marginalize_s2a(s2a_model, s2a["preprocessor"], val_leak, S_by["temporal"])
        delta_y = out_full["yhat"] - o_t["yhat"]
        delta_s = out_full["sD"] - o_t["sD"]
        delta_m = out_full["m1"] - out_full["m0"]
        identity_ok = bool(np.allclose(delta_y, delta_s * delta_m, atol=1e-8))
        conditional_contrasts[str(L)] = {
            "S2a_m1_minus_m0": {
                "mean": float(np.mean(delta_m)),
                "median": float(np.median(delta_m)),
                "q10": float(np.quantile(delta_m, 0.1)),
                "q90": float(np.quantile(delta_m, 0.9)),
                "frac_negative": float(np.mean(delta_m < 0)),
                "frac_abs_lt_10": float(np.mean(np.abs(delta_m) < 10)),
            },
            "Y_Full_minus_Temporal_identity_ok": identity_ok,
            "max_abs_identity_diff": float(np.max(np.abs(delta_y - delta_s * delta_m))),
        }

        # Predicted vs observed scenario probs (retrospective)
        z_obs = val_labeled["scenario_Z"].to_numpy(dtype=int)
        scenario_diag[str(L)]["predicted_vs_observed_Z"] = {
            "mean_sD_full": float(np.mean(out_full["sD"])),
            "empirical_Z1": float(np.mean(z_obs)),
            "signed_gap": float(np.mean(out_full["sD"]) - np.mean(z_obs)),
        }
        r0 = val_R_ops["remaining_entitlement_days"].to_numpy(dtype=float) == 0
        scenario_diag[str(L)]["expire_at_landmark_Z"] = {
            "n": int(r0.sum()),
            "mean_sD_full": float(np.mean(out_full["sD"][r0])) if r0.any() else None,
            "empirical_Z1": float(np.mean(z_obs[r0])) if r0.any() else None,
        }

        # --- S2b ---
        s2b = run_s2b_grid(
            train_R,
            val_labeled,
            S_by["full"],
            grid_cfg=cfg.analysis["gb_grid"],
            learning_rate=float(cfg.analysis["gb_learning_rate"]),
            max_bins=int(cfg.analysis["gb_max_bins"]),
            random_state=int(cfg.analysis["random_state"]),
            rtol=float(cfg.analysis["tie_rtol"]),
            atol=float(cfg.analysis["tie_atol"]),
        )
        s2b_model = s2b["models"][s2b["selected"]["config_id"]]
        dump_joblib(interim / f"s2b_prep_L{L}.joblib", s2b["preprocessor"])
        dump_joblib(interim / f"s2b_model_L{L}.joblib", s2b_model)
        out_b_full = marginalize_s2b(s2b_model, s2b["preprocessor"], val_leak, S_by["full"])
        if not np.allclose(out_b_full["yhat"], s2b["yhat"]):
            raise RuntimeError("S2b leakage/inference mismatch")
        comparison_R.append(
            _eval(
                y_va,
                out_b_full["yhat"],
                y_tot=y_tot,
                obs=obs,
                months=months,
                baseline_mse=b0r_mse,
                model_id="S2b-Full",
                L=L,
            )
        )
        write_parquet(
            interim / f"val_predictions_L{L}_S2b_Full.parquet",
            pd.DataFrame(
                {
                    "msno": val_R_ops["msno"].astype(str),
                    "landmark_days": L,
                    "model_id": "S2b-Full",
                    "prediction_scored": out_b_full["yhat"],
                    "y_remaining": y_va,
                    **{f"m_k{k}": out_b_full["m_k"][:, k - 1] for k in range(1, s2b["K"] + 1)},
                    **{f"pi_k{k}": out_b_full["pi"][:, k - 1] for k in range(1, s2b["K"] + 1)},
                }
            ),
        )
        selected[f"S2b_L{L}"] = {
            k: s2b["selected"][k] for k in s2b["selected"] if k != "validation_metrics_projected"
        }
        candidates_all[f"S2b_L{L}"] = s2b["candidates"]

        for name, Ssrc, km_c in (
            ("S2b-Temporal", S_by["temporal"], None),
            ("S2b-KM", None, km),
        ):
            o = marginalize_s2b(s2b_model, s2b["preprocessor"], val_leak, Ssrc, km_curve=km_c)
            if not np.allclose(o["m_k"], out_b_full["m_k"]):
                raise RuntimeError(f"{name} changed conditional amounts")
            sens_L[name] = _eval(
                y_va, o["yhat"], y_tot=y_tot, obs=obs, months=months, baseline_mse=b0r_mse, model_id=name, L=L
            )
        sensitivity[str(L)] = sens_L
        conditional_contrasts[str(L)]["S2b_mean_m_by_k"] = {
            f"k{k}": float(np.mean(out_b_full["m_k"][:, k - 1])) for k in range(1, s2b["K"] + 1)
        }

        # Expiration diagnostics for S2a-Full
        expire_diag[str(L)] = {}
        for name, mask in (("r_eq_0", r0), ("r_gt_0", ~r0)):
            if not mask.any():
                continue
            expire_diag[str(L)][name] = {
                "n": int(mask.sum()),
                "S2a-Full": _eval(
                    y_va[mask],
                    out_full["yhat"][mask],
                    y_tot=y_tot[mask],
                    obs=obs[mask],
                    months=months[mask],
                    baseline_mse=b0r_mse,
                    model_id="S2a-Full",
                    L=L,
                ),
                "D2-R": _eval(
                    y_va[mask],
                    scored_d2r[mask],
                    y_tot=y_tot[mask],
                    obs=obs[mask],
                    months=months[mask],
                    baseline_mse=b0r_mse,
                    model_id="D2-R",
                    L=L,
                ),
            }

        # Pairwise RMSE diffs on R
        by_id = {r["model_id"]: r for r in comparison_R if r["landmark_days"] == L}
        for pair, a, b in (
            ("D2R_minus_D2", "D2-R", "D2"),
            ("S2a_minus_D2R", "S2a-Full", "D2-R"),
            ("S2b_minus_D2R", "S2b-Full", "D2-R"),
            ("S2b_minus_S2a", "S2b-Full", "S2a-Full"),
        ):
            pairwise.append(
                {
                    "landmark_days": L,
                    "pair": pair,
                    "delta_rmse": by_id[a]["rmse"] - by_id[b]["rmse"],
                    "delta_mae": by_id[a]["mae"] - by_id[b]["mae"],
                    "delta_skill": (by_id[a]["mse_skill"] or 0) - (by_id[b]["mse_skill"] or 0),
                }
            )

        # --- Supplementary S ---
        b0s_mse = float(baselines["landmarks"][str(L)]["validation"]["B0_S"]["mse"])
        val_S = val_S.reset_index(drop=True)
        y_s = val_S["remaining_payments_ntd"].to_numpy(dtype=float)
        yt_s = val_S["total_h180_payments_ntd"].to_numpy(dtype=float)
        obs_s = val_S["observed_payments_ntd"].to_numpy(dtype=float)
        mo_s = val_S["acquisition_month"].to_numpy()
        # Align S survival
        keys, S_mat, _ = load_validation_survival_matrix(
            cfg.path("m3_corrected_interim"), landmark=L, spec="full"
        )
        order_s = val_S[["msno", "landmark_days"]].copy()
        order_s["msno"] = order_s["msno"].astype(str)
        al_s = order_s.merge(keys[["msno", "landmark_days", "row_index"]], on=["msno", "landmark_days"], how="left")
        S_s = S_mat[al_s["row_index"].astype(int).to_numpy()]
        for mid, path in (
            ("B0-S", cfg.path("c1_interim_dir") / f"val_predictions_L{L}_B0_S.parquet"),
            ("D1", cfg.path("c1_interim_dir") / f"val_predictions_L{L}_D1.parquet"),
            ("D2", cfg.path("c1_interim_dir") / f"val_predictions_L{L}_D2.parquet"),
            ("D3", cfg.path("c2_interim_dir") / f"val_predictions_L{L}_D3.parquet"),
        ):
            p = pd.read_parquet(path)
            p["msno"] = p["msno"].astype(str)
            m = order_s.merge(p[["msno", "landmark_days", "prediction_scored"]], on=["msno", "landmark_days"], how="left")
            comparison_S.append(
                _eval(y_s, m["prediction_scored"].to_numpy(dtype=float), y_tot=yt_s, obs=obs_s, months=mo_s, baseline_mse=b0s_mse, model_id=mid, L=L)
            )
        # D2-R / S2 on S
        scored_d2r_s = project_nonnegative(
            predict_gb(d2r["models"][d2r["selected"]["config_id"]], d2r["preprocessor"], val_S)
        )
        comparison_S.append(
            _eval(y_s, scored_d2r_s, y_tot=yt_s, obs=obs_s, months=mo_s, baseline_mse=b0s_mse, model_id="D2-R", L=L)
        )
        s2a_s = marginalize_s2a(s2a_model, s2a["preprocessor"], val_S, S_s)
        s2b_s = marginalize_s2b(s2b_model, s2b["preprocessor"], val_S, S_s)
        comparison_S.append(
            _eval(y_s, s2a_s["yhat"], y_tot=yt_s, obs=obs_s, months=mo_s, baseline_mse=b0s_mse, model_id="S2a-Full", L=L)
        )
        comparison_S.append(
            _eval(y_s, s2b_s["yhat"], y_tot=yt_s, obs=obs_s, months=mo_s, baseline_mse=b0s_mse, model_id="S2b-Full", L=L)
        )

        # --- Hybrids on F ---
        d2_f = pd.read_parquet(cfg.path("c1_interim_dir") / f"val_predictions_L{L}_D2.parquet")
        d2_f["msno"] = d2_f["msno"].astype(str)
        val_F = val_F.reset_index(drop=True)
        vf = val_F[["msno", "landmark_days", "remaining_payments_ntd", "total_h180_payments_ntd", "observed_payments_ntd", "acquisition_month", "survival_risk_set_eligible"]].copy()
        vf["msno"] = vf["msno"].astype(str)
        base = vf.merge(
            d2_f[["msno", "landmark_days", "prediction_scored"]].rename(columns={"prediction_scored": "pred_d2"}),
            on=["msno", "landmark_days"],
            how="left",
            validate="one_to_one",
        )
        in_r = base["survival_risk_set_eligible"].astype(bool).to_numpy()
        s2a_map = pd.DataFrame(
            {"msno": val_R_ops["msno"].astype(str), "landmark_days": L, "pred_s2a": out_full["yhat"]}
        )
        s2b_map = pd.DataFrame(
            {"msno": val_R_ops["msno"].astype(str), "landmark_days": L, "pred_s2b": out_b_full["yhat"]}
        )
        base = base.merge(s2a_map, on=["msno", "landmark_days"], how="left")
        base = base.merge(s2b_map, on=["msno", "landmark_days"], how="left")
        if base.loc[in_r, "pred_s2a"].isna().any() or base.loc[in_r, "pred_s2b"].isna().any():
            raise RuntimeError("Hybrid missing S2 predictions on R")
        if (~in_r & base["pred_s2a"].notna()).any():
            # outside R should not require S2; leave NaN
            pass
        hy_a = base["pred_d2"].to_numpy(dtype=float).copy()
        hy_b = base["pred_d2"].to_numpy(dtype=float).copy()
        hy_a[in_r] = base.loc[in_r, "pred_s2a"].to_numpy(dtype=float)
        hy_b[in_r] = base.loc[in_r, "pred_s2b"].to_numpy(dtype=float)
        y_f = base["remaining_payments_ntd"].to_numpy(dtype=float)
        yt_f = base["total_h180_payments_ntd"].to_numpy(dtype=float)
        obs_f = base["observed_payments_ntd"].to_numpy(dtype=float)
        mo_f = base["acquisition_month"].to_numpy()
        b0_mse = float(baselines["landmarks"][str(L)]["validation"]["B0"]["mse"])
        for mid, path in (
            ("B0", cfg.path("c1_interim_dir") / f"val_predictions_L{L}_B0.parquet"),
            ("D1", cfg.path("c1_interim_dir") / f"val_predictions_L{L}_D1.parquet"),
            ("D2", cfg.path("c1_interim_dir") / f"val_predictions_L{L}_D2.parquet"),
            ("D3", cfg.path("c2_interim_dir") / f"val_predictions_L{L}_D3.parquet"),
        ):
            p = pd.read_parquet(path)
            p["msno"] = p["msno"].astype(str)
            m = base[["msno", "landmark_days"]].merge(
                p[["msno", "landmark_days", "prediction_scored"]], on=["msno", "landmark_days"], how="left"
            )
            comparison_F.append(
                _eval(y_f, m["prediction_scored"].to_numpy(dtype=float), y_tot=yt_f, obs=obs_f, months=mo_f, baseline_mse=b0_mse, model_id=mid, L=L)
            )
        comparison_F.append(
            _eval(y_f, hy_a, y_tot=yt_f, obs=obs_f, months=mo_f, baseline_mse=b0_mse, model_id="Hybrid-S2a", L=L)
        )
        comparison_F.append(
            _eval(y_f, hy_b, y_tot=yt_f, obs=obs_f, months=mo_f, baseline_mse=b0_mse, model_id="Hybrid-S2b", L=L)
        )
        write_parquet(
            interim / f"val_predictions_L{L}_Hybrid_S2a.parquet",
            pd.DataFrame({"msno": base["msno"], "landmark_days": L, "model_id": "Hybrid-S2a", "prediction_scored": hy_a, "in_R": in_r, "y_remaining": y_f}),
        )
        write_parquet(
            interim / f"val_predictions_L{L}_Hybrid_S2b.parquet",
            pd.DataFrame({"msno": base["msno"], "landmark_days": L, "model_id": "Hybrid-S2b", "prediction_scored": hy_b, "in_R": in_r, "y_remaining": y_f}),
        )

        # Hybrid MSE identity
        mse_d2_f = float(np.mean((base["pred_d2"].to_numpy(dtype=float) - y_f) ** 2))
        mse_ha = float(np.mean((hy_a - y_f) ** 2))
        mse_hb = float(np.mean((hy_b - y_f) ** 2))
        mse_d2_r = float(np.mean((base.loc[in_r, "pred_d2"].to_numpy(dtype=float) - y_f[in_r]) ** 2))
        mse_s2a_r = float(np.mean((out_full["yhat"] - y_va) ** 2))
        mse_s2b_r = float(np.mean((out_b_full["yhat"] - y_va) ** 2))
        n_f, n_r = len(base), int(in_r.sum())
        lhs_a = mse_d2_f - mse_ha
        rhs_a = (n_r / n_f) * (mse_d2_r - mse_s2a_r)
        lhs_b = mse_d2_f - mse_hb
        rhs_b = (n_r / n_f) * (mse_d2_r - mse_s2b_r)
        hybrid_identity[str(L)] = {
            "n_F": n_f,
            "n_R": n_r,
            "Hybrid-S2a": {"lhs": lhs_a, "rhs": rhs_a, "ok": abs(lhs_a - rhs_a) < 1e-8},
            "Hybrid-S2b": {"lhs": lhs_b, "rhs": rhs_b, "ok": abs(lhs_b - rhs_b) < 1e-8},
        }

        # Replay D2-R / S2a
        prep_r = load_joblib(interim / f"d2r_prep_L{L}.joblib")
        mod_r = load_joblib(interim / f"d2r_model_L{L}.joblib")
        shuf = val_R_ops.sample(frac=1.0, random_state=cfg.analysis["random_state"] + L).reset_index(drop=True)
        pred_shuf = project_nonnegative(predict_gb(mod_r, prep_r, shuf))
        back = shuf[["msno"]].assign(msno=lambda d: d["msno"].astype(str), p=pred_shuf)
        ref = val_R_ops[["msno"]].assign(msno=lambda d: d["msno"].astype(str), p_ref=scored_d2r)
        mm = ref.merge(back, on="msno")
        replay[f"D2R_L{L}"] = {
            "max_abs_diff": float(np.max(np.abs(mm["p"] - mm["p_ref"]))),
            "ok": bool(np.allclose(mm["p"], mm["p_ref"])),
        }
        prep_a = load_joblib(interim / f"s2a_prep_L{L}.joblib")
        mod_a = load_joblib(interim / f"s2a_model_L{L}.joblib")
        # Reorder survival with shuffled keys
        keys, S_mat, _ = load_validation_survival_matrix(
            cfg.path("m3_corrected_interim"), landmark=L, spec="full"
        )
        shuf_order = shuf[["msno", "landmark_days"]].copy()
        shuf_order["msno"] = shuf_order["msno"].astype(str)
        al = shuf_order.merge(keys[["msno", "landmark_days", "row_index"]], on=["msno", "landmark_days"], how="left")
        S_shuf = S_mat[al["row_index"].astype(int).to_numpy()]
        o_shuf = marginalize_s2a(mod_a, prep_a, shuf, S_shuf)
        back_a = shuf[["msno"]].assign(msno=lambda d: d["msno"].astype(str), p=o_shuf["yhat"])
        ref_a = val_R_ops[["msno"]].assign(msno=lambda d: d["msno"].astype(str), p_ref=out_full["yhat"])
        mm_a = ref_a.merge(back_a, on="msno")
        replay[f"S2a_L{L}"] = {
            "max_abs_diff": float(np.max(np.abs(mm_a["p"] - mm_a["p_ref"]))),
            "ok": bool(np.allclose(mm_a["p"], mm_a["p_ref"])),
        }

        # Strong leakage test: permute retrospective outcome fields; predictions unchanged
        val_perm = val_R_ops.copy()
        val_perm["remaining_payments_ntd"] = np.random.default_rng(0).permutation(
            val_perm["remaining_payments_ntd"].to_numpy()
        )
        o_perm = marginalize_s2a(s2a_model, s2a["preprocessor"], val_perm, S_by["full"])
        leakage[str(L)] = {
            "s2a_unchanged_under_outcome_permutation": bool(
                np.allclose(o_perm["yhat"], out_full["yhat"])
            ),
            "s2a_inference_without_scenario_columns": True,
        }

    write_json(art / "validation_comparison_R.json", comparison_R)
    write_json(art / "validation_comparison_S.json", comparison_S)
    write_json(art / "validation_comparison_F.json", comparison_F)
    write_json(art / "selected_models.json", selected)
    write_json(art / "candidates.json", candidates_all)
    write_json(art / "scenario_diagnostics.json", scenario_diag)
    write_json(art / "probability_source_sensitivity.json", sensitivity)
    write_json(art / "conditional_monetary_contrasts.json", conditional_contrasts)
    write_json(art / "expire_landmark_diagnostics.json", expire_diag)
    write_json(art / "pairwise_deltas_R.json", pairwise)
    write_json(art / "hybrid_mse_identity.json", hybrid_identity)
    write_json(art / "prediction_replay.json", replay)
    write_json(art / "leakage_checks.json", leakage)

    # Cross-landmark hybrid skill
    cross = {}
    for mid in ("Hybrid-S2a", "Hybrid-S2b", "D2", "D3"):
        rows = [r for r in comparison_F if r["model_id"] == mid]
        if len(rows) == 2:
            m30 = next(r for r in rows if r["landmark_days"] == 30)
            m60 = next(r for r in rows if r["landmark_days"] == 60)
            cross[mid] = {
                "mse_reduction_L30_to_L60": 1.0 - m60["mse"] / m30["mse"] if m30["mse"] else None,
                "skill_change_L30_to_L60": (m60["mse_skill"] or 0) - (m30["mse_skill"] or 0),
            }
    write_json(art / "cross_landmark_hybrids.json", cross)

    env = {
        "python": sys.version,
        "platform": platform.platform(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
    }
    write_json(art / "run_environment.json", env)

    elapsed = time.perf_counter() - t_start
    summary = {
        "milestone": "M4.D2",
        "status": "complete",
        "elapsed_seconds": elapsed,
        "replay_ok": all(v.get("ok") for v in replay.values()),
        "alignment_ok": align.get("all_checks_ok"),
        "hybrid_identity_ok": all(
            hybrid_identity[L]["Hybrid-S2a"]["ok"] and hybrid_identity[L]["Hybrid-S2b"]["ok"]
            for L in hybrid_identity
        ),
        "artifacts_dir": str(art),
    }
    write_json(art / "m4_d2_run_summary.json", summary)
    return summary
