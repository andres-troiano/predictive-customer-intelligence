"""M4.E targeted review pipeline — diagnostics only, no model retraining."""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd

from customer_intelligence.m4.bootstrap_e import paired_delta_rmse_bootstrap, rmse
from customer_intelligence.m4.config import M4C1Config
from customer_intelligence.m4.config_e import M4EConfig
from customer_intelligence.m4.data import connect, load_development_landmarks, slice_population
from customer_intelligence.m4.io_util import ensure_dirs, write_json
from customer_intelligence.m4.ranking_e import perfect_ranking_capture, value_capture_at_fraction
from customer_intelligence.m4.registry_e import (
    ensure_s2b_sensitivity,
    load_f_predictions,
    load_r_predictions,
    load_s_h150,
)
from customer_intelligence.m4.seeds_e import comparison_identifier, resolve_bootstrap_seed
from customer_intelligence.m4.renewal import attach_survival_labels, residual_max_day
from customer_intelligence.m4.review_e import (
    attainable_ranking_gain,
    bootstrap_sign_counts,
    bootstrap_with_recorded_indices,
    delta_method_se_delta_rmse,
    entitlement_band,
    verify_bootstrap_vs_reference,
)
from customer_intelligence.m4.s2_decomp import (
    s2a_probability_decomposition,
    s2b_probability_decomposition,
    weighted_brier,
)
from customer_intelligence.m4.scenarios import attach_observed_scenarios
from customer_intelligence.m4.survival_join import load_km_survival, load_validation_survival_matrix
from customer_intelligence.m4.conditional_gbr import marginalize_s2b
from customer_intelligence.m4.io_util import load_joblib


def _file_sha256(path: Path) -> str | None:
    if not path.exists():
        return None
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _compare_pair(
    label: str,
    y: np.ndarray,
    pred_a: np.ndarray,
    pred_b: np.ndarray,
    *,
    n_boot: int,
    seed: int,
    family: str,
) -> dict[str, Any]:
    boot = paired_delta_rmse_bootstrap(y, pred_a, pred_b, n_boot=n_boot, seed=seed)
    dm = delta_method_se_delta_rmse(y, pred_a, pred_b)
    ratio = None
    if dm["se_delta"] is not None and boot["bootstrap_se"] > 0:
        ratio = float(boot["bootstrap_se"] / dm["se_delta"])
    return {
        "label": label,
        "family": family,
        "n": boot["n"],
        "delta_rmse_point": boot["delta_rmse_point"],
        "bootstrap_se": boot["bootstrap_se"],
        "bootstrap_ci95_low": boot["ci95_low"],
        "bootstrap_ci95_high": boot["ci95_high"],
        "bootstrap_ci_contains_zero": boot["ci_contains_zero"],
        "delta_method_se": dm["se_delta"],
        "delta_method_ci95_low": dm["ci95_low"],
        "delta_method_ci95_high": dm["ci95_high"],
        "se_ratio_boot_over_delta_method": ratio,
        "seed": seed,
        "n_boot": n_boot,
    }


def run_m4_e_targeted_review(cfg: M4EConfig) -> dict[str, Any]:
    t0 = time.perf_counter()
    art = cfg.path("artifacts_dir")
    review_dir = art / "targeted_review"
    interim_e = cfg.path("interim_dir")
    ensure_dirs(review_dir, interim_e)

    n_boot = int(cfg.analysis["bootstrap_replicates"])
    seed = int(cfg.analysis["bootstrap_seed"])
    baselines = json.loads((cfg.path("c1_artifacts_dir") / "historical_baselines.json").read_text())

    # --- Artifact isolation inventory (before any writes to D2) ---
    d2_interim = cfg.path("d2_interim_dir")
    d2_auth = [
        f"val_predictions_L{L}_{m}.parquet"
        for L in (30, 60)
        for m in ("D2_R", "S2a_Full", "S2a_Temporal", "S2a_KM", "S2b_Full", "Hybrid_S2a", "Hybrid_S2b")
    ]
    before_hashes = {name: _file_sha256(d2_interim / name) for name in d2_auth}
    # Also record whether Temporal/KM S2b files exist in D2 (legacy writes from earlier M4.E)
    legacy_s2b = {
        f"val_predictions_L{L}_{m}.parquet": (d2_interim / f"val_predictions_L{L}_{m}.parquet").exists()
        for L in (30, 60)
        for m in ("S2b_Temporal", "S2b_KM")
    }

    c1_raw = {
        "paths": {
            "m1c_landmarks_glob": cfg.raw["paths"]["m1c_landmarks_glob"],
            "m2_historical_baseline": "artifacts/m2/historical_baseline.json",
            "interim_dir": str(interim_e),
            "artifacts_dir": str(art),
        },
        "analysis": {
            "development_partitions": ["initial_train", "validation"],
            "landmarks_days": [30, 60],
            "expected_counts": {
                "initial_train": {
                    "30": {"F": 51418, "R": 50210, "S": 28881},
                    "60": {"F": 51418, "R": 43008, "S": 20111},
                },
                "validation": cfg.analysis["expected_counts"]["validation"],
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

    # Bootstrap audit (synthetic + real subsample equivalence)
    rng = np.random.default_rng(0)
    y_syn = rng.normal(100, 50, size=200)
    a_syn = y_syn + rng.normal(0, 20, size=200)
    b_syn = y_syn + rng.normal(5, 25, size=200)
    audit = {
        "implementation_contract": {
            "sampling_unit": "customer index",
            "with_replacement": True,
            "sample_size_equals_n": True,
            "shared_indices_both_models": True,
            "rmse_recomputed_per_model_per_replicate": True,
            "delta_is_difference_of_rmses": True,
            "not_rmse_of_prediction_differences": True,
            "bootstrap_se_is_std_of_replicates_ddof1": True,
            "ci_is_percentile_2p5_97p5": True,
            "no_outcome_dependent_filtering": True,
            "seeds_via_numpy_Generator": True,
        },
        "synthetic_equivalence": verify_bootstrap_vs_reference(y_syn, a_syn, b_syn, n_boot=100, seed=99),
    }

    primary_rows: list[dict[str, Any]] = []
    near_zero: dict[str, Any] = {}
    decomp_complete: dict[str, Any] = {}
    expire_detail: dict[str, Any] = {}
    capture_full: dict[str, Any] = {}
    cohorts_focus: list[dict[str, Any]] = []
    concentration_ext: dict[str, Any] = {}
    h150_boot: list[dict[str, Any]] = []
    calibration_bins: dict[str, Any] = {}
    d3_full = json.loads((art / "d3_occurrence_by_population.json").read_text())
    # Official primary seeds from version-controlled manifest (not ignored bootstrap JSON)
    from customer_intelligence.m4.seeds_e import frozen_comparison_seeds

    seed_by_label = frozen_comparison_seeds()
    official_primary = json.loads((art / "bootstrap_primary.json").read_text()) if (art / "bootstrap_primary.json").exists() else []

    f_by_L: dict[int, dict[str, pd.DataFrame]] = {}
    r_by_L: dict[int, dict[str, pd.DataFrame]] = {}

    for L in (30, 60):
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
            cache_dir=interim_e,
        )
        for k, v in s2b_sens.items():
            r_preds[k] = r_keys.merge(
                v[["msno", "landmark_days", "prediction_scored"]],
                on=["msno", "landmark_days"],
                how="left",
            )
        f_by_L[L] = f_preds
        r_by_L[L] = r_preds

        yf = f_preds["D2"]["y_remaining"].to_numpy(dtype=float)
        yr = r_preds["D2-R"]["y_remaining"].to_numpy(dtype=float)
        ids_f = f_preds["D2"]["msno"].to_numpy()

        # Real-data bootstrap vs reference on a fixed seed
        if L == 30:
            audit["real_F_D2_vs_B0_equivalence"] = verify_bootstrap_vs_reference(
                yf,
                f_preds["D2"]["prediction_scored"].to_numpy(dtype=float),
                f_preds["B0"]["prediction_scored"].to_numpy(dtype=float),
                n_boot=40,
                seed=seed,
            )
            audit["seed_note"] = (
                "Official primary bootstrap seeds are resolved from configs/m4_bootstrap_seeds.json "
                "via seeds_e.resolve_bootstrap_seed (no Python hash(); no PYTHONHASHSEED dependence)."
            )

        # Primary comparisons + delta method (official frozen seeds)
        for a, b, pop, y, preds in (
            ("D2", "B0", "F", yf, f_preds),
            ("D3", "D2", "F", yf, f_preds),
            ("S2a-Full", "D2-R", "R", yr, r_preds),
            ("S2b-Full", "S2a-Full", "R", yr, r_preds),
        ):
            label = f"L{L}: {a} vs {b} on {pop}"
            seed_i = resolve_bootstrap_seed(
                label,
                identifier=comparison_identifier(
                    family="primary",
                    landmark_days=L,
                    model_a=a,
                    model_b=b,
                    population=pop,
                ),
                base_seed=seed,
                offset=L * 10,
            )
            row = _compare_pair(
                label,
                y,
                preds[a]["prediction_scored"].to_numpy(dtype=float),
                preds[b]["prediction_scored"].to_numpy(dtype=float),
                n_boot=n_boot,
                seed=seed_i,
                family="primary",
            )
            off = next((r for r in official_primary if r.get("label") == label), None)
            if off is not None:
                row["matches_official_point"] = bool(
                    np.isclose(row["delta_rmse_point"], off["delta_rmse_point"], rtol=0, atol=1e-12)
                )
                row["matches_official_ci"] = bool(
                    np.isclose(row["bootstrap_ci95_low"], off["ci95_low"])
                    and np.isclose(row["bootstrap_ci95_high"], off["ci95_high"])
                )
            primary_rows.append(row)

        # Near-zero detail for S2b vs S2a (official n=1000 seed; do not record indices)
        nz_label = f"L{L}: S2b-Full vs S2a-Full on R"
        ref_nz = bootstrap_with_recorded_indices(
            yr,
            r_preds["S2b-Full"]["prediction_scored"].to_numpy(dtype=float),
            r_preds["S2a-Full"]["prediction_scored"].to_numpy(dtype=float),
            n_boot=n_boot,
            seed=resolve_bootstrap_seed(nz_label, identifier="m4|primary|L"+str(L)+"|H180|R|S2b-Full|S2a-Full", base_seed=seed, offset=L * 10),
            record_indices=False,
        )
        signs = bootstrap_sign_counts(ref_nz["boots"])
        near_zero[str(L)] = {
            "comparison": "S2b-Full_vs_S2a-Full",
            "delta_rmse_point_full_precision": float(ref_nz["delta_rmse_point"]),
            "ci95_low_full_precision": float(ref_nz["ci95_low"]),
            "ci95_high_full_precision": float(ref_nz["ci95_high"]),
            "ci_contains_zero": bool(ref_nz["ci95_low"] <= 0.0 <= ref_nz["ci95_high"]),
            "sign_counts_n1000": signs,
            "practical_magnitude_ntd": abs(float(ref_nz["delta_rmse_point"])),
        }
        # Supplementary 10k (stability diagnostic only; no index storage)
        big = bootstrap_with_recorded_indices(
            yr,
            r_preds["S2b-Full"]["prediction_scored"].to_numpy(dtype=float),
            r_preds["S2a-Full"]["prediction_scored"].to_numpy(dtype=float),
            n_boot=10000,
            seed=seed + 7777 + L,
            record_indices=False,
        )
        near_zero[str(L)]["supplementary_n10000"] = {
            "seed": seed + 7777 + L,
            "ci95_low": float(big["ci95_low"]),
            "ci95_high": float(big["ci95_high"]),
            "ci_contains_zero": bool(big["ci95_low"] <= 0.0 <= big["ci95_high"]),
            "sign_counts": bootstrap_sign_counts(big["boots"]),
            "label": "numerical stability diagnostic; does not replace official n=1000",
        }

        # Complete S2a / S2b decompositions
        s2a = pd.read_parquet(cfg.path("d2_interim_dir") / f"val_predictions_L{L}_S2a_Full.parquet")
        s2a["msno"] = s2a["msno"].astype(str)
        labeled = attach_observed_scenarios(
            attach_survival_labels(
                r_keys[["msno", "landmark_days"]].merge(val_R, on=["msno", "landmark_days"], how="left"),
                str(cfg.path("m3a_survival_customers")),
            )
        )
        lab = r_keys[["msno"]].merge(labeled[["msno", "scenario_Z", "scenario_k", "event_indicator", "residual_duration_days"]], on="msno", how="left")
        s2a_m = r_keys[["msno"]].merge(s2a[["msno", "m0_hat", "m1_hat", "sD_hat"]], on="msno", how="left")
        m0 = s2a_m["m0_hat"].to_numpy(dtype=float)
        m1 = s2a_m["m1_hat"].to_numpy(dtype=float)
        g = m1 - m0
        D = residual_max_day(L)
        keys_s, S_mat, _ = load_validation_survival_matrix(cfg.path("m3_corrected_interim"), landmark=L, spec="full")
        keys_t, S_tmat, _ = load_validation_survival_matrix(cfg.path("m3_corrected_interim"), landmark=L, spec="temporal")
        al = r_keys[["msno", "landmark_days"]].merge(keys_s[["msno", "landmark_days", "row_index"]], on=["msno", "landmark_days"], how="left")
        S_f = S_mat[al["row_index"].astype(int).to_numpy()]
        al_t = r_keys[["msno", "landmark_days"]].merge(keys_t[["msno", "landmark_days", "row_index"]], on=["msno", "landmark_days"], how="left")
        S_tm = S_tmat[al_t["row_index"].astype(int).to_numpy()]
        km = load_km_survival(cfg.path("m3a_artifacts_dir"), L)
        s_full = S_f[:, D]
        s_temp = S_tm[:, D]
        s_km = np.full(len(s_full), float(km[D]))
        z_obs = lab["scenario_Z"].to_numpy(dtype=float)
        # Y matrix for MDB
        U = []
        survived = []
        for _, row in lab.iterrows():
            if int(row["event_indicator"]) == 1:
                U.append(float(row["residual_duration_days"]))
                survived.append(False)
            else:
                U.append(np.nan)
                survived.append(True)
        U = np.asarray(U)
        Ymat = np.zeros_like(S_f)
        for i in range(len(U)):
            for d in range(D + 1):
                Ymat[i, d] = 1.0 if survived[i] or (np.isfinite(U[i]) and U[i] > d) else 0.0
        bounds = [30, 60, 90, 120] if L == 30 else [30, 60, 90]
        decomp = s2a_probability_decomposition(yr, z_obs, m0, m1, {"Full": s_full, "Temporal": s_temp, "KM": s_km})
        sources_out = {}
        for name, Sarr, s_term in (("Full", S_f, s_full), ("Temporal", S_tm, s_temp), ("KM", None, s_km)):
            mdb = float(np.mean((Sarr - Ymat) ** 2)) if Sarr is not None else float(np.mean((np.tile(km, (len(yr), 1)) - Ymat) ** 2))
            if name == "KM":
                Sarr_k = np.tile(km, (len(yr), 1))
                mdb = float(np.mean((Sarr_k - Ymat) ** 2))
                bound = {str(d): float(np.mean((Sarr_k[:, d] - Ymat[:, d]) ** 2)) for d in bounds}
            else:
                bound = {str(d): float(np.mean((Sarr[:, d] - Ymat[:, d]) ** 2)) for d in bounds}
            wb = weighted_brier(s_term, z_obs, g)
            src = decomp["sources"][name]
            sources_out[name] = {
                "mean_daily_brier": mdb,
                "terminal_brier": float(np.mean((s_term - z_obs) ** 2)),
                "boundary_brier": bound,
                "weighted_brier": wb["weighted_brier"],
                "mean_g": float(np.mean(g)),
                "mean_g2": float(np.mean(g**2)),
                "mean_e_probability": src["mean_e_probability"],
                "mean_e_monetary": decomp["mean_e_monetary"],
                "mse_e_probability": src["mse_e_probability"],
                "mse_e_monetary": src["mse_e_monetary"],
                "cross_2mean": src["cross_2mean"],
                "mse_total": src["mse_total"],
                "rmse": src["rmse"],
                "mse_identity_ok": src["mse_identity_ok"],
            }
        decomp_complete[str(L)] = {
            "S2a": {
                "sources": sources_out,
                "full_minus_temporal": decomp["full_minus_temporal"],
                "A_prob_squared_diff": decomp["full_minus_temporal"]["prob_squared_term"],
                "B_cross_compensation": decomp["full_minus_temporal"]["cross_compensation_term"],
                "Delta_MSE": decomp["full_minus_temporal"]["mse_diff"],
            }
        }
        # S2b
        s2b = pd.read_parquet(cfg.path("d2_interim_dir") / f"val_predictions_L{L}_S2b_Full.parquet")
        s2b["msno"] = s2b["msno"].astype(str)
        s2b_m = r_keys[["msno"]].merge(s2b, on="msno", how="left")
        K = 5 if L == 30 else 4
        m_k = np.column_stack([s2b_m[f"m_k{k}"].to_numpy(dtype=float) for k in range(1, K + 1)])
        pi_f = np.column_stack([s2b_m[f"pi_k{k}"].to_numpy(dtype=float) for k in range(1, K + 1)])
        model = load_joblib(cfg.path("d2_interim_dir") / f"s2b_model_L{L}.joblib")
        prep = load_joblib(cfg.path("d2_interim_dir") / f"s2b_prep_L{L}.joblib")
        fr = r_keys[["msno", "landmark_days"]].merge(val_R, on=["msno", "landmark_days"], how="left")
        pi_t = marginalize_s2b(model, prep, fr, S_tm)["pi"]
        pi_km = marginalize_s2b(model, prep, fr, None, km_curve=km)["pi"]
        k_obs = lab["scenario_k"].to_numpy(dtype=int)
        s2b_d = s2b_probability_decomposition(yr, k_obs, m_k, {"Full": pi_f, "Temporal": pi_t, "KM": pi_km})
        # Full-Temporal for S2b analogous A/B
        e_pf = np.sum((pi_f - np.eye(K)[k_obs - 1]) * m_k, axis=1)  # wrong onehot
        onehot = np.zeros_like(pi_f)
        onehot[np.arange(len(k_obs)), k_obs - 1] = 1.0
        e_pf = np.sum((pi_f - onehot) * m_k, axis=1)
        e_pt = np.sum((pi_t - onehot) * m_k, axis=1)
        m_obs = m_k[np.arange(len(k_obs)), k_obs - 1]
        e_mon = m_obs - yr
        mse_f = float(np.mean((np.sum(pi_f * m_k, axis=1) - yr) ** 2))
        mse_t = float(np.mean((np.sum(pi_t * m_k, axis=1) - yr) ** 2))
        A = float(np.mean(e_pf**2 - e_pt**2))
        B = float(2 * np.mean((e_pf - e_pt) * e_mon))
        decomp_complete[str(L)]["S2b"] = {
            "sources": s2b_d["sources"],
            "full_minus_temporal": {
                "mse_diff": mse_f - mse_t,
                "A_prob_squared_diff": A,
                "B_cross_compensation": B,
                "Delta_MSE": A + B,
                "identity_ok": abs((mse_f - mse_t) - (A + B)) < 1e-6,
            },
        }

        # Expiration detail + bands
        r_arr = r_keys[["msno"]].merge(val_R[["msno", "remaining_entitlement_days"]], on="msno", how="left")[
            "remaining_entitlement_days"
        ].to_numpy(dtype=float)
        bands = np.array([entitlement_band(r) for r in r_arr])
        total_sse_gap = float(np.sum((m0 + s_full * g - yr) ** 2) - np.sum((m0 + s_temp * g - yr) ** 2))
        expire_detail[str(L)] = {"total_sse_full_minus_temporal": total_sse_gap, "strata": {}}
        for band in ["r_eq_0", "r_gt_0", "r_1_7", "r_8_15", "r_16_29", "r_eq_30", "r_gt_30"]:
            if band == "r_gt_0":
                mask = r_arr > 0
            else:
                mask = bands == band
            if not mask.any():
                continue
            e_pf_m = (s_full[mask] - z_obs[mask]) * g[mask]
            e_pt_m = (s_temp[mask] - z_obs[mask]) * g[mask]
            e_mon_m = (m0[mask] + z_obs[mask] * g[mask]) - yr[mask]
            sse_f = float(np.sum((m0[mask] + s_full[mask] * g[mask] - yr[mask]) ** 2))
            sse_t = float(np.sum((m0[mask] + s_temp[mask] * g[mask] - yr[mask]) ** 2))
            gap = sse_f - sse_t
            expire_detail[str(L)]["strata"][band] = {
                "n": int(mask.sum()),
                "share": float(mask.mean()),
                "terminal_cal_gap_Full": float(np.mean(s_full[mask]) - np.mean(z_obs[mask])),
                "terminal_cal_gap_Temporal": float(np.mean(s_temp[mask]) - np.mean(z_obs[mask])),
                "terminal_brier_Full": float(np.mean((s_full[mask] - z_obs[mask]) ** 2)),
                "terminal_brier_Temporal": float(np.mean((s_temp[mask] - z_obs[mask]) ** 2)),
                "weighted_brier_Full": weighted_brier(s_full[mask], z_obs[mask], g[mask]).get("weighted_brier"),
                "weighted_brier_Temporal": weighted_brier(s_temp[mask], z_obs[mask], g[mask]).get("weighted_brier"),
                "rmse_Full": float(np.sqrt(np.mean((m0[mask] + s_full[mask] * g[mask] - yr[mask]) ** 2))),
                "rmse_Temporal": float(np.sqrt(np.mean((m0[mask] + s_temp[mask] * g[mask] - yr[mask]) ** 2))),
                "signed_Full": float(np.mean(m0[mask] + s_full[mask] * g[mask] - yr[mask])),
                "signed_Temporal": float(np.mean(m0[mask] + s_temp[mask] * g[mask] - yr[mask])),
                "A_prob_squared_diff": float(np.mean(e_pf_m**2 - e_pt_m**2)),
                "B_cross": float(2 * np.mean((e_pf_m - e_pt_m) * e_mon_m)),
                "sse_full_minus_temporal": gap,
                "share_of_total_sse_gap": gap / total_sse_gap if total_sse_gap != 0 else None,
            }
        # Additivity of r=0 and r>0
        s0 = expire_detail[str(L)]["strata"]["r_eq_0"]["sse_full_minus_temporal"]
        s1 = expire_detail[str(L)]["strata"]["r_gt_0"]["sse_full_minus_temporal"]
        expire_detail[str(L)]["r0_rgt0_additivity_ok"] = abs(s0 + s1 - total_sse_gap) < 1e-4

        # Full capture tables
        capture_full[str(L)] = {"F": {}, "R": {}}
        perfect_f = perfect_ranking_capture(yf, 0.2, ids=ids_f)
        capture_full[str(L)]["F"]["perfect"] = perfect_f
        capture_full[str(L)]["F"]["random"] = {"capture": 0.2, "lift": 1.0}
        for mid in ("B0", "D1", "D2", "D3", "Hybrid-S2a", "Hybrid-S2b"):
            c = value_capture_at_fraction(yf, f_preds[mid]["prediction_scored"].to_numpy(dtype=float), fraction=0.2, ids=ids_f)
            c["attainable_gain_fraction"] = attainable_ranking_gain(c["capture"], perfect_f["capture"])
            capture_full[str(L)]["F"][mid] = c
        perfect_r = perfect_ranking_capture(yr, 0.2, ids=r_preds["D2-R"]["msno"].to_numpy())
        capture_full[str(L)]["R"]["perfect"] = perfect_r
        capture_full[str(L)]["R"]["random"] = {"capture": 0.2, "lift": 1.0}
        for mid in ("B0-R", "D2", "D3", "D2-R", "S2a-Full", "S2b-Full", "S2a-Temporal"):
            c = value_capture_at_fraction(
                yr, r_preds[mid]["prediction_scored"].to_numpy(dtype=float), fraction=0.2, ids=r_preds[mid]["msno"].to_numpy()
            )
            c["attainable_gain_fraction"] = attainable_ranking_gain(c["capture"], perfect_r["capture"])
            capture_full[str(L)]["R"][mid] = c

        # Cohorts quantitative
        for mid, preds, y, pop in (
            ("B0", f_preds, yf, "F"),
            ("D2", f_preds, yf, "F"),
            ("D3", f_preds, yf, "F"),
            ("D2-R", r_preds, yr, "R"),
            ("S2a-Full", r_preds, yr, "R"),
            ("S2a-Temporal", r_preds, yr, "R"),
        ):
            df = preds[mid].copy()
            df["y"] = y if pop == "F" else preds[mid]["y_remaining"]
            # y already in frame for R
            ycol = "y_remaining"
            for month, g in df.groupby(df["acquisition_month"].astype(str)):
                yy = g[ycol].to_numpy(dtype=float)
                pp = g["prediction_scored"].to_numpy(dtype=float)
                yt = g["total_h180_payments_ntd"].to_numpy(dtype=float)
                obs = g["observed_payments_ntd"].to_numpy(dtype=float)
                err = pp - yy
                cohorts_focus.append(
                    {
                        "landmark_days": L,
                        "population": pop,
                        "model_id": mid,
                        "acquisition_month": month,
                        "n": int(len(g)),
                        "total_actual_remaining": float(np.sum(yy)),
                        "total_predicted_remaining": float(np.sum(pp)),
                        "signed_error_remaining": float(np.sum(err)),
                        "relative_error_remaining": float(np.sum(err) / np.sum(yy)) if np.sum(yy) else None,
                        "relative_error_total_h180": float(np.sum(obs + pp - yt) / np.sum(yt)) if np.sum(yt) else None,
                    }
                )

        # Error concentration (top-k by |e|; plan/price shares overlapping, not exclusive)
        conc = {}
        for mid, preds, yarr, idarr in (
            ("D2", f_preds, yf, ids_f),
            ("D3", f_preds, yf, ids_f),
            ("D2-R", r_preds, yr, r_preds["D2-R"]["msno"].to_numpy()),
            ("S2a-Full", r_preds, yr, r_preds["S2a-Full"]["msno"].to_numpy()),
            ("S2b-Full", r_preds, yr, r_preds["S2b-Full"]["msno"].to_numpy()),
        ):
            pred = preds[mid]["prediction_scored"].to_numpy(dtype=float)
            err = pred - yarr
            abs_e = np.abs(err)
            sse = err**2
            total_sse = float(np.sum(sse))
            total_abs = float(np.sum(abs_e))
            order = np.lexsort((np.asarray(idarr).astype(str), -abs_e))
            n = len(yarr)
            row = {"n": n, "total_sse": total_sse}
            for frac, key in ((0.01, "top_1pct"), (0.05, "top_5pct")):
                k = max(1, int(round(n * frac)))
                top = order[:k]
                row[f"n_{key}"] = k
                row[f"share_sse_{key}"] = float(np.sum(sse[top]) / total_sse) if total_sse else None
                row[f"share_abs_{key}"] = float(np.sum(abs_e[top]) / total_abs) if total_abs else None
            conc[mid] = row
        concentration_ext[str(L)] = {
            "by_model": conc,
            "note": "Top-k ranked by |e| with msno tie-break; plan/price SSE shares are overlapping",
        }

        # Subsequent plan/price change SSE shares (corrected H180 window = A+180)
        try:
            from customer_intelligence.m4.plan_price_reconcile import subsequent_change_flags_f

            chg = subsequent_change_flags_f(
                repo_root=cfg.repo_root,
                landmarks_glob=str(cfg.path("m1c_landmarks_glob")),
                landmark_days=L,
            )
            m = f_preds["D2"][["msno"]].merge(chg, on="msno", how="left")
            pred = f_preds["D2"]["prediction_scored"].to_numpy(dtype=float)
            err2 = (pred - yf) ** 2
            tot = float(np.sum(err2))
            # Legacy incorrect shares (for old→new documentation only)
            concentration_ext[str(L)]["legacy_incorrect_shares_note"] = (
                "Pre-M4.F review used evaluation_horizon_end_date (~A+150) and raw paid "
                "non-cancel filters; corrected values below use A+180 + int_payment_events."
            )
            concentration_ext[str(L)]["legacy_incorrect_shares"] = {
                "30": {
                    "subsequent_plan_change": {"n": 2113, "share_customers": 0.03305642902958339, "share_sse_D2": 0.3766478302324947},
                    "subsequent_price_change": {"n": 4090, "share_customers": 0.06398523177046667, "share_sse_D2": 0.41938544117317506},
                    "transition_to_longer_plan": {"n": 1923, "share_customers": 0.030084009949781762, "share_sse_D2": 0.3739399738650976},
                },
                "60": {
                    "subsequent_plan_change": {"n": 1382, "share_customers": 0.02162043772782028, "share_sse_D2": 0.3795678065624943},
                    "subsequent_price_change": {"n": 3012, "share_customers": 0.047120664570329, "share_sse_D2": 0.41701414931813563},
                    "transition_to_longer_plan": {"n": 1189, "share_customers": 0.018601085715179676, "share_sse_D2": 0.37485002770443787},
                },
            }.get(str(L))
            for col, key in (
                ("plan_chg", "subsequent_plan_change"),
                ("price_chg", "subsequent_price_change"),
                ("longer_plan", "transition_to_longer_plan"),
            ):
                mask = m[col].fillna(0).to_numpy(dtype=float) > 0
                concentration_ext[str(L)][key] = {
                    "n": int(mask.sum()),
                    "share_customers": float(mask.mean()),
                    "share_sse_D2": float(np.sum(err2[mask]) / tot) if tot else None,
                    "overlapping_not_exclusive": True,
                    "population": "F",
                    "model_id": "D2",
                    "definition": "full_subsequent_list_price_change_h180",
                    "window": "(landmark_date, acquisition_date + 180 days]",
                }
        except Exception as exc:  # noqa: BLE001
            concentration_ext[str(L)]["change_attribution_error"] = str(exc)

        # H150 secondary bootstrap for RQ4 clarification (portable seeds)
        s150 = load_s_h150(cfg.path("d1_interim_dir"), L)
        ye = s150["S1-Full"]["y_early"].to_numpy(dtype=float)
        for a, b in (
            ("S1-Full", "D2-150"),
            ("S1-Full", "S1-KM"),
            ("S1-Full", "S1-Temporal"),
            ("S1-Temporal", "B0-150"),
            ("S1-Full", "B0-150"),
        ):
            label = f"L{L}: {a} vs {b} on S H150"
            seed_i = resolve_bootstrap_seed(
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
            )
            h150_boot.append(
                _compare_pair(
                    label,
                    ye,
                    s150[a]["prediction_scored"].to_numpy(dtype=float),
                    s150[b]["prediction_scored"].to_numpy(dtype=float),
                    n_boot=n_boot,
                    seed=seed_i,
                    family="secondary_h150",
                )
            )

        # Calibration bin counts summary
        cal = json.loads((art / "calibration.json").read_text())
        calibration_bins[str(L)] = {
            pop: {
                mid: {
                    "n_groups": cal[str(L)][pop][mid]["n_groups"],
                    "group_ns": [g["n"] for g in cal[str(L)][pop][mid]["groups"]],
                    "grouped_calibration_error": cal[str(L)][pop][mid]["grouped_calibration_error"],
                }
                for mid in cal[str(L)][pop]
            }
            for pop in cal[str(L)]
        }

    # Cross-landmark primary #5 + delta method (joint customer resampling)
    from customer_intelligence.m4.bootstrap_e import cross_landmark_d2_bootstrap

    d2_30 = f_by_L[30]["D2"].sort_values("msno").reset_index(drop=True)
    d2_60 = f_by_L[60]["D2"].sort_values("msno").reset_index(drop=True)
    if not np.array_equal(d2_30["msno"].to_numpy(), d2_60["msno"].to_numpy()):
        raise RuntimeError("F customers differ across landmarks")
    y30 = d2_30["y_remaining"].to_numpy(dtype=float)
    y60 = d2_60["y_remaining"].to_numpy(dtype=float)
    p30 = d2_30["prediction_scored"].to_numpy(dtype=float)
    p60 = d2_60["prediction_scored"].to_numpy(dtype=float)
    e60 = p60 - y60
    e30 = p30 - y30
    mse60 = float(np.mean(e60**2))
    mse30 = float(np.mean(e30**2))
    r60 = float(np.sqrt(mse60))
    r30 = float(np.sqrt(mse30))
    phi = (e60**2 - mse60) / (2 * r60) - (e30**2 - mse30) / (2 * r30)
    se_dm = float(np.std(phi, ddof=1) / np.sqrt(len(phi)))
    delta = r60 - r30
    cross_off = cross_landmark_d2_bootstrap(
        y30,
        p30,
        y60,
        p60,
        baseline_mse_30=float(baselines["landmarks"]["30"]["validation"]["B0"]["mse"]),
        baseline_mse_60=float(baselines["landmarks"]["60"]["validation"]["B0"]["mse"]),
        n_boot=n_boot,
        seed=seed + 999,  # deterministic (no string hash); matches frozen cross_landmark_d2.json
    )
    z = 1.959963984540054
    off_cross = next(r for r in official_primary if r["label"].startswith("D2 L60"))
    primary_rows.append(
        {
            "label": "D2 L60 vs D2 L30 on identical F",
            "family": "primary",
            "n": len(y30),
            "delta_rmse_point": cross_off["delta_rmse_L60_minus_L30"]["point"],
            "bootstrap_se": cross_off["delta_rmse_L60_minus_L30"]["bootstrap_se"],
            "bootstrap_ci95_low": cross_off["delta_rmse_L60_minus_L30"]["ci95_low"],
            "bootstrap_ci95_high": cross_off["delta_rmse_L60_minus_L30"]["ci95_high"],
            "bootstrap_ci_contains_zero": cross_off["delta_rmse_L60_minus_L30"]["ci_contains_zero"],
            "delta_method_se": se_dm,
            "delta_method_ci95_low": delta - z * se_dm,
            "delta_method_ci95_high": delta + z * se_dm,
            "se_ratio_boot_over_delta_method": float(
                cross_off["delta_rmse_L60_minus_L30"]["bootstrap_se"] / se_dm
            ),
            "mse_reduction": cross_off["mse_reduction"],
            "skill_change": cross_off["skill_change"],
            "matches_official_point": bool(
                np.isclose(
                    cross_off["delta_rmse_L60_minus_L30"]["point"],
                    off_cross["delta_rmse_point"],
                )
            ),
            "matches_official_ci": bool(
                np.isclose(cross_off["delta_rmse_L60_minus_L30"]["ci95_low"], off_cross["ci95_low"])
                and np.isclose(cross_off["delta_rmse_L60_minus_L30"]["ci95_high"], off_cross["ci95_high"])
            ),
            "note": "Delta RMSE = RMSE_L60 - RMSE_L30; negative favors L60",
        }
    )

    # After hashes
    after_hashes = {name: _file_sha256(d2_interim / name) for name in d2_auth}
    isolation = {
        "authoritative_d2_files_unchanged": before_hashes == after_hashes,
        "before_hashes": before_hashes,
        "after_hashes": after_hashes,
        "legacy_s2b_sensitivity_in_d2_interim": legacy_s2b,
        "m4e_cache_dir": str(interim_e),
        "finding": (
            "Earlier M4.E runs wrote S2b-Temporal/KM into data/interim/m4/d2/. "
            "Targeted review redirects reconstruction to data/interim/m4/e/. "
            "Authoritative D2 Full/Hybrid/D2-R/S2a files were not modified by this review. "
            "Legacy S2b Temporal/KM files in d2 interim are supplementary leftovers and are "
            "not part of the original M4.D2 persistence contract (D2 pipeline did not write them)."
        ),
        "clean_d2_generates_m4e_inputs": (
            "Yes for Full models/joblibs; S2b Temporal/KM are reconstructed by M4.E from frozen "
            "s2b_model/prep + M3 survival matrices into the M4.E cache."
        ),
    }

    theoretical = {
        "orthogonality": (
            "If m*(X,Z)=E[Y|X,Z] and e_probability is measurable w.r.t. the same "
            "information/scenario sigma-field, then E[e_probability * e_monetary]=0 by "
            "conditional expectation orthogonality (L2 projection)."
        ),
        "assumptions": [
            "Common information set for probability weights and conditional monetary mean",
            "True conditional expectation (not approximate fitted m)",
            "Evaluation under the same population measure",
            "Fixed (non-data-adaptive on evaluation) functions when taking population expectations",
        ],
        "empirical_nonzero_cross_compatible_with": [
            "Finite-sample estimation error in m and/or S",
            "Conditional monetary model approximation error",
            "Train/validation distribution shift",
            "Differences between M3 feature set and M4 monetary features",
            "Evaluation sampling variability",
        ],
        "caution": "Do not claim a specific cause is identified from the empirical cross term alone.",
    }

    write_json(review_dir / "bootstrap_audit.json", audit)
    write_json(review_dir / "primary_bootstrap_vs_delta_method.json", primary_rows)
    write_json(review_dir / "near_zero_stability.json", near_zero)
    write_json(review_dir / "full_vs_temporal_complete.json", decomp_complete)
    write_json(review_dir / "expire_landmark_detail.json", expire_detail)
    write_json(review_dir / "value_capture_complete.json", capture_full)
    write_json(review_dir / "cohorts_focused.json", cohorts_focus)
    write_json(review_dir / "error_concentration_extended.json", concentration_ext)
    write_json(review_dir / "h150_secondary_bootstrap.json", h150_boot)
    write_json(review_dir / "calibration_bin_summary.json", calibration_bins)
    write_json(review_dir / "d3_occurrence_by_population.json", d3_full)
    write_json(review_dir / "artifact_isolation.json", isolation)
    write_json(review_dir / "theoretical_cross_term_note.json", theoretical)

    elapsed = time.perf_counter() - t0
    summary = {
        "milestone": "M4.E targeted review",
        "status": "complete",
        "elapsed_seconds": elapsed,
        "authoritative_d2_unchanged": isolation["authoritative_d2_files_unchanged"],
        "review_dir": str(review_dir),
    }
    write_json(review_dir / "review_summary.json", summary)
    return summary
