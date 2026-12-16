"""M4.D1: C2 interpretation corrections + structured H150 renewal experiment."""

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

from customer_intelligence.m4.c2_corrections import run_c2_corrections
from customer_intelligence.m4.config_d1 import M4D1Config
from customer_intelligence.m4.features import (
    BOOLEAN_FEATURES,
    CATEGORICAL_FEATURES,
    GB_PREDICTOR_NAMES_H150,
    TERNARY_FEATURES_H150,
)
from customer_intelligence.m4.gbr import expand_gb_grid, predict_gb
from customer_intelligence.m4.h150_data import build_h150_structured_frame
from customer_intelligence.m4.io_util import dump_joblib, ensure_dirs, load_joblib, write_json, write_parquet
from customer_intelligence.m4.metrics import monetary_metrics, project_nonnegative
from customer_intelligence.m4.preprocess_gb import GBPreprocessor
from customer_intelligence.m4.renewal import (
    attach_survival_labels,
    build_schedule_frame,
    compute_oracles,
    residual_max_day,
    s1_predict,
    three_component_errors,
)
from customer_intelligence.m4.selection import select_gb_index
from customer_intelligence.m4.survival_join import (
    attach_survival_rows,
    load_km_survival,
    load_validation_survival_matrix,
    verify_m3_selected_C,
)
from sklearn.ensemble import HistGradientBoostingRegressor
import warnings


def _run_d2_150(train: pd.DataFrame, val: pd.DataFrame, cfg: M4D1Config, L: int) -> dict[str, Any]:
    """Direct HGB on Y_early with H150 coverage feature."""
    y_tr = train["y_early"].to_numpy(dtype=float)
    y_va = val["y_early"].to_numpy(dtype=float)
    prep = GBPreprocessor(
        categorical_cols=list(CATEGORICAL_FEATURES) + list(BOOLEAN_FEATURES) + list(TERNARY_FEATURES_H150),
        predictor_names=list(GB_PREDICTOR_NAMES_H150),
        max_bins=int(cfg.analysis["gb_max_bins"]),
    )
    Xtr, _ = prep.fit(train).transform(train)
    Xva, unseen = prep.transform(val)
    configs = expand_gb_grid(cfg.analysis["gb_grid"])
    cands = []
    models = {}
    for conf in configs:
        cfg_id = (
            f"d2150_L{L}_iter{conf['max_iter']}_leaf{conf['max_leaf_nodes']}"
            f"_min{conf['min_samples_leaf']}_l2{conf['l2_regularization']}"
        )
        t0 = time.perf_counter()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            model = HistGradientBoostingRegressor(
                loss="squared_error",
                learning_rate=float(cfg.analysis["gb_learning_rate"]),
                max_iter=int(conf["max_iter"]),
                max_leaf_nodes=int(conf["max_leaf_nodes"]),
                min_samples_leaf=int(conf["min_samples_leaf"]),
                l2_regularization=float(conf["l2_regularization"]),
                max_bins=int(cfg.analysis["gb_max_bins"]),
                early_stopping=False,
                categorical_features=prep.categorical_feature_indices_,
                random_state=int(cfg.analysis["random_state"]),
            )
            model.fit(Xtr, y_tr)
            warns = [str(w.message) for w in caught]
        raw = model.predict(Xva)
        scored = project_nonnegative(raw)
        m = monetary_metrics(
            y_va,
            scored,
            y_total=val["total_h150_payments_ntd"].to_numpy(dtype=float),
            observed=val["observed_payments_ntd"].to_numpy(dtype=float),
            acquisition_month=val["acquisition_month"].to_numpy(),
        )
        entry = {
            "config_id": cfg_id,
            **conf,
            "projected_validation_rmse": m["rmse"],
            "validation_mae": m["mae"],
            "validation_mean_signed_error": m["mean_signed_error"],
            "n_iter_actual": int(getattr(model, "n_iter_", conf["max_iter"])),
            "runtime_seconds": time.perf_counter() - t0,
            "warnings": warns,
            "metrics": m,
        }
        cands.append(entry)
        models[cfg_id] = model
    sel_i = select_gb_index(
        cands,
        rtol=float(cfg.analysis["tie_rtol"]),
        atol=float(cfg.analysis["tie_atol"]),
    )
    selected = cands[sel_i]
    model = models[selected["config_id"]]
    raw = model.predict(Xva)
    return {
        "preprocessor": prep,
        "model": model,
        "candidates": cands,
        "selected": selected,
        "raw": raw,
        "scored": project_nonnegative(raw),
        "unseen": unseen,
        "prep_dict": prep.to_dict(),
    }


def _eval_block(
    y: np.ndarray,
    pred: np.ndarray,
    *,
    y_total: np.ndarray,
    observed: np.ndarray,
    months: np.ndarray,
    baseline_mse: float,
    model_id: str,
    L: int,
) -> dict[str, Any]:
    m = monetary_metrics(
        y, pred, y_total=y_total, observed=observed, acquisition_month=months, baseline_mse=baseline_mse
    )
    return {
        "landmark_days": L,
        "model_id": model_id,
        "n": m["n"],
        "mean_actual": m["mean_actual"],
        "mean_predicted": m["mean_predicted"],
        "rmse": m["rmse"],
        "mae": m["mae"],
        "mean_signed_error": m["mean_signed_error"],
        "mse_skill": m["mse_skill"],
        "aggregate_relative_error_remaining": m["aggregate_relative_error_remaining"],
        "aggregate_relative_error_total": m["aggregate_relative_error_total"],
        "cohort_wape_remaining": m["cohort_wape_remaining"],
        "cohort_wape_total": m["cohort_wape_total"],
    }


def run_m4_d1(cfg: M4D1Config) -> dict[str, Any]:
    t0 = time.perf_counter()
    art = cfg.path("artifacts_dir")
    interim = cfg.path("interim_dir")
    ensure_dirs(art, interim, art / "private")

    # --- C2 interpretation corrections ---
    c2_corr = run_c2_corrections(repo_root=cfg.repo_root, artifacts_dir=art)

    # --- H150 structured data ---
    c1_bridge = cfg.as_c1_bridge()
    frame, recon = build_h150_structured_frame(
        c1_bridge, m1a_duckdb=str(cfg.path("m1a_duckdb"))
    )
    write_json(art / "population_target_reconciliation.json", recon)
    write_parquet(interim / "structured_h150_frame.parquet", frame)

    # M3 C verification
    c_check = verify_m3_selected_C(cfg.path("m3_corrected_artifacts") / "primary_results.json")
    if not c_check["matches_expected"]:
        raise RuntimeError(f"M3 selected C mismatch: {c_check}")

    comparison_rows: list[dict[str, Any]] = []
    oracle_rows: list[dict[str, Any]] = []
    decomp_rows: dict[str, Any] = {}
    count_rows: dict[str, Any] = {}
    expire_rows: dict[str, Any] = {}
    selected_d2150: dict[str, Any] = {}
    survival_integrity: dict[str, Any] = {}
    amount_sensitivity: dict[str, Any] = {}
    replay: dict[str, Any] = {}
    d2150_cands: dict[str, Any] = {}

    for L in cfg.landmarks_days:
        train = frame[(frame["temporal_partition"] == "initial_train") & (frame["landmark_days"] == L)].copy()
        val = frame[(frame["temporal_partition"] == "validation") & (frame["landmark_days"] == L)].copy()

        # B0-150
        mu = float(train["y_early"].mean())
        y_va = val["y_early"].to_numpy(dtype=float)
        months = val["acquisition_month"].to_numpy()
        y_tot = val["total_h150_payments_ntd"].to_numpy(dtype=float)
        obs = val["observed_payments_ntd"].to_numpy(dtype=float)
        pred_b0 = np.full_like(y_va, mu)
        b0_metrics = monetary_metrics(y_va, pred_b0, y_total=y_tot, observed=obs, acquisition_month=months)
        b0_mse = float(b0_metrics["mse"])
        comparison_rows.append(
            _eval_block(y_va, pred_b0, y_total=y_tot, observed=obs, months=months, baseline_mse=b0_mse, model_id="B0-150", L=L)
        )
        write_parquet(
            interim / f"val_predictions_L{L}_B0_150.parquet",
            pd.DataFrame(
                {
                    "msno": val["msno"].to_numpy(),
                    "landmark_days": L,
                    "model_id": "B0-150",
                    "prediction_scored": pred_b0,
                    "y_early": y_va,
                }
            ),
        )

        # D2-150
        d2 = _run_d2_150(train, val, cfg, L)
        dump_joblib(interim / f"d2150_prep_L{L}.joblib", d2["preprocessor"])
        dump_joblib(interim / f"d2150_model_L{L}.joblib", d2["model"])
        selected_d2150[str(L)] = d2["selected"]
        d2150_cands[str(L)] = {"candidates": d2["candidates"], "selected": d2["selected"], "prep": d2["prep_dict"]}
        comparison_rows.append(
            _eval_block(
                y_va, d2["scored"], y_total=y_tot, observed=obs, months=months, baseline_mse=b0_mse, model_id="D2-150", L=L
            )
        )
        write_parquet(
            interim / f"val_predictions_L{L}_D2_150.parquet",
            pd.DataFrame(
                {
                    "msno": val["msno"].astype(str).to_numpy(),
                    "landmark_days": L,
                    "model_id": "D2-150",
                    "prediction_raw": d2["raw"],
                    "prediction_scored": d2["scored"],
                    "y_early": y_va,
                }
            ),
        )

        # Survival join
        km = load_km_survival(cfg.path("m3a_artifacts_dir"), L)
        surv_checks = {}
        S_by_spec: dict[str, np.ndarray] = {}
        for spec in ("full", "temporal"):
            keys, S_mat, checks = load_validation_survival_matrix(
                cfg.path("m3_corrected_interim"), landmark=L, spec=spec
            )
            surv_checks[spec] = checks
            val_al, S_sub = attach_survival_rows(val, keys, S_mat)
            # Preserve val order? attach returns merge order of val - good if val order preserved
            # Reorder S_sub to val msno order
            order = val[["msno", "landmark_days"]].copy()
            order["msno"] = order["msno"].astype(str)
            aligned = order.merge(
                val_al[["msno", "landmark_days", "row_index"]],
                on=["msno", "landmark_days"],
                how="left",
            )
            S_by_spec[spec] = S_mat[aligned["row_index"].astype(int).to_numpy()]
            # Reorder check
            val_shuf = val.sample(frac=1.0, random_state=cfg.analysis["random_state"] + L).reset_index(drop=True)
            _, S_shuf = attach_survival_rows(val_shuf, keys, S_mat)
            # map back
            tmp = val_shuf[["msno"]].copy()
            tmp["msno"] = tmp["msno"].astype(str)
            tmp["S0"] = S_shuf[:, 0]
            base = val[["msno"]].copy()
            base["msno"] = base["msno"].astype(str)
            base["S0_ref"] = S_by_spec[spec][:, 0]
            mm = base.merge(tmp, on="msno")
            surv_checks[spec]["reorder_alignment_ok"] = bool(
                np.allclose(mm["S0_ref"], mm["S0"])
            )
        survival_integrity[str(L)] = surv_checks

        # Schedule + S1 (row order matches val.reset_index)
        val = val.reset_index(drop=True)
        schedule = build_schedule_frame(val)

        s1_preds = {
            "S1-KM": s1_predict(schedule, None, km_curve=km, model_id="S1-KM"),
            "S1-Temporal": s1_predict(schedule, S_by_spec["temporal"], model_id="S1-Temporal"),
            "S1-Full": s1_predict(schedule, S_by_spec["full"], model_id="S1-Full"),
        }
        for mid, pred in s1_preds.items():
            comparison_rows.append(
                _eval_block(
                    y_va,
                    pred["prediction_scored"].to_numpy(dtype=float),
                    y_total=y_tot,
                    observed=obs,
                    months=months,
                    baseline_mse=b0_mse,
                    model_id=mid,
                    L=L,
                )
            )
            write_parquet(interim / f"val_predictions_L{L}_{mid.replace('-', '_')}.parquet", pred)

        # Oracles
        labeled = attach_survival_labels(val, str(cfg.path("m3a_survival_customers")))
        labeled = labeled.reset_index(drop=True)
        # Align schedule opportunities onto labeled in val order
        sched_for_oracle = build_schedule_frame(val.reset_index(drop=True))
        oracle = compute_oracles(labeled, sched_for_oracle)
        for name, col in [
            ("Oracle-survival", "Y_oracle_survival"),
            ("Oracle-count", "Y_oracle_count"),
        ]:
            oracle_rows.append(
                _eval_block(
                    y_va,
                    oracle[col].to_numpy(dtype=float),
                    y_total=y_tot,
                    observed=obs,
                    months=months,
                    baseline_mse=b0_mse,
                    model_id=name,
                    L=L,
                )
            )

        # Count diagnostics
        count_rows[str(L)] = {
            "mean_n_opportunities": float(schedule["n_opportunities"].mean()),
            "mean_N_hat_KM": float(s1_preds["S1-KM"]["N_hat"].mean()),
            "mean_N_hat_Temporal": float(s1_preds["S1-Temporal"]["N_hat"].mean()),
            "mean_N_hat_Full": float(s1_preds["S1-Full"]["N_hat"].mean()),
            "mean_K_oracle": float(oracle["K_oracle"].mean()),
            "mean_N_early": float(oracle["n_early"].mean()),
            "frac_K_eq_N": float((oracle["K_oracle"] == oracle["n_early"]).mean()),
            "frac_K_gt_N": float((oracle["K_oracle"] > oracle["n_early"]).mean()),
            "frac_K_lt_N": float((oracle["K_oracle"] < oracle["n_early"]).mean()),
            "mean_abs_K_minus_N": float(np.mean(np.abs(oracle["K_oracle"] - oracle["n_early"]))),
            "mean_signed_K_minus_N": float(np.mean(oracle["K_oracle"] - oracle["n_early"])),
        }

        # Error decomposition for each S1
        decomp_rows[str(L)] = {}
        p = oracle["p"].to_numpy(dtype=float)
        K = oracle["K_oracle"].to_numpy(dtype=float)
        N = oracle["n_early"].to_numpy(dtype=float)
        Ye = oracle["y_early"].to_numpy(dtype=float)
        for mid, pred in s1_preds.items():
            # align N_hat to oracle order via keys
            nh = (
                oracle[["msno", "landmark_days"]]
                .assign(msno=lambda d: d["msno"].astype(str))
                .merge(
                    pred[["msno", "landmark_days", "N_hat"]].assign(msno=lambda d: d["msno"].astype(str)),
                    on=["msno", "landmark_days"],
                    how="left",
                )["N_hat"]
                .to_numpy(dtype=float)
            )
            decomp = three_component_errors(nh, K, N, p, Ye)
            # drop large arrays from JSON
            arrays = decomp.pop("pointwise_arrays")
            decomp_rows[str(L)][mid] = decomp
            # persist component vectors
            write_parquet(
                interim / f"error_components_L{L}_{mid.replace('-', '_')}.parquet",
                pd.DataFrame(
                    {
                        "msno": oracle["msno"].astype(str),
                        "landmark_days": L,
                        "e_survival": arrays["e_survival"],
                        "e_schedule": arrays["e_schedule"],
                        "e_amount": arrays["e_amount"],
                        "e_total": arrays["e_total"],
                    }
                ),
            )

        # Expiration at landmark stratification for S1-Full and D2-150
        r0 = schedule["expire_at_landmark"].to_numpy(dtype=bool)
        expire_rows[str(L)] = {}
        for label, mask in [("r_eq_0", r0), ("r_gt_0", ~r0)]:
            expire_rows[str(L)][label] = {
                "n": int(mask.sum()),
                "mean_y_early": float(y_va[mask].mean()) if mask.any() else None,
            }
            for mid, pred_arr in [
                ("S1-Full", s1_preds["S1-Full"]["prediction_scored"].to_numpy(dtype=float)),
                ("D2-150", d2["scored"]),
                ("B0-150", pred_b0),
            ]:
                if not mask.any():
                    continue
                m = monetary_metrics(y_va[mask], pred_arr[mask])
                expire_rows[str(L)][label][mid] = {
                    "rmse": m["rmse"],
                    "mae": m["mae"],
                    "mean_signed_error": m["mean_signed_error"],
                    "mean_predicted": m["mean_predicted"],
                    "aggregate_relative_error_remaining": m["aggregate_relative_error_remaining"],
                }
            # decomposition means on r=0 for S1-Full
            if mask.any():
                dcomp = decomp_rows[str(L)]["S1-Full"]
                # recompute quickly for subgroup
                nh = s1_preds["S1-Full"]["N_hat"].to_numpy(dtype=float)
                sub = three_component_errors(nh[mask], K[mask], N[mask], p[mask], Ye[mask])
                expire_rows[str(L)][label]["S1_Full_decomp_mean_signed"] = {
                    k: sub[k]["mean_signed"]
                    for k in ("e_survival", "e_schedule", "e_amount", "e_total")
                }

        # Optional amount sensitivities for S1-Full
        sens = {}
        for proxy_name, col in [
            ("list_price", "observable_plan_list_price"),
            ("mean_eligible", "mean_eligible_payment_amount_ntd"),
        ]:
            pv = pd.to_numeric(val[col], errors="coerce")
            ok = pv.notna() & (pv > 0)
            common = ok.to_numpy()
            # primary p also defined for all; compare on common denom
            n_hat = s1_preds["S1-Full"]["N_hat"].to_numpy(dtype=float)
            yhat_alt = pv.to_numpy(dtype=float) * n_hat
            yhat_pri = s1_preds["S1-Full"]["prediction_scored"].to_numpy(dtype=float)
            sens[proxy_name] = {
                "n_common": int(common.sum()),
                "n_missing_proxy": int((~ok).sum()),
                "rmse_proxy": monetary_metrics(y_va[common], yhat_alt[common])["rmse"] if common.any() else None,
                "rmse_primary_p_on_common": monetary_metrics(y_va[common], yhat_pri[common])["rmse"]
                if common.any()
                else None,
            }
        amount_sensitivity[str(L)] = sens

        # D2-150 replay
        prep2 = load_joblib(interim / f"d2150_prep_L{L}.joblib")
        model2 = load_joblib(interim / f"d2150_model_L{L}.joblib")
        shuf = val.sample(frac=1.0, random_state=int(cfg.analysis["random_state"]) + L).reset_index(drop=True)
        raw2 = predict_gb(model2, prep2, shuf)
        base = pd.DataFrame(
            {"msno": val["msno"].astype(str), "orig": d2["raw"]}
        )
        tmp = pd.DataFrame({"msno": shuf["msno"].astype(str), "reload": raw2})
        mm = base.merge(tmp, on="msno")
        replay[str(L)] = {
            "max_abs_diff": float(np.max(np.abs(mm["orig"] - mm["reload"]))),
            "ok": bool(np.allclose(mm["orig"], mm["reload"], atol=1e-10)),
        }

    # Pairwise differences among operational models
    diffs = []
    for L in cfg.landmarks_days:
        by_id = {r["model_id"]: r for r in comparison_rows if r["landmark_days"] == L}
        for a, b in [("S1-Full", "D2-150"), ("S1-Full", "S1-KM"), ("S1-Full", "S1-Temporal")]:
            diffs.append(
                {
                    "landmark_days": L,
                    "pair": f"{a}_minus_{b}",
                    "delta_rmse": by_id[a]["rmse"] - by_id[b]["rmse"],
                    "delta_mae": by_id[a]["mae"] - by_id[b]["mae"],
                    "delta_skill": (by_id[a]["mse_skill"] or 0) - (by_id[b]["mse_skill"] or 0),
                }
            )

    write_json(art / "c2_interpretation_corrections.json", c2_corr)
    write_json(art / "m3_C_verification.json", c_check)
    write_json(art / "survival_integrity.json", survival_integrity)
    write_json(art / "d2150_candidates.json", d2150_cands)
    write_json(art / "selected_d2150.json", selected_d2150)
    write_json(art / "operational_comparison.json", comparison_rows)
    write_json(art / "oracle_comparison.json", oracle_rows)
    write_json(art / "pairwise_deltas.json", diffs)
    write_json(art / "payment_count_diagnostics.json", count_rows)
    write_json(art / "error_decomposition.json", decomp_rows)
    write_json(art / "expire_landmark_diagnostics.json", expire_rows)
    write_json(art / "amount_proxy_sensitivity.json", amount_sensitivity)
    write_json(art / "prediction_replay.json", replay)

    # baselines means
    write_json(
        art / "b0_150.json",
        {
            str(L): float(
                frame[(frame.temporal_partition == "initial_train") & (frame.landmark_days == L)][
                    "y_early"
                ].mean()
            )
            for L in cfg.landmarks_days
        },
    )

    elapsed = time.perf_counter() - t0
    env = {
        "python": sys.version,
        "platform": platform.platform(),
        "sklearn": sklearn.__version__,
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "random_state": cfg.analysis["random_state"],
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": elapsed,
        "d2150_candidate_fits": 32,
    }
    write_json(art / "run_environment.json", env)
    summary = {
        "milestone": "M4.D1",
        "status": "complete",
        "elapsed_seconds": elapsed,
        "replay_ok": all(v["ok"] for v in replay.values()),
        "selected_d2150": {
            L: {
                k: selected_d2150[L][k]
                for k in ("max_iter", "max_leaf_nodes", "min_samples_leaf", "l2_regularization", "projected_validation_rmse")
            }
            for L in map(str, cfg.landmarks_days)
        },
        "artifacts_dir": str(art),
    }
    write_json(art / "m4_d1_run_summary.json", summary)
    return summary
