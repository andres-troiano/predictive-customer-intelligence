"""Final corrected survival refit on pooled development (frozen C; no reselection)."""

from __future__ import annotations

import time
from typing import Any

import joblib
import numpy as np
import pandas as pd

from customer_intelligence.m3_corrected.config import load_m3_corrected_config
from customer_intelligence.m3_corrected.design_reduce import reduce_design
from customer_intelligence.m3_corrected.optimize import check_acceptance, fit_candidate_lbfgs
from customer_intelligence.m3_corrected.ordering import (
    ORDERING_CONVENTION,
    filter_partition_customers,
    sort_customers_canonical,
)
from customer_intelligence.m3_corrected.pipeline import SPECS, _build_factory, _score_validation
from customer_intelligence.m3a.km_daily import fit_daily_km
from customer_intelligence.m3b.survival import hazards_to_survival, validate_survival_properties
from customer_intelligence.m4.io_util import write_json
from customer_intelligence.m5.config import M5AConfig


def prepare_pooled_survival_customers(
    customers: pd.DataFrame,
    *,
    landmark: int,
) -> pd.DataFrame:
    """Usable risk-set customers from initial_train ∪ validation; exclude held_out."""
    parts = []
    for partition in ("initial_train", "validation"):
        parts.append(
            filter_partition_customers(
                customers,
                partition=partition,
                landmark=landmark,
                require_outcome_usable=True,
            )
        )
    out = pd.concat(parts, ignore_index=True)
    if out["temporal_partition"].eq("held_out").any():
        raise RuntimeError("held_out leaked into pooled survival training")
    if out["msno"].astype(str).duplicated().any():
        raise RuntimeError(f"duplicate msno in pooled survival L{landmark}")
    # Validation prediction grids must not be treated as likelihood rows beyond this pool.
    return sort_customers_canonical(out)


def refit_km_pooled(
    train: pd.DataFrame,
    *,
    landmark: int,
    residual_max: int,
    cutoff: str,
) -> dict[str, Any]:
    km = fit_daily_km(
        train["residual_duration_days"].to_numpy(dtype=int),
        train["event_indicator"].to_numpy(dtype=int),
        residual_max_day=residual_max,
        landmark_days=landmark,
        fit_partition="initial_train_union_validation",
        observation_cutoff=cutoff,
    )
    return {
        "km": km,
        "curve": km.survival.tolist(),
        "n_customers": int(km.n_customers),
        "n_events_total": int(km.n_events_total),
        "diagnostics": km.to_dict(),
    }


def refit_logistic_frozen(
    cfg: M5AConfig,
    *,
    landmark: int,
    spec: str,
    C: float,
    train_L: pd.DataFrame,
) -> dict[str, Any]:
    m3cfg = load_m3_corrected_config(
        path=cfg.path("m3_corrected_config"),
        repo_root=cfg.repo_root,
    )
    analysis = m3cfg.analysis
    opt_cfg = analysis["optimizer"]
    acceptance = analysis["acceptance"]
    residual_max = m3cfg.residual_max(landmark)

    factory = _build_factory(m3cfg, train_L, landmark)
    design = factory.build_training(train_L, spec=spec)
    # Likelihood uses pooled training person-days only — never validation prediction grids.
    reduced = reduce_design(
        design.X,
        design.y,
        design.feature_names,
        drop_all_ones=bool(opt_cfg["drop_all_ones_r_known"]),
        drop_all_zeros=bool(opt_cfg["drop_all_zero_columns"]),
    )
    fit = fit_candidate_lbfgs(
        reduced,
        C=float(C),
        w0_full=None,
        b0=0.0,
        maxiter=int(opt_cfg["maxiter"]),
        gtol=float(opt_cfg["gtol"]),
        ftol=float(opt_cfg["ftol"]),
        batch_rows=int(opt_cfg["batch_rows"]),
    )
    acc = check_acceptance(fit, acceptance)

    # Integrity: reconstruct survival on a small development subsample (not held-out).
    sample = train_L.iloc[: min(500, len(train_L))]
    hazards, survival, pred_secs = _score_validation(
        factory,
        sample,
        spec=spec,
        coef=fit["coef_full"],
        intercept=fit["intercept"],
        residual_max=residual_max,
        batch_customers=int(analysis["validation_batch_customers"]),
    )
    props = validate_survival_properties(hazards, survival)

    bundle = {
        "coef": fit["coef_full"],
        "intercept": fit["intercept"],
        "C": float(C),
        "spec": spec,
        "landmark_days": landmark,
        "feature_names": reduced.feature_names_full,
        "feature_names_red": reduced.feature_names_red,
        "dropped_columns": reduced.dropped,
        "customer_ordering": ORDERING_CONVENTION,
        "factory_state": {
            "r_mean": factory.r_mean_,
            "r_scale": factory.r_scale_,
            "preprocessor": factory.preprocessor,
            "residual_max_day": residual_max,
            "landmark_days": landmark,
            "drop_day_reference": factory.drop_day_reference,
            "numeric_cols": factory.numeric_cols,
            "boolean_cols": factory.boolean_cols,
            "categorical_cols": factory.categorical_cols,
            "full_additional_cols": factory.full_additional_cols,
        },
        "source": "m5_a_corrected_lbfgs_final_refit",
        "fit_partition": "initial_train_union_validation",
        "observation_cutoff": cfg.final_refit_cutoff,
        "acceptance": acc,
        "optimizer_meta": {
            "method": "L-BFGS-B",
            "nit": fit["nit"],
            "nfev": fit["nfev"],
            "message": fit["message"],
            "success_flag": fit["success_flag"],
        },
        "n_customers": int(len(train_L)),
        "train_rows": int(reduced.X_full.shape[0]),
        "n_events": int(fit["diagnostics_full"]["n_events"]),
        "n_features_full": len(reduced.feature_names_full),
        "n_features_red": len(reduced.feature_names_red),
    }
    return {
        "bundle": bundle,
        "fit": fit,
        "acceptance": acc,
        "reduced": reduced,
        "factory": factory,
        "diagnostics": {
            "landmark_days": landmark,
            "spec": spec,
            "C": float(C),
            "n_customers": int(len(train_L)),
            "person_day_rows": int(reduced.X_full.shape[0]),
            "n_events": int(fit["diagnostics_full"]["n_events"]),
            "n_features_full": len(reduced.feature_names_full),
            "n_features_red": len(reduced.feature_names_red),
            "dropped": reduced.dropped,
            "optimizer_success_flag": fit["success_flag"],
            "nit": fit["nit"],
            "nfev": fit["nfev"],
            "message": fit["message"],
            "accepted": bool(acc["accepted"]),
            "acceptance": acc,
            "nll_sum": fit["diagnostics_full"]["nll_sum"],
            "l2_penalty_sum": fit["diagnostics_full"]["l2_penalty_sum"],
            "objective_sum": fit["diagnostics_full"]["objective_sum"],
            "intercept_gradient_sum": fit["diagnostics_reduced"]["intercept_gradient_sum"],
            "feature_grad_inf_norm_sum": fit["diagnostics_reduced"]["feature_grad_inf_norm_sum"],
            "feature_grad_l2_norm_sum": fit["diagnostics_reduced"]["feature_grad_l2_norm_sum"],
            "relative_event_balance": fit["relative_event_balance"],
            "sum_predicted_hazards": fit["diagnostics_full"]["sum_predicted_hazards"],
            "abs_r_known_coef": fit["abs_r_known_coef"],
            "intercept": fit["intercept"],
            "coef_finite": bool(np.isfinite(fit["coef_full"]).all()),
            "survival_properties_ok": all(props.values()),
            "survival_properties": props,
            "sample_predict_seconds": pred_secs,
            "day_zero_S_mean_sample": float(survival[:, 0].mean()),
            "terminal_S_mean_sample": float(survival[:, -1].mean()),
            "partition_mix": train_L["temporal_partition"].value_counts().to_dict(),
            "event_count": int((train_L["event_indicator"] == 1).sum()),
            "censor_count": int((train_L["event_indicator"] == 0).sum()),
        },
    }


def run_survival_refit(cfg: M5AConfig) -> dict[str, Any]:
    t0 = time.perf_counter()
    interim = cfg.interim_dir / "survival"
    art = cfg.artifacts_dir / "survival"
    interim.mkdir(parents=True, exist_ok=True)
    art.mkdir(parents=True, exist_ok=True)

    customers = pd.read_parquet(cfg.path("m3a_customers"))
    if (customers["temporal_partition"] == "held_out").any() and False:
        pass  # held_out may exist in file but must never enter fit filters
    m3cfg = load_m3_corrected_config(
        path=cfg.path("m3_corrected_config"),
        repo_root=cfg.repo_root,
    )

    summary: dict[str, Any] = {"landmarks": {}, "elapsed_seconds": None}
    for L in cfg.landmarks_days:
        residual_max = m3cfg.residual_max(L)
        train_L = prepare_pooled_survival_customers(customers, landmark=L)
        print(f"m5.a survival: pooled L{L} n={len(train_L)}", flush=True)

        km_out = refit_km_pooled(
            train_L,
            landmark=L,
            residual_max=residual_max,
            cutoff=cfg.final_refit_cutoff,
        )
        write_json(art / f"km_daily_L{L}.json", km_out["diagnostics"])
        np.save(interim / f"km_curve_L{L}.npy", np.asarray(km_out["curve"], dtype=float))

        landmark_block: dict[str, Any] = {
            "n_customers": int(len(train_L)),
            "km": {
                "n_customers": km_out["n_customers"],
                "n_events_total": km_out["n_events_total"],
                "path": str((art / f"km_daily_L{L}.json").relative_to(cfg.repo_root)),
            },
            "logistic": {},
        }
        for spec in SPECS:
            C = float(cfg.raw["m3_selected_C"][str(L)][spec])
            print(f"m5.a survival: L-BFGS L{L} {spec} C={C}", flush=True)
            out = refit_logistic_frozen(
                cfg, landmark=L, spec=spec, C=C, train_L=train_L
            )
            path = interim / f"model_L{L}_{spec}.joblib"
            joblib.dump(out["bundle"], path)
            write_json(art / f"diagnostics_L{L}_{spec}.json", out["diagnostics"])
            landmark_block["logistic"][spec] = {
                **{k: out["diagnostics"][k] for k in out["diagnostics"] if k != "acceptance"},
                "model_path": str(path.relative_to(cfg.repo_root)),
                "accepted": out["diagnostics"]["accepted"],
            }
            if not out["diagnostics"]["accepted"]:
                raise RuntimeError(
                    f"M5.A survival acceptance failed for L{L} {spec}: {out['acceptance']}"
                )
            if not out["diagnostics"]["coef_finite"]:
                raise RuntimeError(f"Non-finite coefficients for L{L} {spec}")

        summary["landmarks"][str(L)] = landmark_block

    summary["elapsed_seconds"] = float(time.perf_counter() - t0)
    write_json(art / "survival_refit_summary.json", summary)
    return summary


def reconstruct_survival_from_bundle(
    bundle: dict[str, Any],
    customers: pd.DataFrame,
    *,
    batch_customers: int = 4000,
) -> tuple[np.ndarray, np.ndarray]:
    """Score a development customer frame with a serialized M5.A survival bundle."""
    from customer_intelligence.m3b.design import LandmarkDesignFactory
    from customer_intelligence.m3_corrected.optimize import predict_proba_csr

    st = bundle["factory_state"]
    factory = LandmarkDesignFactory(
        residual_max_day=int(st["residual_max_day"]),
        landmark_days=int(st["landmark_days"]),
        numeric_cols=list(st["numeric_cols"]),
        boolean_cols=list(st["boolean_cols"]),
        categorical_cols=list(st["categorical_cols"]),
        full_additional_cols=list(st["full_additional_cols"]),
        drop_day_reference=st["drop_day_reference"],
    )
    factory.r_mean_ = st["r_mean"]
    factory.r_scale_ = st["r_scale"]
    factory.preprocessor = st["preprocessor"]

    residual_max = int(st["residual_max_day"])
    n = len(customers)
    grid = residual_max + 1
    hazards = np.empty((n, grid), dtype=np.float64)
    for start in range(0, n, batch_customers):
        stop = min(start + batch_customers, n)
        design = factory.build_prediction_batch(
            customers.iloc[start:stop], spec=bundle["spec"]
        )
        h = predict_proba_csr(
            design.X, coef=bundle["coef"], intercept=float(bundle["intercept"])
        )
        hazards[start:stop] = h.reshape(stop - start, grid)
    survival = hazards_to_survival(hazards)
    return hazards, survival
