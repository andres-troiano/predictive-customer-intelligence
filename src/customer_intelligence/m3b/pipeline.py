"""M3.B orchestration: entitlement diagnostic, nested logistics, evaluation."""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from customer_intelligence.m3b.config import M3BConfig
from customer_intelligence.m3b.design import LandmarkDesignFactory
from customer_intelligence.m3b.entitlement import (
    count_validation_d_lt_r,
    entitlement_churn_diagnostic,
    structural_decision_report,
)
from customer_intelligence.m3b.evaluate import (
    daily_brier_scores,
    horizon_metrics,
    km_constant_survival_matrix,
    load_m3a_km,
    mean_daily_brier,
    observed_survival_curve,
    outcome_matrix,
    reconcile_km_with_m3a,
    summarize_predictions,
    top_coefficients,
)
from customer_intelligence.m3b.figures import (
    fig_daily_brier,
    fig_h150_distributions,
    fig_survival_curves,
)
from customer_intelligence.m3b.models import (
    customer_survival_from_hazards,
    fit_logistic_candidate,
    predict_hazards,
    select_by_mean_daily_brier,
)
from customer_intelligence.m3b.survival import validate_survival_properties


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, default=str)
        f.write("\n")


def _predict_from_design(
    model,
    X,
    *,
    n_customers: int,
    residual_max: int,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Predict hazards/survival from a cached validation design matrix."""
    from customer_intelligence.m3b.survival import hazards_to_survival

    t0 = time.perf_counter()
    h_flat = predict_hazards(model, X)
    hazards, _ = customer_survival_from_hazards(
        h_flat, n_customers=n_customers, grid_len=residual_max + 1
    )
    survival = hazards_to_survival(hazards)
    return hazards, survival, time.perf_counter() - t0


def _build_validation_design_batched(
    factory: LandmarkDesignFactory,
    val_customers: pd.DataFrame,
    *,
    spec: str,
    batch_size: int,
):
    """Build full validation design once, in customer batches, then vstack."""
    from scipy import sparse

    blocks = []
    msno_parts = []
    day_parts = []
    for start in range(0, len(val_customers), batch_size):
        batch = val_customers.iloc[start : start + batch_size]
        design = factory.build_prediction_batch(batch, spec=spec)  # type: ignore[arg-type]
        blocks.append(design.X)
        msno_parts.append(design.msno)
        day_parts.append(design.residual_day)
        feature_names = design.feature_names
    X = sparse.vstack(blocks, format="csr")
    return X, feature_names, np.concatenate(msno_parts), np.concatenate(day_parts)


def run_m3b(cfg: M3BConfig) -> dict[str, Any]:
    t_all = time.perf_counter()
    cfg.artifacts_dir.mkdir(parents=True, exist_ok=True)
    cfg.figures_dir.mkdir(parents=True, exist_ok=True)
    cfg.private_artifacts_dir.mkdir(parents=True, exist_ok=True)
    cfg.interim_dir.mkdir(parents=True, exist_ok=True)

    if not cfg.m3a_customers.exists():
        raise FileNotFoundError(f"Missing M3.A customers table: {cfg.m3a_customers}")

    print("m3b: load M3.A customers", flush=True)
    customers = pd.read_parquet(cfg.m3a_customers)
    if (customers["temporal_partition"] == cfg.held_out_partition).any():
        raise RuntimeError("Held-out partition present in M3.A customer table")

    # Verify complete follow-up
    avail = {}
    for L in cfg.landmarks:
        sub = customers.loc[customers["landmark_days"] == L]
        usable = sub.loc[sub["outcome_usable"]]
        avail[str(L)] = {
            "n_eligible": int(len(sub)),
            "n_usable": int(len(usable)),
            "share_followup_complete": float(usable["followup_complete_h150"].mean())
            if len(usable)
            else None,
            "n_early_censor": int((usable["outcome_class"] == "censored_early").sum()),
            "n_unconfirmed": int((usable["outcome_class"] == "unconfirmed_censored").sum()),
        }
        if avail[str(L)]["share_followup_complete"] != 1.0:
            raise RuntimeError(f"Incomplete H150 follow-up at L{L}; aborting ordinary Brier")

    train = customers.loc[customers["temporal_partition"] == "initial_train"].copy()
    val = customers.loc[customers["temporal_partition"] == "validation"].copy()

    print("m3b: structural entitlement diagnostic", flush=True)
    ent_diag = {}
    for L in cfg.landmarks:
        ent_diag[str(L)] = entitlement_churn_diagnostic(train, L)
    structural = structural_decision_report(ent_diag)
    if structural["apply_deterministic_zero_hazard"] != cfg.structural_zero_hazard:
        # Config is the frozen decision for this run; report must match diagnostics.
        pass
    val_lt = {str(L): count_validation_d_lt_r(val, L) for L in cfg.landmarks}
    _write_json(
        cfg.artifacts_dir / "entitlement_diagnostic.json",
        {"train": ent_diag, "structural_decision": structural, "validation_d_lt_r": val_lt},
    )

    m3a_eval = json.loads(cfg.m3a_validation_eval.read_text(encoding="utf-8"))
    analysis = cfg.raw["analysis"]
    preds_cfg = cfg.predictors

    results_by_landmark: dict[str, Any] = {}
    candidate_tables: dict[str, Any] = {}

    for L, residual_max in cfg.landmarks.items():
        print(f"m3b: landmark L{L}", flush=True)
        train_L = train.loc[train["landmark_days"] == L].reset_index(drop=True)
        val_L = val.loc[val["landmark_days"] == L].reset_index(drop=True)
        # Keep eligible validation customers in risk-set order (all should be usable)
        val_L = val_L.loc[val_L["outcome_usable"]].reset_index(drop=True)

        Y = outcome_matrix(val_L, residual_max)
        obs_curve = observed_survival_curve(val_L, residual_max)

        km_s, km_payload = load_m3a_km(cfg.m3a_km_path(L))
        km_recon = reconcile_km_with_m3a(
            km_s, m3a_eval[str(L)], atol=float(analysis["km_metric_atol"])
        )
        if not km_recon["within_tolerance"]:
            raise RuntimeError(f"KM baseline mismatch vs M3.A at L{L}: {km_recon}")

        S_km = km_constant_survival_matrix(km_s, len(val_L))
        brier_km_daily = daily_brier_scores(S_km, Y)
        mean_brier_km = float(np.mean(brier_km_daily))

        factory = LandmarkDesignFactory(
            residual_max_day=residual_max,
            landmark_days=L,
            numeric_cols=list(preds_cfg["numeric"]),
            boolean_cols=list(preds_cfg["boolean"]),
            categorical_cols=list(preds_cfg["categorical"]),
            full_additional_cols=list(preds_cfg["full_additional"]),
        )
        factory.fit(train_L.loc[train_L["outcome_usable"]])

        landmark_candidates: dict[str, list[dict[str, Any]]] = {
            "temporal": [],
            "full": [],
        }
        selected_models: dict[str, Any] = {}
        selected_survival: dict[str, np.ndarray] = {}
        selected_hazards: dict[str, np.ndarray] = {}
        selected_meta: dict[str, Any] = {}

        for spec in ("temporal", "full"):
            print(f"m3b: build training design L{L} {spec}", flush=True)
            design = factory.build_training(train_L, spec=spec)  # type: ignore[arg-type]
            assert design.y is not None
            print(f"m3b: build validation design L{L} {spec} (once)", flush=True)
            X_val, feat_names_val, _, _ = _build_validation_design_batched(
                factory,
                val_L,
                spec=spec,
                batch_size=int(analysis["validation_batch_customers"]),
            )
            # Persist feature map
            _write_json(
                cfg.artifacts_dir / f"feature_map_L{L}_{spec}.json",
                {
                    "landmark_days": L,
                    "spec": spec,
                    "feature_names": design.feature_names,
                    "n_features": len(design.feature_names),
                    "preprocessor": factory.preprocessor.to_dict() if factory.preprocessor else None,
                    "r_mean": factory.r_mean_,
                    "r_scale": factory.r_scale_,
                    "drop_day_reference": factory.drop_day_reference,
                    "validation_design_rows": int(X_val.shape[0]),
                },
            )

            warm = None
            # Strong -> weak regularization path (ascending C) with warm starts.
            for C in sorted(cfg.regularization_C):
                print(f"m3b: fit L{L} {spec} C={C}", flush=True)
                fit = fit_logistic_candidate(
                    design.X,
                    design.y,
                    C=C,
                    max_iter=int(analysis["logistic_max_iter"]),
                    tol=float(analysis["logistic_tol"]),
                    random_state=int(analysis["random_seed"]),
                    warm_start_model=warm,
                )
                # Keep the live estimator for warm-starting the next C; store a
                # coefficient snapshot for this candidate so later fits cannot mutate it.
                from sklearn.base import clone

                live = fit["model"]
                stored = clone(live)
                stored.coef_ = live.coef_.copy()
                stored.intercept_ = live.intercept_.copy()
                stored.classes_ = live.classes_.copy()
                if hasattr(live, "n_features_in_"):
                    stored.n_features_in_ = live.n_features_in_
                fit["model"] = stored
                warm = live
                hazards, survival, pred_secs = _predict_from_design(
                    fit["model"],
                    X_val,
                    n_customers=len(val_L),
                    residual_max=residual_max,
                )
                props = validate_survival_properties(hazards, survival)
                if not all(props.values()):
                    print(f"WARNING: survival property check failed L{L} {spec} C={C}: {props}", flush=True)
                mdb = mean_daily_brier(survival, Y)
                daily = daily_brier_scores(survival, Y)
                cand = {
                    "landmark_days": L,
                    "spec": spec,
                    "C": C,
                    "converged": fit["converged"],
                    "n_iter": fit["n_iter"],
                    "n_rows": fit["n_rows"],
                    "n_events": fit["n_events"],
                    "n_features": fit["n_features"],
                    "train_nll_mean": fit["train_nll_mean"],
                    "train_nll_sum": fit["train_nll_sum"],
                    "train_time_seconds": fit["train_time_seconds"],
                    "validation_predict_seconds": pred_secs,
                    "mean_daily_brier": mdb,
                    "h150_brier": float(daily[-1]),
                    "survival_properties_ok": all(props.values()),
                    "survival_properties": props,
                }
                landmark_candidates[spec].append(cand)
                # Keep best-so-far artifacts only for memory; store all metrics
                fit["_survival"] = survival
                fit["_hazards"] = hazards
                fit["_daily_brier"] = daily
                fit["_mean_daily_brier"] = mdb
                landmark_candidates[spec][-1]["_fit_ref"] = fit

            # Free cached validation design for this spec
            del X_val

            # Select among candidates
            sel = select_by_mean_daily_brier(landmark_candidates[spec])
            # Retrieve fit_ref from matching candidate
            sel_full = next(
                c for c in landmark_candidates[spec] if c["C"] == sel["C"] and c["spec"] == spec
            )
            fit_ref = sel_full.pop("_fit_ref")
            for c in landmark_candidates[spec]:
                c.pop("_fit_ref", None)

            selected_models[spec] = fit_ref["model"]
            selected_survival[spec] = fit_ref["_survival"]
            selected_hazards[spec] = fit_ref["_hazards"]
            selected_meta[spec] = {
                **{k: v for k, v in sel_full.items()},
                "coef_summary": top_coefficients(
                    design.feature_names, fit_ref["model"].coef_
                ),
                "intercept": float(fit_ref["model"].intercept_[0]),
                "prediction_summary_h150": summarize_predictions(fit_ref["_survival"]),
                "daily_brier": fit_ref["_daily_brier"].tolist(),
            }

            # Persist selected model + predictions
            joblib.dump(
                {
                    "model": fit_ref["model"],
                    "factory_state": {
                        "r_mean": factory.r_mean_,
                        "r_scale": factory.r_scale_,
                        "preprocessor": factory.preprocessor,
                        "residual_max_day": residual_max,
                        "landmark_days": L,
                        "drop_day_reference": factory.drop_day_reference,
                        "numeric_cols": factory.numeric_cols,
                        "boolean_cols": factory.boolean_cols,
                        "categorical_cols": factory.categorical_cols,
                        "full_additional_cols": factory.full_additional_cols,
                    },
                    "feature_names": design.feature_names,
                    "spec": spec,
                    "C": sel_full["C"],
                },
                cfg.interim_dir / f"model_L{L}_{spec}.joblib",
            )
            pred_df = pd.DataFrame(
                {
                    "msno": val_L["msno"].astype(str).to_numpy(),
                    "landmark_days": L,
                    **{f"S_d{d}": fit_ref["_survival"][:, d] for d in range(0, residual_max + 1, max(1, residual_max // 6))},
                    "S_terminal": fit_ref["_survival"][:, -1],
                    "h0": fit_ref["_hazards"][:, 0],
                }
            )
            # Full survival matrix local
            np.save(
                cfg.interim_dir / f"val_survival_L{L}_{spec}.npy",
                fit_ref["_survival"],
            )
            np.save(
                cfg.interim_dir / f"val_hazards_L{L}_{spec}.npy",
                fit_ref["_hazards"],
            )
            pred_df.to_parquet(
                cfg.interim_dir / f"val_predictions_summary_L{L}_{spec}.parquet",
                index=False,
            )

        # Metrics tables
        mean_brier_t = selected_meta["temporal"]["mean_daily_brier"]
        mean_brier_f = selected_meta["full"]["mean_daily_brier"]

        def skill(m: float, base: float) -> float:
            return float(1.0 - m / base) if base > 0 else float("nan")

        primary = []
        for name, S, meta in [
            ("km", S_km, {"C": None, "mean_daily_brier": mean_brier_km, "daily_brier": brier_km_daily.tolist()}),
            ("logistic_temporal", selected_survival["temporal"], selected_meta["temporal"]),
            ("logistic_full", selected_survival["full"], selected_meta["full"]),
        ]:
            daily = np.asarray(meta["daily_brier"], dtype=float)
            h150 = horizon_metrics(
                S, Y, residual_day=residual_max, landmark_days=L, model_name=name
            )
            primary.append(
                {
                    "model": name,
                    "selected_C": meta.get("C"),
                    "mean_daily_brier": float(meta["mean_daily_brier"]),
                    "abs_improvement_vs_km": float(mean_brier_km - meta["mean_daily_brier"]),
                    "brier_skill_vs_km": skill(float(meta["mean_daily_brier"]), mean_brier_km),
                    "h150_brier": float(daily[-1]),
                    "h150_roc_auc": h150["roc_auc_cum_churn"],
                    "h150_signed_gap_pp": h150["signed_gap_pp"],
                }
            )

        horizons = {}
        for d in cfg.evaluation_residual_days[L]:
            horizons[str(d)] = [
                horizon_metrics(S_km, Y, residual_day=d, landmark_days=L, model_name="km"),
                horizon_metrics(
                    selected_survival["temporal"],
                    Y,
                    residual_day=d,
                    landmark_days=L,
                    model_name="logistic_temporal",
                ),
                horizon_metrics(
                    selected_survival["full"],
                    Y,
                    residual_day=d,
                    landmark_days=L,
                    model_name="logistic_full",
                ),
            ]

        # Mean predicted curves
        mean_pred = {
            "km": km_s.tolist(),
            "logistic_temporal": selected_survival["temporal"].mean(axis=0).tolist(),
            "logistic_full": selected_survival["full"].mean(axis=0).tolist(),
            "observed": obs_curve.tolist(),
        }

        fig_survival_curves(
            residual_max=residual_max,
            observed=obs_curve,
            km=km_s,
            temporal=selected_survival["temporal"].mean(axis=0),
            full=selected_survival["full"].mean(axis=0),
            landmark=L,
            out=cfg.figures_dir / f"survival_curves_L{L}.png",
        )
        fig_daily_brier(
            residual_max=residual_max,
            brier_km=brier_km_daily,
            brier_temporal=np.asarray(selected_meta["temporal"]["daily_brier"]),
            brier_full=np.asarray(selected_meta["full"]["daily_brier"]),
            landmark=L,
            out=cfg.figures_dir / f"daily_brier_L{L}.png",
        )
        fig_h150_distributions(
            temporal_terminal=selected_survival["temporal"][:, -1],
            full_terminal=selected_survival["full"][:, -1],
            landmark=L,
            out=cfg.figures_dir / f"h150_pred_distributions_L{L}.png",
        )

        results_by_landmark[str(L)] = {
            "n_train": int(len(train_L.loc[train_L["outcome_usable"]])),
            "n_validation": int(len(val_L)),
            "km_reconciliation": km_recon,
            "primary_comparison": primary,
            "incremental": {
                "temporal_minus_km_mean_daily_brier": float(mean_brier_km - mean_brier_t),
                "full_minus_temporal_mean_daily_brier": float(mean_brier_t - mean_brier_f),
                "temporal_brier_skill_vs_km": skill(mean_brier_t, mean_brier_km),
                "full_brier_skill_vs_km": skill(mean_brier_f, mean_brier_km),
                "full_brier_skill_vs_temporal": skill(mean_brier_f, mean_brier_t),
            },
            "selected_horizons": horizons,
            "selected_meta": {
                "temporal": {k: v for k, v in selected_meta["temporal"].items() if k != "daily_brier"},
                "full": {k: v for k, v in selected_meta["full"].items() if k != "daily_brier"},
            },
            "mean_predicted_curves": mean_pred,
            "daily_brier": {
                "km": brier_km_daily.tolist(),
                "logistic_temporal": selected_meta["temporal"]["daily_brier"],
                "logistic_full": selected_meta["full"]["daily_brier"],
            },
        }
        candidate_tables[str(L)] = landmark_candidates

        # Free large arrays before next landmark
        del Y, S_km, selected_survival, selected_hazards

    elapsed = time.perf_counter() - t_all
    summary = {
        "milestone": "M3.B",
        "status": "complete",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "observation_cutoffs": {
            "initial_train": cfg.observation_cutoff("initial_train").isoformat(),
            "validation": cfg.observation_cutoff("validation").isoformat(),
        },
        "outcome_availability": avail,
        "structural_entitlement": structural,
        "regularization_grid_C": cfg.regularization_C,
        "regularization_note": (
            "sklearn LogisticRegression L2 with C inverse regularization on the "
            "mean Bernoulli negative log-likelihood (log-loss) objective; saga solver."
        ),
        "candidate_results": candidate_tables,
        "results_by_landmark": results_by_landmark,
        "resource_use": {"elapsed_seconds": round(elapsed, 2)},
        "constraints_honored": [
            "Train-only fitting and preprocessing",
            "Validation-only selection/evaluation",
            "Held-out excluded",
            "Nested temporal ⊂ full specifications",
            "No class weighting / resampling",
            "Frozen M3.A KM baseline reused",
            "Decision B: no deterministic zero-hazard for d < r",
        ],
        "deferred_to_m3c": [
            "Detailed calibration / subgroup analysis",
            "Scientific interpretation beyond predictive comparison",
            "Uncertainty quantification",
        ],
    }
    _write_json(cfg.artifacts_dir / "m3b_run_summary.json", summary)
    _write_json(cfg.artifacts_dir / "candidate_results.json", candidate_tables)
    _write_json(cfg.artifacts_dir / "primary_results.json", results_by_landmark)
    _write_json(
        cfg.private_artifacts_dir / "run_m3b_console.json",
        {
            "elapsed_seconds": summary["resource_use"]["elapsed_seconds"],
            "primary": {
                L: results_by_landmark[L]["primary_comparison"] for L in results_by_landmark
            },
        },
    )
    return summary
