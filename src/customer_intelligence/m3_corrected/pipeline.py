"""Corrected M3.B grid + M3.C reproduction pipeline."""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import duckdb
import joblib
import numpy as np
import pandas as pd

from customer_intelligence.m3_corrected.config import M3CorrectedConfig
from customer_intelligence.m3_corrected.design_reduce import reduce_design
from customer_intelligence.m3_corrected.optimize import (
    check_acceptance,
    fit_candidate_lbfgs,
    predict_proba_csr,
)
from customer_intelligence.m3_corrected.tied_patterns import (
    HISTORICAL_PATTERNS,
    compare_fixed_feature_patterns,
)
from customer_intelligence.m3b.design import LandmarkDesignFactory
from customer_intelligence.m3b.evaluate import (
    daily_brier_scores,
    horizon_metrics,
    km_constant_survival_matrix,
    load_m3a_km,
    mean_daily_brier,
    observed_survival_curve,
    outcome_matrix,
    summarize_predictions,
    top_coefficients,
)
from customer_intelligence.m3b.models import select_by_mean_daily_brier
from customer_intelligence.m3b.survival import (
    event_probabilities,
    hazards_to_survival,
    validate_survival_properties,
)
from customer_intelligence.m3c.bootstrap import (
    bootstrap_calibration_gaps,
    customer_mean_squared_error,
    paired_bootstrap_improvements,
)
from customer_intelligence.m3c.calibration import (
    calibration_in_the_large,
    expected_calibration_error,
    reliability_table,
)
from customer_intelligence.m3c.figures import (
    fig_bootstrap_improvements,
    fig_calibration_gap_over_time,
    fig_capture_curves,
    fig_reliability_h150,
    fig_structured_survival,
)
from customer_intelligence.m3c.risk import capture_lift_at_fractions, cumulative_gains_curve
from customer_intelligence.m3c.subgroups import evaluate_subgroups
from customer_intelligence.m3c.temporal import daily_temporal_diagnostics
from customer_intelligence.m3b.figures import (
    fig_daily_brier,
    fig_h150_distributions,
    fig_survival_curves,
)


SPECS = ("temporal", "full")


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    def default(o):
        if isinstance(o, (np.floating, np.integer)):
            return o.item()
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, Path):
            return str(o)
        return str(o)

    path.write_text(json.dumps(payload, indent=2, default=default), encoding="utf-8")


def _load_customers(cfg: M3CorrectedConfig) -> pd.DataFrame:
    return pd.read_parquet(cfg.m3a_customers)


def _align_val(val: pd.DataFrame, order_msno: pd.Series) -> pd.DataFrame:
    val = val.copy()
    val["msno"] = val["msno"].astype(str)
    return val.set_index("msno").loc[order_msno.astype(str)].reset_index()


def _attach_structured(cfg: M3CorrectedConfig, val: pd.DataFrame, landmark: int) -> pd.DataFrame:
    struct = duckdb.connect().execute(
        f"""
        SELECT CAST(msno AS VARCHAR) AS msno, structured_comparator_eligible
        FROM read_parquet('{cfg.m1c_landmarks_glob}')
        WHERE temporal_partition='validation' AND landmark_days={int(landmark)}
          AND survival_risk_set_eligible
        """
    ).fetchdf().drop_duplicates("msno")
    out = val.merge(struct, on="msno", how="left")
    if out["structured_comparator_eligible"].isna().any():
        raise RuntimeError("missing structured flag")
    out["structured_comparator_eligible"] = out["structured_comparator_eligible"].astype(bool)
    acq = pd.to_datetime(out["acquisition_date"])
    out["acquisition_month_label"] = acq.dt.strftime("%Y-%m")
    return out


def _build_factory(cfg: M3CorrectedConfig, train_L: pd.DataFrame, landmark: int) -> LandmarkDesignFactory:
    pred = cfg.predictors
    residual_max = cfg.residual_max(landmark)
    factory = LandmarkDesignFactory(
        residual_max_day=residual_max,
        landmark_days=landmark,
        numeric_cols=list(pred["numeric"]),
        boolean_cols=list(pred["boolean"]),
        categorical_cols=list(pred["categorical"]),
        full_additional_cols=list(pred["full_additional"]),
        drop_day_reference=0,
    )
    factory.fit(train_L)
    return factory


def _score_validation(
    factory: LandmarkDesignFactory,
    val_L: pd.DataFrame,
    *,
    spec: str,
    coef: np.ndarray,
    intercept: float,
    residual_max: int,
    batch_customers: int,
) -> tuple[np.ndarray, np.ndarray, float]:
    t0 = time.perf_counter()
    n = len(val_L)
    grid = residual_max + 1
    hazards = np.empty((n, grid), dtype=np.float64)
    for start in range(0, n, batch_customers):
        stop = min(start + batch_customers, n)
        design = factory.build_prediction_batch(val_L.iloc[start:stop], spec=spec)
        # expand coef already full-space
        h = predict_proba_csr(design.X, coef=coef, intercept=intercept)
        hazards[start:stop] = h.reshape(stop - start, grid)
    survival = hazards_to_survival(hazards)
    return hazards, survival, time.perf_counter() - t0


def _prediction_change_stats(a: np.ndarray, b: np.ndarray) -> dict[str, Any]:
    d = np.abs(a - b)
    return {
        "mean_abs": float(np.mean(d)),
        "median_abs": float(np.median(d)),
        "p90_abs": float(np.quantile(d, 0.90)),
        "p95_abs": float(np.quantile(d, 0.95)),
        "p99_abs": float(np.quantile(d, 0.99)),
        "max_abs": float(np.max(d)),
        "share_gt_0p01": float(np.mean(d > 0.01)),
        "share_gt_0p05": float(np.mean(d > 0.05)),
        "share_gt_0p10": float(np.mean(d > 0.10)),
    }


def run_m3_corrected(cfg: M3CorrectedConfig) -> dict[str, Any]:
    t0 = time.perf_counter()
    analysis = cfg.analysis
    opt_cfg = analysis["optimizer"]
    acceptance = analysis["acceptance"]
    for d in (cfg.artifacts_dir, cfg.figures_dir, cfg.interim_dir, cfg.private_artifacts_dir):
        d.mkdir(parents=True, exist_ok=True)

    # Document acceptance criteria before looking at validation (written first)
    _write_json(
        cfg.artifacts_dir / "acceptance_criteria.json",
        {
            "defined_before_validation_inspection": True,
            "criteria": acceptance,
            "optimizer": opt_cfg,
            "parameterization": {
                "drop_all_ones_r_known": opt_cfg["drop_all_ones_r_known"],
                "drop_all_zero_columns": opt_cfg["drop_all_zero_columns"],
                "entitlement_indicators_retained": True,
                "note": (
                    "Dropping all-ones r_known is equivalent at the exact L2 optimum "
                    "(coef must be 0 with unpenalized intercept). Mapped back as coef=0."
                ),
            },
        },
    )

    customers = _load_customers(cfg)
    train = customers.loc[customers["temporal_partition"] == "initial_train"].copy()
    val = customers.loc[customers["temporal_partition"] == "validation"].copy()
    if (customers["temporal_partition"] == analysis["held_out_partition"]).any():
        # ensure we never use held-out in frames below
        pass

    m3b_primary = json.loads(cfg.m3b_primary_results.read_text(encoding="utf-8"))
    prior_obj = {}
    prior_path = cfg.numerical_review_dir / "objective_diagnostics.json"
    if prior_path.exists():
        prior_obj = json.loads(prior_path.read_text(encoding="utf-8"))

    all_candidates: dict[str, list[dict[str, Any]]] = {}
    selected: dict[str, Any] = {}
    results_by_landmark: dict[str, Any] = {}

    batch_cust = int(analysis["validation_batch_customers"])

    for L in sorted(cfg.landmarks):
        residual_max = cfg.residual_max(L)
        train_L = train.loc[
            (train["landmark_days"] == L) & (train["survival_risk_set_eligible"]) & (train["outcome_usable"])
        ].reset_index(drop=True)
        val_L = val.loc[
            (val["landmark_days"] == L) & (val["survival_risk_set_eligible"])
        ].reset_index(drop=True)
        # align to original M3.B order
        order = pd.read_parquet(
            cfg.m3b_interim_dir / f"val_predictions_summary_L{L}_temporal.parquet",
            columns=["msno"],
        )["msno"]
        val_L = _align_val(val_L, order)
        val_L = _attach_structured(cfg, val_L, L)
        Y = outcome_matrix(val_L, residual_max)
        km_s, _ = load_m3a_km(cfg.m3a_km_path(L))
        km_s = np.asarray(km_s[: residual_max + 1], dtype=float)
        S_km = km_constant_survival_matrix(km_s, len(val_L))
        obs_curve = observed_survival_curve(val_L, residual_max)

        print(f"m3_corrected: fit factory L{L}", flush=True)
        factory = _build_factory(cfg, train_L, L)
        landmark_selected = {}
        landmark_candidates = {}

        for spec in SPECS:
            print(f"m3_corrected: build train design L{L} {spec}", flush=True)
            design = factory.build_training(train_L, spec=spec)
            reduced = reduce_design(
                design.X,
                design.y,
                design.feature_names,
                drop_all_ones=bool(opt_cfg["drop_all_ones_r_known"]),
                drop_all_zeros=bool(opt_cfg["drop_all_zero_columns"]),
            )
            _write_json(
                cfg.artifacts_dir / f"parameterization_L{L}_{spec}.json",
                {
                    "landmark": L,
                    "spec": spec,
                    "n_features_full": len(reduced.feature_names_full),
                    "n_features_red": len(reduced.feature_names_red),
                    "dropped": reduced.dropped,
                    "feature_names_full": reduced.feature_names_full,
                    "feature_names_red": reduced.feature_names_red,
                },
            )

            # optional init from original M3.B selected model
            m3b_blob = None
            m3b_path = cfg.m3b_interim_dir / f"model_L{L}_{spec}.joblib"
            if m3b_path.exists():
                m3b_blob = joblib.load(m3b_path)

            warm_w = None
            warm_b = 0.0
            if m3b_blob is not None:
                # start first C from reparameterized M3.B (absorb r_known)
                w0 = np.asarray(m3b_blob["model"].coef_, dtype=float).ravel().copy()
                b0 = float(m3b_blob["model"].intercept_[0])
                if "r_known" in reduced.feature_names_full:
                    idx = reduced.feature_names_full.index("r_known")
                    b0 = b0 + float(w0[idx])
                    w0[idx] = 0.0
                warm_w, warm_b = w0, b0

            cands = []
            for C in sorted(cfg.regularization_C):
                print(f"m3_corrected: L-BFGS L{L} {spec} C={C}", flush=True)
                fit = fit_candidate_lbfgs(
                    reduced,
                    C=float(C),
                    w0_full=warm_w,
                    b0=warm_b,
                    maxiter=int(opt_cfg["maxiter"]),
                    gtol=float(opt_cfg["gtol"]),
                    ftol=float(opt_cfg["ftol"]),
                    batch_rows=int(opt_cfg["batch_rows"]),
                )
                acc = check_acceptance(fit, acceptance)
                # prior objective comparison when available (selected C only historically)
                prior_key = f"L{L}_{spec}"
                prior_cmp = None
                if prior_key in prior_obj and abs(float(C) - float(m3b_blob["C"] if m3b_blob else -1)) < 1e-12:
                    prior_j = float(prior_obj[prior_key]["objective_sum"])
                    prior_cmp = {
                        "prior_saga_objective_sum": prior_j,
                        "corrected_objective_sum": fit["diagnostics_full"]["objective_sum"],
                        "delta": fit["diagnostics_full"]["objective_sum"] - prior_j,
                        "not_worse": fit["diagnostics_full"]["objective_sum"]
                        <= prior_j * (1.0 + float(acceptance["objective_not_worse_than_prior_rel"])),
                    }
                    acc["prior_objective_ok"] = prior_cmp["not_worse"]
                    acc["accepted"] = bool(acc["accepted"] and prior_cmp["not_worse"])

                # validation score
                hazards, survival, pred_secs = _score_validation(
                    factory,
                    val_L,
                    spec=spec,
                    coef=fit["coef_full"],
                    intercept=fit["intercept"],
                    residual_max=residual_max,
                    batch_customers=batch_cust,
                )
                props = validate_survival_properties(hazards, survival)
                mdb = mean_daily_brier(survival, Y)
                daily = daily_brier_scores(survival, Y)
                cand = {
                    "landmark_days": L,
                    "spec": spec,
                    "C": float(C),
                    "accepted": bool(acc["accepted"]),
                    "acceptance": acc,
                    "converged": bool(acc["accepted"]),  # selection uses accepted as converged
                    "optimizer_success_flag": fit["success_flag"],
                    "message": fit["message"],
                    "nit": fit["nit"],
                    "nfev": fit["nfev"],
                    "train_rows": int(reduced.X_full.shape[0]),
                    "n_events": int(fit["diagnostics_full"]["n_events"]),
                    "n_features_full": len(reduced.feature_names_full),
                    "n_features_red": len(reduced.feature_names_red),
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
                    "runtime_seconds": fit["runtime_seconds"],
                    "validation_predict_seconds": pred_secs,
                    "mean_daily_brier": mdb,
                    "h150_brier": float(daily[-1]),
                    "survival_properties_ok": all(props.values()),
                    "prior_objective_comparison": prior_cmp,
                }
                # keep arrays only for accepted path selection later
                cand["_fit"] = fit
                cand["_survival"] = survival
                cand["_hazards"] = hazards
                cand["_daily"] = daily
                cands.append(cand)
                print(
                    f"  J={cand['objective_sum']:.3f} mdb={mdb:.6f} accepted={acc['accepted']} "
                    f"nit={fit['nit']} ginf={cand['feature_grad_inf_norm_sum']:.4g}",
                    flush=True,
                )
                if opt_cfg.get("warm_start_ascending_C"):
                    warm_w = fit["coef_full"]
                    warm_b = fit["intercept"]

            # select among accepted; if none accepted, fall back with flag
            landmark_candidates[spec] = cands
            sel = select_by_mean_daily_brier(cands)
            fit_ref = sel["_fit"]
            S_sel = sel["_survival"]
            H_sel = sel["_hazards"]
            # strip heavy
            for c in cands:
                c.pop("_fit", None)
                c.pop("_survival", None)
                c.pop("_hazards", None)
                c.pop("_daily", None)

            # persist selected
            joblib.dump(
                {
                    "coef": fit_ref["coef_full"],
                    "intercept": fit_ref["intercept"],
                    "C": sel["C"],
                    "spec": spec,
                    "landmark_days": L,
                    "feature_names": reduced.feature_names_full,
                    "feature_names_red": reduced.feature_names_red,
                    "dropped_columns": reduced.dropped,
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
                    "source": "m3_corrected_lbfgs",
                    "acceptance": sel["acceptance"],
                    "optimizer_meta": {
                        "method": "L-BFGS-B",
                        "nit": sel["nit"],
                        "nfev": sel["nfev"],
                        "message": sel["message"],
                    },
                },
                cfg.interim_dir / f"model_L{L}_{spec}.joblib",
            )
            np.save(cfg.interim_dir / f"val_survival_L{L}_{spec}.npy", S_sel)
            np.save(cfg.interim_dir / f"val_hazards_L{L}_{spec}.npy", H_sel)
            pd.DataFrame(
                {
                    "msno": val_L["msno"].astype(str),
                    "landmark_days": L,
                    "S_terminal": S_sel[:, -1],
                    "h0": H_sel[:, 0],
                }
            ).to_parquet(cfg.interim_dir / f"val_predictions_summary_L{L}_{spec}.parquet", index=False)

            # reproduction check on sample
            _, S_rep, _ = _score_validation(
                factory,
                val_L.iloc[:2000],
                spec=spec,
                coef=fit_ref["coef_full"],
                intercept=fit_ref["intercept"],
                residual_max=residual_max,
                batch_customers=batch_cust,
            )
            repro_max = float(np.max(np.abs(S_rep - S_sel[:2000])))

            landmark_selected[spec] = {
                "meta": {k: v for k, v in sel.items() if not k.startswith("_")},
                "survival": S_sel,
                "hazards": H_sel,
                "coef": fit_ref["coef_full"],
                "intercept": fit_ref["intercept"],
                "feature_names": reduced.feature_names_full,
                "reproduction_max_abs_diff_sample2000": repro_max,
                "coef_summary": top_coefficients(reduced.feature_names_full, fit_ref["coef_full"]),
                "prediction_summary_h150": summarize_predictions(S_sel),
            }

            key = f"L{L}_{spec}"
            all_candidates[key] = [
                {k: v for k, v in c.items() if not k.startswith("_")} for c in cands
            ]

        # Primary comparison table
        mean_brier_km = mean_daily_brier(S_km, Y)
        brier_km_daily = daily_brier_scores(S_km, Y)

        def skill(m, base):
            return float(1.0 - m / base) if base > 0 else float("nan")

        primary = []
        for name, S, spec_key in [
            ("km", S_km, None),
            ("logistic_temporal", landmark_selected["temporal"]["survival"], "temporal"),
            ("logistic_full", landmark_selected["full"]["survival"], "full"),
        ]:
            mdb = mean_daily_brier(S, Y)
            daily = daily_brier_scores(S, Y)
            h150 = horizon_metrics(S, Y, residual_day=residual_max, landmark_days=L, model_name=name)
            primary.append(
                {
                    "model": name,
                    "selected_C": None if spec_key is None else landmark_selected[spec_key]["meta"]["C"],
                    "accepted": True if spec_key is None else landmark_selected[spec_key]["meta"]["accepted"],
                    "mean_daily_brier": mdb,
                    "abs_improvement_vs_km": float(mean_brier_km - mdb),
                    "brier_skill_vs_km": skill(mdb, mean_brier_km),
                    "h150_brier": float(daily[-1]),
                    "h150_roc_auc": h150["roc_auc_cum_churn"],
                    "h150_signed_gap_pp": h150["signed_gap_pp"],
                }
            )

        # --- M3.C-style evaluation on corrected ---
        print(f"m3_corrected: evaluate L{L}", flush=True)
        checkpoints = {
            k: int(v) for k, v in analysis["calibration_checkpoints"][str(L)].items()
        }
        n_bins = int(analysis["n_calibration_bins"])
        calibration = {}
        for name, d in checkpoints.items():
            calibration[name] = {"residual_day": d, "models": {}}
            for key, S in [
                ("km", S_km),
                ("temporal", landmark_selected["temporal"]["survival"]),
                ("full", landmark_selected["full"]["survival"]),
            ]:
                s = S[:, d]
                y = Y[:, d]
                cil = calibration_in_the_large(s, y)
                if key == "km":
                    rel = [{"group": 0, "n": cil["n"], "mean_predicted_survival": cil["mean_predicted_survival"],
                            "observed_survival": cil["observed_survival"], "signed_gap": cil["signed_gap"],
                            "signed_gap_pp": cil["signed_gap_pp"]}]
                    ece = {"ece": abs(cil["signed_gap"]), "max_abs_gap": abs(cil["signed_gap"]), "n_groups": 1}
                else:
                    rel = reliability_table(s, y, n_bins=n_bins)
                    ece = expected_calibration_error(rel)
                calibration[name]["models"][key] = {"calibration_in_the_large": cil, "reliability": rel, "ece": ece}

        fractions = [float(x) for x in analysis["targeting_fractions"]]
        risk = {}
        for name in ("H90", "H120", "H150"):
            d = checkpoints[name]
            risk[name] = {"models": {}}
            churn = 1.0 - Y[:, d]
            for key in ("temporal", "full"):
                rpred = 1.0 - landmark_selected[key]["survival"][:, d]
                risk[name]["models"][key] = {
                    "targeting": capture_lift_at_fractions(rpred, churn, fractions),
                    "gains_curve": cumulative_gains_curve(rpred, churn),
                }

        # fake LandmarkBundle-like for subgroups/temporal
        class _B:
            pass

        bundle = _B()
        bundle.landmark_days = L
        bundle.residual_max = residual_max
        bundle.customers = val_L
        bundle.Y = Y
        bundle.survival = {
            "km": S_km,
            "temporal": landmark_selected["temporal"]["survival"],
            "full": landmark_selected["full"]["survival"],
        }
        bundle.hazards = {
            "temporal": landmark_selected["temporal"]["hazards"],
            "full": landmark_selected["full"]["hazards"],
        }
        bundle.km_curve = km_s
        subgroups = evaluate_subgroups(
            bundle,
            min_n=int(analysis.get("min_subgroup_n", 50)),
            min_events=int(analysis.get("min_subgroup_events", 10)),
            min_nonevents=int(analysis.get("min_subgroup_nonevents", 10)),
        )
        temporal = daily_temporal_diagnostics(bundle)

        # bootstrap
        losses = {
            k: customer_mean_squared_error(bundle.survival[k], Y)
            for k in ("km", "temporal", "full")
        }
        boot = paired_bootstrap_improvements(
            losses,
            n_boot=int(analysis["bootstrap_replicates"]),
            seed=int(analysis["bootstrap_seed"]),
            pairs=[("temporal", "km"), ("full", "km"), ("full", "temporal")],
        )
        boot_gap = bootstrap_calibration_gaps(
            {k: bundle.survival[k][:, -1] for k in ("km", "temporal", "full")},
            Y[:, -1],
            n_boot=int(analysis["bootstrap_replicates"]),
            seed=int(analysis["bootstrap_seed"]) + 2,
        )

        # structured
        smask = val_L["structured_comparator_eligible"].to_numpy(dtype=bool)
        structured = {"n": int(smask.sum())}
        for name, d in checkpoints.items():
            if name not in ("H90", "H120", "H150"):
                continue
            structured[name] = {
                k: calibration_in_the_large(bundle.survival[k][smask, d], Y[smask, d])
                for k in ("km", "temporal", "full")
            }
        structured["mean_daily_brier"] = {
            k: mean_daily_brier(bundle.survival[k][smask], Y[smask]) for k in ("km", "temporal", "full")
        }
        from sklearn.metrics import roc_auc_score

        d150 = checkpoints["H150"]
        structured["h150_roc_auc"] = {}
        for k in ("km", "temporal", "full"):
            risk_s = 1.0 - bundle.survival[k][smask, d150]
            churn_s = 1.0 - Y[smask, d150]
            if np.allclose(risk_s, risk_s[0]):
                structured["h150_roc_auc"][k] = 0.5
            else:
                structured["h150_roc_auc"][k] = float(roc_auc_score(churn_s, risk_s))
        rel_s = reliability_table(bundle.survival["full"][smask, d150], Y[smask, d150], n_bins=n_bins)
        structured["H150_ece_full"] = expected_calibration_error(rel_s)
        r = pd.to_numeric(val_L["remaining_entitlement_days"], errors="coerce").to_numpy()
        for label, m in [("r_eq_0", np.isfinite(r) & (r == 0)), ("r_gt_0", np.isfinite(r) & (r > 0))]:
            ii = np.where(smask & m)[0]
            structured[f"structured_{label}"] = calibration_in_the_large(
                bundle.survival["full"][ii, d150], Y[ii, d150]
            ) if len(ii) else {"n": 0}

        # original vs corrected prediction changes
        orig_vs = {}
        for spec in SPECS:
            S_orig = np.load(cfg.m3b_interim_dir / f"val_survival_L{L}_{spec}.npy")
            S_new = landmark_selected[spec]["survival"]
            orig_c = float(m3b_primary[str(L)]["primary_comparison"][
                1 if spec == "temporal" else 2
            ]["selected_C"])
            new_c = float(landmark_selected[spec]["meta"]["C"])
            same_c_note = "same_C" if abs(orig_c - new_c) < 1e-12 else "different_C_selected"
            # same-C corrected candidate survival already from grid; load from cand if needed
            orig_vs[spec] = {
                "original_selected_C": orig_c,
                "corrected_selected_C": new_c,
                "selection_change": same_c_note,
                "h150_prediction_change": _prediction_change_stats(S_orig[:, -1], S_new[:, -1]),
                "original_primary": m3b_primary[str(L)]["primary_comparison"][1 if spec == "temporal" else 2],
                "corrected_primary": primary[1 if spec == "temporal" else 2],
            }
            # r=0 evolution for L60 full
            if L == 60 and spec == "full":
                m = (r == 0)
                orig_vs[spec]["r0_h150"] = {
                    "original": calibration_in_the_large(S_orig[m, -1], Y[m, -1]),
                    "corrected": calibration_in_the_large(S_new[m, -1], Y[m, -1]),
                }
            # Fixed historical tied feature patterns (membership by features, not recalculated bins)
            key = f"L{L}_{spec}"
            if key in HISTORICAL_PATTERNS:
                orig_vs[spec]["tied_feature_patterns"] = compare_fixed_feature_patterns(
                    val_L,
                    Y[:, -1],
                    S_orig[:, -1],
                    S_new[:, -1],
                    HISTORICAL_PATTERNS[key],
                )

        # figures
        fig_survival_curves(
            residual_max=residual_max,
            observed=obs_curve,
            km=km_s,
            temporal=landmark_selected["temporal"]["survival"].mean(0),
            full=landmark_selected["full"]["survival"].mean(0),
            landmark=L,
            out=cfg.figures_dir / f"survival_curves_L{L}.png",
        )
        fig_daily_brier(
            residual_max=residual_max,
            brier_km=brier_km_daily,
            brier_temporal=daily_brier_scores(landmark_selected["temporal"]["survival"], Y),
            brier_full=daily_brier_scores(landmark_selected["full"]["survival"], Y),
            landmark=L,
            out=cfg.figures_dir / f"daily_brier_L{L}.png",
        )
        fig_h150_distributions(
            temporal_terminal=landmark_selected["temporal"]["survival"][:, -1],
            full_terminal=landmark_selected["full"]["survival"][:, -1],
            landmark=L,
            out=cfg.figures_dir / f"h150_pred_distributions_L{L}.png",
        )
        fig_reliability_h150(
            landmark=L,
            temporal_rows=calibration["H150"]["models"]["temporal"]["reliability"],
            full_rows=calibration["H150"]["models"]["full"]["reliability"],
            km_point={
                "mean_predicted_survival": calibration["H150"]["models"]["km"]["calibration_in_the_large"][
                    "mean_predicted_survival"
                ],
                "observed_survival": calibration["H150"]["models"]["km"]["calibration_in_the_large"][
                    "observed_survival"
                ],
            },
            out=cfg.figures_dir / f"reliability_h150_L{L}.png",
        )
        fig_capture_curves(
            landmark=L,
            temporal_curve=risk["H150"]["models"]["temporal"]["gains_curve"],
            full_curve=risk["H150"]["models"]["full"]["gains_curve"],
            out=cfg.figures_dir / f"capture_h150_L{L}.png",
        )
        fig_calibration_gap_over_time(
            landmark=L,
            residual_max=residual_max,
            gaps_pp={k: temporal["models"][k]["signed_gap_pp"] for k in ("km", "temporal", "full")},
            out=cfg.figures_dir / f"calibration_gap_over_time_L{L}.png",
        )
        fig_structured_survival(
            landmark=L,
            residual_max=residual_max,
            observed=Y[smask].mean(0),
            predicted={k: bundle.survival[k][smask].mean(0) for k in ("km", "temporal", "full")},
            out=cfg.figures_dir / f"structured_survival_L{L}.png",
        )
        fig_bootstrap_improvements(
            landmark=L,
            pairs=boot["pairs"],
            out=cfg.figures_dir / f"bootstrap_mdb_improvements_L{L}.png",
        )

        results_by_landmark[str(L)] = {
            "n_train": int(len(train_L)),
            "n_validation": int(len(val_L)),
            "primary_comparison": primary,
            "incremental": {
                "temporal_minus_km": primary[0]["mean_daily_brier"] - primary[1]["mean_daily_brier"],
                "full_minus_temporal": primary[1]["mean_daily_brier"] - primary[2]["mean_daily_brier"],
                "temporal_skill_vs_km": primary[1]["brier_skill_vs_km"],
                "full_skill_vs_km": primary[2]["brier_skill_vs_km"],
                "full_skill_vs_temporal": skill(primary[2]["mean_daily_brier"], primary[1]["mean_daily_brier"]),
            },
            "selected": {
                spec: {
                    "C": landmark_selected[spec]["meta"]["C"],
                    "accepted": landmark_selected[spec]["meta"]["accepted"],
                    "intercept": landmark_selected[spec]["intercept"],
                    "coef_summary": landmark_selected[spec]["coef_summary"],
                    "prediction_summary_h150": landmark_selected[spec]["prediction_summary_h150"],
                    "reproduction_max_abs_diff_sample2000": landmark_selected[spec][
                        "reproduction_max_abs_diff_sample2000"
                    ],
                    "nit": landmark_selected[spec]["meta"]["nit"],
                    "objective_sum": landmark_selected[spec]["meta"]["objective_sum"],
                }
                for spec in SPECS
            },
            "calibration": calibration,
            "risk_stratification": risk,
            "subgroups": subgroups,
            "temporal_diagnostics": {
                "full_gap_onset": temporal["full_gap_onset"],
                "models_brier_terminal": {
                    k: temporal["models"][k]["brier"][-1] for k in ("km", "temporal", "full")
                },
            },
            "bootstrap": boot,
            "bootstrap_h150_gaps": boot_gap,
            "structured_comparator": structured,
            "original_vs_corrected": orig_vs,
        }
        selected[str(L)] = landmark_selected

    elapsed = time.perf_counter() - t0
    summary = {
        "milestone": "M3_corrected",
        "status": "complete",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": elapsed,
        "historical_artifacts_preserved": True,
        "candidate_results": all_candidates,
        "results_by_landmark": {
            L: {k: v for k, v in results_by_landmark[L].items() if k != "subgroups"}
            for L in results_by_landmark
        },
        # subgroups are large; store separately
    }
    _write_json(cfg.artifacts_dir / "m3_corrected_run_summary.json", summary)
    _write_json(cfg.artifacts_dir / "candidate_results.json", all_candidates)
    _write_json(
        cfg.artifacts_dir / "primary_results.json",
        {L: results_by_landmark[L]["primary_comparison"] for L in results_by_landmark},
    )
    _write_json(
        cfg.artifacts_dir / "calibration.json",
        {L: results_by_landmark[L]["calibration"] for L in results_by_landmark},
    )
    _write_json(
        cfg.artifacts_dir / "original_vs_corrected.json",
        {L: results_by_landmark[L]["original_vs_corrected"] for L in results_by_landmark},
    )
    _write_json(
        cfg.artifacts_dir / "subgroups.json",
        {L: results_by_landmark[L]["subgroups"] for L in results_by_landmark},
    )
    _write_json(
        cfg.artifacts_dir / "structured_comparator.json",
        {L: results_by_landmark[L]["structured_comparator"] for L in results_by_landmark},
    )
    _write_json(
        cfg.artifacts_dir / "bootstrap.json",
        {L: results_by_landmark[L]["bootstrap"] for L in results_by_landmark},
    )
    # attach full results including subgroups for report writer convenience
    summary["results_by_landmark_full"] = results_by_landmark
    print(f"m3_corrected: FINISHED in {elapsed:.1f}s", flush=True)
    return summary
