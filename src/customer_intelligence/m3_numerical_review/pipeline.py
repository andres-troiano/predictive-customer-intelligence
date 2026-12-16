"""Run bounded M3 numerical convergence and feature-integrity review."""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn
from scipy import sparse

from customer_intelligence.m0.config import find_repo_root
from customer_intelligence.m3b.design import LandmarkDesignFactory
from customer_intelligence.m3b.evaluate import (
    daily_brier_scores,
    horizon_metrics,
    mean_daily_brier,
    outcome_matrix,
)
from customer_intelligence.m3b.survival import hazards_to_survival
from customer_intelligence.m3c.calibration import (
    calibration_in_the_large,
    equal_frequency_groups,
    expected_calibration_error,
    reliability_table,
)
from customer_intelligence.m3_numerical_review.design_audit import (
    audit_design,
    load_train_customers,
    restore_factory,
)
from customer_intelligence.m3_numerical_review.objective import (
    evaluate_objective,
    reparameterize_absorb_r_known,
    sigmoid,
)
from customer_intelligence.m3_numerical_review.reference_fit import (
    fit_lbfgs_reference,
    predict_hazards_batched,
)
from customer_intelligence.m3_numerical_review.ties import analyze_prediction_ties


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=_json_default), encoding="utf-8")


def _json_default(o: Any):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    return str(o)


def _strip_heavy(audit: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in audit.items() if k not in {"design", "factory", "X", "y", "feature_names"}}


def _prediction_diffs(a: np.ndarray, b: np.ndarray) -> dict[str, float]:
    d = np.abs(a - b)
    return {
        "max_abs": float(np.max(d)),
        "mean_abs": float(np.mean(d)),
        "p50_abs": float(np.quantile(d, 0.5)),
        "p95_abs": float(np.quantile(d, 0.95)),
        "p99_abs": float(np.quantile(d, 0.99)),
    }


def _val_metrics(S: np.ndarray, Y: np.ndarray, landmark: int, residual_max: int) -> dict[str, Any]:
    mdb = mean_daily_brier(S, Y)
    daily = daily_brier_scores(S, Y)
    h150 = horizon_metrics(S, Y, residual_day=residual_max, landmark_days=landmark, model_name="ref")
    rel = reliability_table(S[:, -1], Y[:, -1], n_bins=10)
    ece = expected_calibration_error(rel)
    return {
        "mean_daily_brier": mdb,
        "h150_brier": float(daily[-1]),
        "h150_roc_auc": h150["roc_auc_cum_churn"],
        "h150_signed_gap_pp": h150["signed_gap_pp"],
        "h150_ece": ece["ece"],
        "h150_max_abs_group_gap": ece["max_abs_gap"],
    }


def _score_validation(
    factory: LandmarkDesignFactory,
    model_coef: np.ndarray,
    intercept: float,
    val_customers: pd.DataFrame,
    *,
    spec: str,
    residual_max: int,
    batch_customers: int = 2000,
) -> tuple[np.ndarray, np.ndarray]:
    """Return hazards, survival matrices for validation customers."""
    n = len(val_customers)
    grid_len = residual_max + 1
    hazards = np.empty((n, grid_len), dtype=float)
    for start in range(0, n, batch_customers):
        stop = min(start + batch_customers, n)
        batch = val_customers.iloc[start:stop]
        design = factory.build_prediction_batch(batch, spec=spec)
        h_flat = predict_hazards_batched(
            design.X, coef=model_coef, intercept=intercept
        )
        hazards[start:stop] = h_flat.reshape(stop - start, grid_len)
    survival = hazards_to_survival(hazards)
    return hazards, survival


def run_numerical_review(repo_root: Path | None = None) -> dict[str, Any]:
    t0 = time.perf_counter()
    root = repo_root or find_repo_root()
    artifacts = root / "artifacts" / "m3_numerical_review"
    interim = root / "data" / "interim" / "m3_numerical_review"
    artifacts.mkdir(parents=True, exist_ok=True)
    interim.mkdir(parents=True, exist_ok=True)

    customers_path = root / "data" / "interim" / "m3a" / "survival_customers.parquet"
    m3b_interim = root / "data" / "interim" / "m3b"

    models = {}
    for L in (30, 60):
        for spec in ("temporal", "full"):
            models[(L, spec)] = joblib.load(m3b_interim / f"model_L{L}_{spec}.joblib")

    design_results = {}
    objective_results = {}
    reparam_results = {}

    # ---- Design + objective + reparameterization for all four ----
    for L, spec in models:
        print(f"review: design+objective L{L} {spec}", flush=True)
        train = load_train_customers(customers_path, L)
        audit = audit_design(models[(L, spec)], train)
        X, y = audit["X"], audit["y"]
        names = audit["feature_names"]
        model = models[(L, spec)]["model"]
        C = float(model.C)
        coef = np.asarray(model.coef_, dtype=float).ravel()
        intercept = float(model.intercept_[0])

        # annotate top gradients with names
        obj = evaluate_objective(X, y, coef=coef, intercept=intercept, C=C)
        for item in obj["top_abs_feature_gradients_sum"]:
            item["feature"] = names[item["index"]]

        # reparameterization: absorb r_known into intercept
        w_new, b_new, meta = reparameterize_absorb_r_known(coef, intercept, names)
        # verify logit identity on a sample of rows then full max via batches
        max_abs_logit = 0.0
        max_abs_p = 0.0
        for start in range(0, X.shape[0], 500_000):
            stop = min(start + 500_000, X.shape[0])
            Xb = X[start:stop]
            z0 = np.asarray(Xb @ coef).ravel() + intercept
            z1 = np.asarray(Xb @ w_new).ravel() + b_new
            max_abs_logit = max(max_abs_logit, float(np.max(np.abs(z0 - z1))))
            p0 = sigmoid(z0)
            p1 = sigmoid(z1)
            max_abs_p = max(max_abs_p, float(np.max(np.abs(p0 - p1))))
        obj_new = evaluate_objective(X, y, coef=w_new, intercept=b_new, C=C)
        reparam = {
            **meta,
            "max_abs_logit_diff": max_abs_logit,
            "max_abs_prob_diff": max_abs_p,
            "delta_nll_sum": obj_new["nll_sum"] - obj["nll_sum"],
            "delta_l2_sum": obj_new["l2_penalty_sum"] - obj["l2_penalty_sum"],
            "delta_objective_sum": obj_new["objective_sum"] - obj["objective_sum"],
            "original_objective_sum": obj["objective_sum"],
            "reparam_objective_sum": obj_new["objective_sum"],
        }

        # indicator reparameterization note: if before+equals+after = r_known = 1,
        # adding constant c to all three indicator coefs and subtracting c from intercept
        # leaves logits unchanged when exactly one fires; but they already sum with dependency.
        # Minimum L2 among {before,equals,after} under constraint that relative contrasts fixed:
        # shift so that mean of the three coefs moves toward zero while adjusting intercept.
        b_c = coef[names.index("day_before_entitlement_end")]
        e_c = coef[names.index("day_equals_entitlement_end")]
        a_c = coef[names.index("day_after_entitlement_end")]
        mean_ind = (b_c + e_c + a_c) / 3.0
        w_ind = coef.copy()
        w_ind[names.index("day_before_entitlement_end")] = b_c - mean_ind
        w_ind[names.index("day_equals_entitlement_end")] = e_c - mean_ind
        w_ind[names.index("day_after_entitlement_end")] = a_c - mean_ind
        # When r_known=1 and exactly one indicator is 1, logit shift = -mean_ind from indicators
        # compensated by intercept += mean_ind
        b_ind = intercept + mean_ind
        # Also absorb r_known if present
        if abs(w_ind[names.index("r_known")]) > 0:
            b_ind = b_ind + w_ind[names.index("r_known")]
            w_ind[names.index("r_known")] = 0.0
        obj_ind = evaluate_objective(X, y, coef=w_ind, intercept=b_ind, C=C)
        # verify logits
        max_abs_logit_ind = 0.0
        for start in range(0, X.shape[0], 500_000):
            stop = min(start + 500_000, X.shape[0])
            Xb = X[start:stop]
            z0 = np.asarray(Xb @ coef).ravel() + intercept
            z1 = np.asarray(Xb @ w_ind).ravel() + b_ind
            max_abs_logit_ind = max(max_abs_logit_ind, float(np.max(np.abs(z0 - z1))))
        reparam["indicator_mean_shift"] = {
            "mean_indicator_coef": mean_ind,
            "max_abs_logit_diff": max_abs_logit_ind,
            "delta_l2_sum": obj_ind["l2_penalty_sum"] - obj["l2_penalty_sum"],
            "delta_objective_sum": obj_ind["objective_sum"] - obj["objective_sum"],
            "note": "Shift removes common level from before/equals/after into intercept; valid when indicators partition r_known=1 rows.",
        }

        key = f"L{L}_{spec}"
        design_results[key] = {
            **_strip_heavy(audit),
            "sklearn_version": sklearn.__version__,
        }
        objective_results[key] = obj
        reparam_results[key] = reparam

        # keep matrices for reference fits
        audit["_coef"] = coef
        audit["_intercept"] = intercept
        audit["_C"] = C
        models[(L, spec)]["_audit"] = audit

    _write_json(artifacts / "design_audit.json", design_results)
    _write_json(artifacts / "objective_diagnostics.json", objective_results)
    _write_json(artifacts / "reparameterization.json", reparam_results)

    # ---- Reference L-BFGS fits for Full (and Temporal if same issue) ----
    reference = {}
    comparisons = {}
    cust_all = pd.read_parquet(customers_path)

    for L, spec in [(30, "full"), (60, "full"), (30, "temporal"), (60, "temporal")]:
        # Always run Full; Temporal if r_known issue present (it is)
        print(f"review: L-BFGS reference L{L} {spec}", flush=True)
        audit = models[(L, spec)]["_audit"]
        X, y = audit["X"], audit["y"]
        names = audit["feature_names"]
        coef = audit["_coef"]
        intercept = audit["_intercept"]
        C = audit["_C"]
        # Initialize from reparameterized (lower penalty) copy for better start
        w_init, b_init, _ = reparameterize_absorb_r_known(coef, intercept, names)
        ref = fit_lbfgs_reference(X, y, C=C, w0=w_init, b0=b_init, maxiter=150, gtol=1e-8)
        # attach feature names on gradients
        for item in ref["diagnostics"]["top_abs_feature_gradients_sum"]:
            item["feature"] = names[item["index"]]

        # train hazard diffs vs original
        p_orig = predict_hazards_batched(X, coef=coef, intercept=intercept)
        p_ref = predict_hazards_batched(X, coef=ref["coef"], intercept=ref["intercept"])
        train_diff = _prediction_diffs(p_orig, p_ref)

        # persist reference model separately
        blob = {
            "coef": ref["coef"],
            "intercept": ref["intercept"],
            "C": C,
            "feature_names": names,
            "spec": spec,
            "landmark_days": L,
            "source": "lbfgs_reference",
            "original_m3b_C": C,
        }
        joblib.dump(blob, interim / f"reference_L{L}_{spec}.joblib")

        # validation comparison
        val = cust_all.loc[
            (cust_all["temporal_partition"] == "validation")
            & (cust_all["landmark_days"] == L)
            & (cust_all["survival_risk_set_eligible"])
        ].copy()
        # align to frozen prediction order
        summary = pd.read_parquet(
            m3b_interim / f"val_predictions_summary_L{L}_{spec}.parquet", columns=["msno"]
        )
        val["msno"] = val["msno"].astype(str)
        val = val.set_index("msno").loc[summary["msno"].astype(str)].reset_index()
        residual_max = int(models[(L, spec)]["factory_state"]["residual_max_day"])
        Y = outcome_matrix(val, residual_max)
        S_orig = np.load(m3b_interim / f"val_survival_L{L}_{spec}.npy")
        factory = restore_factory(models[(L, spec)])
        _, S_ref = _score_validation(
            factory, ref["coef"], ref["intercept"], val, spec=spec, residual_max=residual_max
        )
        np.save(interim / f"val_survival_reference_L{L}_{spec}.npy", S_ref)

        h150_diff = _prediction_diffs(S_orig[:, -1], S_ref[:, -1])
        metrics_orig = _val_metrics(S_orig, Y, L, residual_max)
        metrics_ref = _val_metrics(S_ref, Y, L, residual_max)

        # structured comparator
        # join structured flag
        import duckdb

        struct = duckdb.connect().execute(
            f"""
            SELECT CAST(msno AS VARCHAR) AS msno, structured_comparator_eligible
            FROM read_parquet('{(root / 'data/interim/m1c/landmarks_part_*.parquet').as_posix()}')
            WHERE temporal_partition='validation' AND landmark_days={L} AND survival_risk_set_eligible
            """
        ).fetchdf().drop_duplicates("msno")
        val2 = val.merge(struct, on="msno", how="left")
        smask = val2["structured_comparator_eligible"].fillna(False).to_numpy(dtype=bool)
        struct_orig = calibration_in_the_large(S_orig[smask, -1], Y[smask, -1])
        struct_ref = calibration_in_the_large(S_ref[smask, -1], Y[smask, -1])

        # L60 r=0
        r0 = None
        if L == 60:
            r = pd.to_numeric(val["remaining_entitlement_days"], errors="coerce")
            m = (r == 0).to_numpy()
            r0 = {
                "original": calibration_in_the_large(S_orig[m, -1], Y[m, -1]),
                "reference": calibration_in_the_large(S_ref[m, -1], Y[m, -1]),
            }

        key = f"L{L}_{spec}"
        reference[key] = {
            "success": ref["success"],
            "message": ref["message"],
            "nit": ref["nit"],
            "nfev": ref["nfev"],
            "runtime_seconds": ref["runtime_seconds"],
            "solver": ref["solver"],
            "intercept": ref["intercept"],
            "coef_r_known": float(ref["coef"][names.index("r_known")]),
            "coef_before": float(ref["coef"][names.index("day_before_entitlement_end")]),
            "coef_equals": float(ref["coef"][names.index("day_equals_entitlement_end")]),
            "coef_after": float(ref["coef"][names.index("day_after_entitlement_end")]),
            "diagnostics": ref["diagnostics"],
            "original_diagnostics": objective_results[key],
            "train_hazard_diff_vs_original": train_diff,
            "delta_objective_sum": ref["diagnostics"]["objective_sum"] - objective_results[key]["objective_sum"],
            "delta_nll_sum": ref["diagnostics"]["nll_sum"] - objective_results[key]["nll_sum"],
            "delta_l2_sum": ref["diagnostics"]["l2_penalty_sum"] - objective_results[key]["l2_penalty_sum"],
        }
        comparisons[key] = {
            "validation_h150_survival_diff": h150_diff,
            "metrics_original": metrics_orig,
            "metrics_reference": metrics_ref,
            "metric_deltas": {
                k: metrics_ref[k] - metrics_orig[k]
                for k in metrics_orig
                if isinstance(metrics_orig[k], (int, float)) and metrics_ref[k] is not None and metrics_orig[k] is not None
            },
            "structured_h150_calibration": {"original": struct_orig, "reference": struct_ref},
            "l60_r0_h150_calibration": r0,
        }

    _write_json(artifacts / "reference_fits.json", reference)
    _write_json(artifacts / "original_vs_reference.json", comparisons)

    # ---- Prediction ties for Full ----
    print("review: prediction-tie diagnostics", flush=True)
    ties = {}
    for L, groups in [(30, [4, 5, 7]), (60, [3, 4, 6])]:
        val = cust_all.loc[
            (cust_all["temporal_partition"] == "validation")
            & (cust_all["landmark_days"] == L)
            & (cust_all["survival_risk_set_eligible"])
        ].copy()
        summary = pd.read_parquet(
            m3b_interim / f"val_predictions_summary_L{L}_full.parquet", columns=["msno"]
        )
        val["msno"] = val["msno"].astype(str)
        val = val.set_index("msno").loc[summary["msno"].astype(str)].reset_index()
        S = np.load(m3b_interim / f"val_survival_L{L}_full.npy")
        residual_max = int(models[(L, "full")]["factory_state"]["residual_max_day"])
        Y = outcome_matrix(val, residual_max)
        train = load_train_customers(customers_path, L)
        # train H150 outcome
        train_Y = outcome_matrix(train, residual_max)
        ties[f"L{L}_full"] = analyze_prediction_ties(
            val,
            S[:, -1],
            target_groups=groups,
            train_customers=train,
            y_h150=Y[:, -1],
            train_y_h150=train_Y[:, -1],
        )
    _write_json(artifacts / "prediction_ties.json", ties)

    elapsed = time.perf_counter() - t0
    summary = {
        "milestone": "M3_numerical_review",
        "status": "complete",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "sklearn_version": sklearn.__version__,
        "elapsed_seconds": elapsed,
        "models_reviewed": [f"L{L}_{s}" for L, s in models],
        "key_findings_preview": {
            k: {
                "r_known_all_ones": design_results[k]["r_known_all_ones"],
                "dependency_holds": design_results[k]["before_plus_equals_plus_after_equals_r_known"],
                "coef_r_known": design_results[k]["coef_r_known"],
                "reparam_delta_objective_sum": reparam_results[k]["delta_objective_sum"],
                "reparam_max_abs_logit_diff": reparam_results[k]["max_abs_logit_diff"],
                "feature_grad_inf_norm_sum": objective_results[k]["feature_grad_inf_norm_sum"],
                "ref_delta_objective_sum": reference[k]["delta_objective_sum"],
                "val_h150_max_abs_diff": comparisons[k]["validation_h150_survival_diff"]["max_abs"],
                "val_mdb_delta": comparisons[k]["metric_deltas"].get("mean_daily_brier"),
            }
            for k in design_results
        },
        "artifact_dir": str(artifacts),
        "interim_dir": str(interim),
        "constraints_honored": [
            "did_not_overwrite_m3b_artifacts",
            "no_held_out",
            "no_recalibration",
            "no_hyperparameter_search",
        ],
    }
    _write_json(artifacts / "run_summary.json", summary)
    print(f"review: FINISHED in {elapsed:.1f}s", flush=True)
    return summary
