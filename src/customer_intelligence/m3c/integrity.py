"""Artifact integrity: alignment, model reproduction, metric reconcile, saturation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from customer_intelligence.m3b.design import LandmarkDesignFactory
from customer_intelligence.m3b.evaluate import (
    daily_brier_scores,
    horizon_metrics,
    mean_daily_brier,
)
from customer_intelligence.m3b.models import predict_hazards
from customer_intelligence.m3b.survival import hazards_to_survival
from customer_intelligence.m3c.config import M3CConfig
from customer_intelligence.m3c.data import LandmarkBundle, SPECS


def check_alignment(bundle: LandmarkBundle) -> dict[str, Any]:
    cust = bundle.customers
    n = len(cust)
    msno = cust["msno"].astype(str)
    issues: list[str] = []
    if msno.duplicated().any():
        issues.append("duplicate_msno")
    if int(msno.nunique()) != n:
        issues.append("nonunique_msno_count")
    for spec in SPECS:
        if bundle.survival[spec].shape != (n, bundle.residual_max + 1):
            issues.append(f"survival_shape_{spec}")
        if bundle.hazards[spec].shape != (n, bundle.residual_max + 1):
            issues.append(f"hazards_shape_{spec}")
    if bundle.survival["km"].shape != (n, bundle.residual_max + 1):
        issues.append("survival_shape_km")
    if bundle.Y.shape != (n, bundle.residual_max + 1):
        issues.append("outcome_shape")
    # Prediction grids independent of realized duration
    for spec in SPECS:
        if np.any(~np.isfinite(bundle.survival[spec])):
            issues.append(f"nonfinite_survival_{spec}")
    return {
        "n_customers": n,
        "n_unique_msno": int(msno.nunique()),
        "residual_max": bundle.residual_max,
        "grid_len": bundle.residual_max + 1,
        "ok": len(issues) == 0,
        "issues": issues,
    }


def _restore_factory(blob: dict[str, Any]) -> LandmarkDesignFactory:
    fs = blob["factory_state"]
    factory = LandmarkDesignFactory(
        residual_max_day=int(fs["residual_max_day"]),
        landmark_days=int(fs["landmark_days"]),
        numeric_cols=list(fs["numeric_cols"]),
        boolean_cols=list(fs["boolean_cols"]),
        categorical_cols=list(fs["categorical_cols"]),
        full_additional_cols=list(fs["full_additional_cols"]),
        drop_day_reference=int(fs["drop_day_reference"]),
        preprocessor=fs["preprocessor"],
        r_mean_=float(fs["r_mean"]),
        r_scale_=float(fs["r_scale"]),
    )
    return factory


def reproduce_saved_predictions(
    bundle: LandmarkBundle,
    *,
    sample_n: int,
    seed: int,
    atol: float,
) -> dict[str, Any]:
    """Reproduce hazards/survival from persisted models on a deterministic sample."""
    rng = np.random.default_rng(seed)
    n = len(bundle.customers)
    sample_n = min(sample_n, n)
    idx = np.sort(rng.choice(n, size=sample_n, replace=False))
    cust = bundle.customers.iloc[idx].reset_index(drop=True)
    out: dict[str, Any] = {"sample_n": int(sample_n), "seed": int(seed), "by_spec": {}}
    for spec in SPECS:
        blob = bundle.models[spec]
        model = blob["model"]
        factory = _restore_factory(blob)
        design = factory.build_prediction_batch(cust, spec=spec)
        # Feature order check
        if list(design.feature_names) != list(blob["feature_names"]):
            feat_mismatch = True
        else:
            feat_mismatch = False
        h_flat = predict_hazards(model, design.X)
        grid_len = bundle.residual_max + 1
        h = h_flat.reshape(sample_n, grid_len)
        s = hazards_to_survival(h)
        h_ref = bundle.hazards[spec][idx]
        s_ref = bundle.survival[spec][idx]
        max_abs_h = float(np.max(np.abs(h - h_ref)))
        max_abs_s = float(np.max(np.abs(s - s_ref)))
        out["by_spec"][spec] = {
            "saved_C": float(blob["C"]),
            "model_C": float(model.C),
            "C_matches_selected": bool(np.isclose(blob["C"], model.C)),
            "feature_order_match": not feat_mismatch,
            "n_features": int(len(blob["feature_names"])),
            "max_abs_hazard_diff": max_abs_h,
            "max_abs_survival_diff": max_abs_s,
            "within_atol": bool(max_abs_h <= atol and max_abs_s <= atol),
            "atol": atol,
        }
    out["ok"] = all(v["within_atol"] and v["C_matches_selected"] and v["feature_order_match"] for v in out["by_spec"].values())
    return out


def reconcile_m3b_metrics(
    bundle: LandmarkBundle,
    m3b_primary: dict[str, Any],
    *,
    atol: float,
) -> dict[str, Any]:
    rows = []
    expected = {r["model"]: r for r in m3b_primary["primary_comparison"]}
    name_map = {"km": "km", "temporal": "logistic_temporal", "full": "logistic_full"}
    for key, model_name in name_map.items():
        S = bundle.survival[key]
        mdb = mean_daily_brier(S, bundle.Y)
        daily = daily_brier_scores(S, bundle.Y)
        h150 = horizon_metrics(
            S,
            bundle.Y,
            residual_day=bundle.residual_max,
            landmark_days=bundle.landmark_days,
            model_name=model_name,
        )
        exp = expected[model_name]
        diffs = {
            "mean_daily_brier": abs(mdb - float(exp["mean_daily_brier"])),
            "h150_brier": abs(float(daily[-1]) - float(exp["h150_brier"])),
            "h150_roc_auc": abs(
                float(h150["roc_auc_cum_churn"] or 0.0) - float(exp["h150_roc_auc"] or 0.0)
            ),
        }
        rows.append(
            {
                "model": model_name,
                "recomputed_mean_daily_brier": mdb,
                "recomputed_h150_brier": float(daily[-1]),
                "recomputed_h150_roc_auc": h150["roc_auc_cum_churn"],
                "abs_diffs": diffs,
                "within_atol": all(v <= atol for v in diffs.values()),
            }
        )
    return {
        "atol": atol,
        "ok": all(r["within_atol"] for r in rows),
        "models": rows,
        "n_validation": int(m3b_primary.get("n_validation", len(bundle.customers))),
    }


def prediction_saturation(
    bundle: LandmarkBundle,
    *,
    near_one: float,
    near_zero: float,
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for spec in SPECS:
        s_term = bundle.survival[spec][:, -1]
        r = bundle.customers["remaining_entitlement_days"].to_numpy(dtype=float)
        y_term = bundle.Y[:, -1]
        near1 = s_term >= near_one
        near0 = s_term <= near_zero
        exact1 = s_term == 1.0
        exact0 = s_term == 0.0
        out[spec] = {
            "min": float(np.min(s_term)),
            "max": float(np.max(s_term)),
            "share_exact_0": float(np.mean(exact0)),
            "share_exact_1": float(np.mean(exact1)),
            "share_below_near_zero": float(np.mean(near0)),
            "share_above_near_one": float(np.mean(near1)),
            "n_above_near_one": int(np.sum(near1)),
            "near_one_remaining_entitlement": {
                "n": int(np.sum(near1)),
                "mean_r": float(np.nanmean(r[near1])) if near1.any() else None,
                "median_r": float(np.nanmedian(r[near1])) if near1.any() else None,
                "share_r_gt_horizon": float(np.mean(r[near1] > bundle.residual_max))
                if near1.any()
                else None,
                "min_r": float(np.nanmin(r[near1])) if near1.any() else None,
                "max_r": float(np.nanmax(r[near1])) if near1.any() else None,
            },
            "near_one_observed_survival": float(np.mean(y_term[near1])) if near1.any() else None,
            "note": (
                "Values at 1.0 can arise from cumulative hazards near machine zero "
                "when remaining entitlement extends through the horizon; inspect r distribution."
            ),
        }
    return out
