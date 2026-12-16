"""M3.C evaluation pipeline — frozen predictions only; no retraining."""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from customer_intelligence.m3b.evaluate import mean_daily_brier
from customer_intelligence.m3c.bootstrap import (
    bootstrap_auc_differences,
    bootstrap_calibration_gaps,
    bootstrap_scalar_differences,
    customer_mean_squared_error,
    paired_bootstrap_improvements,
    verify_mdb_equivalence,
)
from customer_intelligence.m3c.calibration import (
    calibration_in_the_large,
    expected_calibration_error,
    reliability_table,
)
from customer_intelligence.m3c.config import M3CConfig
from customer_intelligence.m3c.data import (
    LandmarkBundle,
    assert_held_out_excluded,
    load_landmark_bundle,
)
from customer_intelligence.m3c.figures import (
    fig_bootstrap_improvements,
    fig_calibration_gap_over_time,
    fig_capture_curves,
    fig_daily_event_mass,
    fig_reliability_h150,
    fig_structured_survival,
)
from customer_intelligence.m3c.integrity import (
    check_alignment,
    prediction_saturation,
    reconcile_m3b_metrics,
    reproduce_saved_predictions,
)
from customer_intelligence.m3c.interpret import interpret_full_model
from customer_intelligence.m3c.risk import (
    capture_lift_at_fractions,
    cumulative_gains_curve,
    random_targeting_reference,
)
from customer_intelligence.m3c.subgroups import evaluate_subgroups
from customer_intelligence.m3c.temporal import (
    daily_temporal_diagnostics,
    entitlement_relative_event_mass,
)


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")


def _checkpoint_calibration(bundle: LandmarkBundle, residual_day: int, n_bins: int) -> dict[str, Any]:
    y = bundle.Y[:, residual_day]
    out: dict[str, Any] = {"residual_day": residual_day, "models": {}}
    for key in ("km", "temporal", "full"):
        s = bundle.survival[key][:, residual_day]
        cil = calibration_in_the_large(s, y)
        if key == "km":
            rel = [
                {
                    "group": 0,
                    "n": cil["n"],
                    "pred_min": cil["mean_predicted_survival"],
                    "pred_max": cil["mean_predicted_survival"],
                    "mean_predicted_survival": cil["mean_predicted_survival"],
                    "observed_survival": cil["observed_survival"],
                    "signed_gap": cil["signed_gap"],
                    "signed_gap_pp": cil["signed_gap_pp"],
                    "observed_churn_count": cil["observed_churn_count"],
                    "wilson_low": None,
                    "wilson_high": None,
                    "note": "single_km_point",
                }
            ]
            ece = {"ece": abs(cil["signed_gap"]), "max_abs_gap": abs(cil["signed_gap"]), "n_groups": 1, "n": cil["n"]}
        else:
            rel = reliability_table(s, y, n_bins=n_bins)
            ece = expected_calibration_error(rel)
        out["models"][key] = {
            "calibration_in_the_large": cil,
            "reliability": rel,
            "ece": ece,
        }
    return out


def _risk_block(bundle: LandmarkBundle, residual_day: int, fractions: list[float]) -> dict[str, Any]:
    y = bundle.Y[:, residual_day]
    churn = 1.0 - y
    out: dict[str, Any] = {"residual_day": residual_day, "models": {}, "random_reference": random_targeting_reference(fractions)}
    for key in ("temporal", "full"):
        risk = 1.0 - bundle.survival[key][:, residual_day]
        out["models"][key] = {
            "targeting": capture_lift_at_fractions(risk, churn, fractions),
            "gains_curve": cumulative_gains_curve(risk, churn),
        }
    return out


def _structured_block(bundle: LandmarkBundle, checkpoints: dict[str, int]) -> dict[str, Any]:
    mask = bundle.customers["structured_comparator_eligible"].to_numpy(dtype=bool)
    idx = np.where(mask)[0]
    n = int(len(idx))
    Y = bundle.Y[idx]
    obs_curve = Y.mean(axis=0)
    pred_mean = {k: bundle.survival[k][idx].mean(axis=0) for k in ("km", "temporal", "full")}
    cal = {}
    for name, d in checkpoints.items():
        cal[name] = {
            k: calibration_in_the_large(bundle.survival[k][idx, d], Y[:, d])
            for k in ("km", "temporal", "full")
        }
    mdb = {k: mean_daily_brier(bundle.survival[k][idx], Y) for k in ("km", "temporal", "full")}
    # H150 discrimination
    d150 = checkpoints["H150"]
    from sklearn.metrics import roc_auc_score

    auc = {}
    for k in ("km", "temporal", "full"):
        risk = 1.0 - bundle.survival[k][idx, d150]
        churn = 1.0 - Y[:, d150]
        if len(np.unique(churn)) < 2:
            auc[k] = None
        elif np.allclose(risk, risk[0]):
            auc[k] = 0.5
        else:
            auc[k] = float(roc_auc_score(churn, risk))
    term = {k: bundle.survival[k][idx, -1] for k in ("temporal", "full")}
    het = {
        k: {
            "mean": float(np.mean(v)),
            "std": float(np.std(v)),
            "p10": float(np.quantile(v, 0.1)),
            "p50": float(np.quantile(v, 0.5)),
            "p90": float(np.quantile(v, 0.9)),
            "n_distinct_6dp": int(len(np.unique(np.round(v, 6)))),
        }
        for k, v in term.items()
    }
    # Compare to full population H150 gap
    full_gap = {
        k: calibration_in_the_large(bundle.survival[k][:, d150], bundle.Y[:, d150])["signed_gap_pp"]
        for k in ("km", "temporal", "full")
    }
    struct_gap = {k: cal["H150"][k]["signed_gap_pp"] for k in ("km", "temporal", "full")}
    return {
        "n": n,
        "population_share": n / len(bundle.customers),
        "mean_daily_brier": mdb,
        "h150_roc_auc": auc,
        "calibration_checkpoints": cal,
        "prediction_heterogeneity_h150": het,
        "observed_survival_curve": obs_curve.tolist(),
        "mean_predicted_survival": {k: v.tolist() for k, v in pred_mean.items()},
        "h150_gap_pp_structured_vs_full_population": {
            k: {"structured": struct_gap[k], "full_population": full_gap[k], "delta_pp": struct_gap[k] - full_gap[k]}
            for k in ("km", "temporal", "full")
        },
    }


def evaluate_landmark(cfg: M3CConfig, landmark: int, m3b_primary: dict[str, Any]) -> dict[str, Any]:
    analysis = cfg.analysis
    print(f"m3c: load L{landmark}", flush=True)
    bundle = load_landmark_bundle(cfg, landmark)
    assert_held_out_excluded(bundle.customers, analysis["held_out_partition"])

    expected_n = int(analysis["expected_validation_n"][str(landmark)])
    if len(bundle.customers) != expected_n:
        print(
            f"WARNING: validation n={len(bundle.customers)} != expected {expected_n}",
            flush=True,
        )

    # Selected C check
    c_check = {
        spec: {
            "expected": cfg.selected_C(landmark, spec),
            "saved": float(bundle.models[spec]["C"]),
            "model": float(bundle.models[spec]["model"].C),
            "match": bool(
                np.isclose(bundle.models[spec]["C"], cfg.selected_C(landmark, spec))
                and np.isclose(bundle.models[spec]["model"].C, cfg.selected_C(landmark, spec))
            ),
        }
        for spec in ("temporal", "full")
    }

    print(f"m3c: integrity L{landmark}", flush=True)
    alignment = check_alignment(bundle)
    reproduction = reproduce_saved_predictions(
        bundle,
        sample_n=int(analysis["reproduction_sample_customers"]),
        seed=int(analysis["reproduction_seed"]),
        atol=float(analysis["prediction_atol"]),
    )
    reconcile = reconcile_m3b_metrics(
        bundle, m3b_primary, atol=float(analysis["metric_atol"])
    )
    saturation = prediction_saturation(
        bundle,
        near_one=float(analysis["near_one_threshold"]),
        near_zero=float(analysis["near_zero_threshold"]),
    )

    print(f"m3c: calibration L{landmark}", flush=True)
    checkpoints = cfg.calibration_checkpoints(landmark)
    n_bins = int(analysis["n_calibration_bins"])
    calibration = {name: _checkpoint_calibration(bundle, d, n_bins) for name, d in checkpoints.items()}

    print(f"m3c: risk stratification L{landmark}", flush=True)
    fractions = [float(x) for x in analysis["targeting_fractions"]]
    risk = {
        name: _risk_block(bundle, d, fractions)
        for name, d in checkpoints.items()
        if name in ("H90", "H120", "H150")
    }

    print(f"m3c: subgroups L{landmark}", flush=True)
    subgroups = evaluate_subgroups(
        bundle,
        min_n=int(analysis["min_subgroup_n"]),
        min_events=int(analysis["min_subgroup_events"]),
        min_nonevents=int(analysis["min_subgroup_nonevents"]),
    )
    structured_n = int(bundle.customers["structured_comparator_eligible"].sum())
    expected_struct = int(analysis["expected_structured_validation_n"][str(landmark)])
    structured = _structured_block(bundle, checkpoints)
    structured["expected_n"] = expected_struct
    structured["reconciled"] = structured_n == expected_struct
    structured["n_observed"] = structured_n

    print(f"m3c: temporal diagnostics L{landmark}", flush=True)
    temporal = daily_temporal_diagnostics(bundle)
    relative_mass = entitlement_relative_event_mass(bundle)

    print(f"m3c: bootstrap L{landmark}", flush=True)
    n_boot = int(analysis["bootstrap_replicates"])
    seed = int(analysis["bootstrap_seed"])
    losses = {k: customer_mean_squared_error(bundle.survival[k], bundle.Y) for k in ("km", "temporal", "full")}
    mdb_equiv = {
        k: verify_mdb_equivalence(bundle.survival[k], bundle.Y) for k in ("km", "temporal", "full")
    }
    boot_mdb = paired_bootstrap_improvements(
        losses,
        n_boot=n_boot,
        seed=seed,
        pairs=[("temporal", "km"), ("full", "km"), ("full", "temporal")],
    )
    d150 = checkpoints["H150"]
    h150_sq = {
        k: (bundle.survival[k][:, d150] - bundle.Y[:, d150]) ** 2
        for k in ("km", "temporal", "full")
    }
    boot_h150_brier = bootstrap_scalar_differences(
        h150_sq,
        n_boot=n_boot,
        seed=seed + 1,
        pairs=[("temporal", "km"), ("full", "km"), ("full", "temporal")],
    )
    boot_gap = bootstrap_calibration_gaps(
        {k: bundle.survival[k][:, d150] for k in ("km", "temporal", "full")},
        bundle.Y[:, d150],
        n_boot=n_boot,
        seed=seed + 2,
    )
    boot_auc = bootstrap_auc_differences(
        {k: 1.0 - bundle.survival[k][:, d150] for k in ("temporal", "full")},
        1.0 - bundle.Y[:, d150],
        n_boot=n_boot,
        seed=seed + 3,
        pairs=[("full", "temporal")],
    )

    print(f"m3c: interpretation L{landmark}", flush=True)
    interpretation = interpret_full_model(bundle)

    # Figures
    print(f"m3c: figures L{landmark}", flush=True)
    fig_dir = cfg.figures_dir
    h150_cal = calibration["H150"]
    fig_reliability_h150(
        landmark=landmark,
        temporal_rows=h150_cal["models"]["temporal"]["reliability"],
        full_rows=h150_cal["models"]["full"]["reliability"],
        km_point={
            "mean_predicted_survival": h150_cal["models"]["km"]["calibration_in_the_large"][
                "mean_predicted_survival"
            ],
            "observed_survival": h150_cal["models"]["km"]["calibration_in_the_large"][
                "observed_survival"
            ],
        },
        out=fig_dir / f"reliability_h150_L{landmark}.png",
    )
    fig_capture_curves(
        landmark=landmark,
        temporal_curve=risk["H150"]["models"]["temporal"]["gains_curve"],
        full_curve=risk["H150"]["models"]["full"]["gains_curve"],
        out=fig_dir / f"capture_h150_L{landmark}.png",
    )
    fig_calibration_gap_over_time(
        landmark=landmark,
        residual_max=bundle.residual_max,
        gaps_pp={k: temporal["models"][k]["signed_gap_pp"] for k in ("km", "temporal", "full")},
        out=fig_dir / f"calibration_gap_over_time_L{landmark}.png",
    )
    fig_daily_event_mass(
        landmark=landmark,
        residual_max=bundle.residual_max,
        observed=temporal["models"]["full"]["observed_daily_event_count"],
        expected={
            "temporal": temporal["models"]["temporal"]["expected_daily_event_count"],
            "full": temporal["models"]["full"]["expected_daily_event_count"],
        },
        out=fig_dir / f"daily_event_mass_L{landmark}.png",
    )
    fig_structured_survival(
        landmark=landmark,
        residual_max=bundle.residual_max,
        observed=np.asarray(structured["observed_survival_curve"]),
        predicted={k: np.asarray(v) for k, v in structured["mean_predicted_survival"].items()},
        out=fig_dir / f"structured_survival_L{landmark}.png",
    )
    fig_bootstrap_improvements(
        landmark=landmark,
        pairs=boot_mdb["pairs"],
        out=fig_dir / f"bootstrap_mdb_improvements_L{landmark}.png",
    )

    return {
        "landmark_days": landmark,
        "n_validation": len(bundle.customers),
        "selected_C_check": c_check,
        "integrity": {
            "alignment": alignment,
            "reproduction": reproduction,
            "m3b_metric_reconciliation": reconcile,
            "prediction_saturation": saturation,
        },
        "calibration": calibration,
        "risk_stratification": risk,
        "subgroups": subgroups,
        "structured_comparator": structured,
        "temporal_diagnostics": temporal,
        "entitlement_relative_event_mass": relative_mass,
        "bootstrap": {
            "mdb_equivalence_verified": mdb_equiv,
            "mean_daily_brier_improvements": boot_mdb,
            "h150_brier_differences": boot_h150_brier,
            "h150_calibration_gaps": boot_gap,
            "h150_auc_differences": boot_auc,
            "interpretation_limits": [
                "Conditional on fitted models and observed validation cohorts",
                "Excludes model-training and hyperparameter-selection uncertainty",
                "Not a substitute for held-out evaluation or temporal shift robustness",
            ],
        },
        "interpretation": interpretation,
    }


def run_m3c(cfg: M3CConfig) -> dict[str, Any]:
    t0 = time.perf_counter()
    cfg.artifacts_dir.mkdir(parents=True, exist_ok=True)
    cfg.figures_dir.mkdir(parents=True, exist_ok=True)
    cfg.private_artifacts_dir.mkdir(parents=True, exist_ok=True)

    m3b_primary_all = json.loads(cfg.m3b_primary_results.read_text(encoding="utf-8"))
    results: dict[str, Any] = {}
    for landmark in sorted(cfg.landmarks):
        results[str(landmark)] = evaluate_landmark(
            cfg, landmark, m3b_primary_all[str(landmark)]
        )

    elapsed = time.perf_counter() - t0
    summary = {
        "milestone": "M3.C",
        "status": "complete",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "scope": "validation-only evaluation of frozen M3.B predictions; no retraining",
        "validation_used_for_m3b_selection": True,
        "results_by_landmark": results,
        "resource_use": {"elapsed_seconds": elapsed},
        "deferred": [
            "recalibration",
            "held_out_evaluation",
            "H180_extension",
            "structured_CLV_predictions",
            "causal_or_uplift_modeling",
        ],
    }
    _write_json(cfg.artifacts_dir / "m3c_run_summary.json", summary)
    _write_json(cfg.artifacts_dir / "calibration.json", {L: results[L]["calibration"] for L in results})
    _write_json(
        cfg.artifacts_dir / "risk_stratification.json",
        {L: results[L]["risk_stratification"] for L in results},
    )
    _write_json(cfg.artifacts_dir / "subgroups.json", {L: results[L]["subgroups"] for L in results})
    _write_json(
        cfg.artifacts_dir / "structured_comparator.json",
        {L: results[L]["structured_comparator"] for L in results},
    )
    _write_json(
        cfg.artifacts_dir / "temporal_diagnostics.json",
        {L: results[L]["temporal_diagnostics"] for L in results},
    )
    _write_json(cfg.artifacts_dir / "bootstrap.json", {L: results[L]["bootstrap"] for L in results})
    _write_json(
        cfg.artifacts_dir / "integrity.json",
        {L: results[L]["integrity"] for L in results},
    )
    _write_json(
        cfg.artifacts_dir / "interpretation.json",
        {L: results[L]["interpretation"] for L in results},
    )
    print(f"m3c: FINISHED in {elapsed:.1f}s", flush=True)
    return summary
