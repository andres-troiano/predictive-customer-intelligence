"""Build and validate the machine-readable M4 scientific freeze manifest."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from customer_intelligence.m4.io_util import write_json
from customer_intelligence.m4.seeds_e import load_bootstrap_seed_manifest


def _load(path: Path) -> Any:
    return json.loads(path.read_text())


def build_m4_freeze_manifest(repo_root: Path) -> dict[str, Any]:
    art_c1 = repo_root / "artifacts/m4/c1"
    art_c2 = repo_root / "artifacts/m4/c2"
    art_d1 = repo_root / "artifacts/m4/d1"
    art_d2 = repo_root / "artifacts/m4/d2"
    cfg_c1 = _load(repo_root / "configs/m4_c1.json")
    cfg_c2 = _load(repo_root / "configs/m4_c2.json")
    cfg_d1 = _load(repo_root / "configs/m4_d1.json")
    cfg_d2 = _load(repo_root / "configs/m4_d2.json")
    cfg_e = _load(repo_root / "configs/m4_e.json")
    seeds = load_bootstrap_seed_manifest(str(repo_root / "configs/m4_bootstrap_seeds.json"))

    selected_c1 = _load(art_c1 / "selected_models.json")
    selected_d3 = _load(art_c2 / "selected_d3.json")
    d1_sum = _load(art_d1 / "m4_d1_run_summary.json") if (art_d1 / "m4_d1_run_summary.json").exists() else {}
    d2_cands = _load(art_d2 / "candidates.json") if (art_d2 / "candidates.json").exists() else {}

    # Extract D2 winners by min validation RMSE from candidates if structured that way
    def pick_min_rmse(rows: list[dict[str, Any]] | None) -> dict[str, Any] | None:
        if not rows:
            return None
        return min(rows, key=lambda r: float(r.get("validation_rmse", r.get("rmse", 1e99))))

    selected_d2: dict[str, Any] = {}
    if isinstance(d2_cands, dict):
        for key, rows in d2_cands.items():
            if isinstance(rows, list) and rows and isinstance(rows[0], dict):
                if any(k in rows[0] for k in ("validation_rmse", "rmse", "candidate_id")):
                    best = pick_min_rmse(rows)
                    if best:
                        selected_d2[key] = best

    # Ridge lambda freeze (not alpha)
    ridge = {}
    for L in ("30", "60"):
        block = selected_c1.get(L) or selected_c1.get(int(L)) or {}
        # structure may vary
        d1 = block.get("D1") or block.get("d1") or {}
        if isinstance(d1, dict):
            ridge[L] = {
                "selected_lambda": d1.get("lambda", d1.get("selected_lambda", d1.get("alpha"))),
                "refit_rule": "alpha_refit = n_refit * selected_lambda",
                "note": "Freeze lambda; do not freeze training-fold alpha",
            }

    # Try alternate selected_c1 shapes
    if not ridge.get("30"):
        # common shape: {"landmarks": {"30": {"D1": {...}}}}
        for root in (selected_c1, selected_c1.get("selected", {}), selected_c1.get("models", {})):
            if not isinstance(root, dict):
                continue
            for L in (30, 60, "30", "60"):
                node = root.get(L) or root.get(str(L))
                if isinstance(node, dict) and "D1" in node:
                    d1 = node["D1"]
                    ridge[str(L)] = {
                        "selected_lambda": d1.get("lambda", d1.get("selected_lambda")),
                        "candidate_id": d1.get("candidate_id"),
                        "refit_rule": "alpha_refit = n_refit * selected_lambda",
                    }

    m3c = _load(repo_root / "configs/m3_corrected.json")

    freeze = {
        "schema_version": "1.0",
        "milestone": "M4.F",
        "status": "scientific_freeze",
        "analytical_populations": {
            "F": "mature monetary remaining_payments_ntd at landmark",
            "R": "F ∩ inclusive-active risk set",
            "S": "structured comparator (observable_plan_days=30)",
            "nesting": "S ⊆ R ⊆ F",
        },
        "landmarks_days": [30, 60],
        "horizons": {"primary_monetary": 180, "auxiliary_structured_monetary": 150, "survival": 150},
        "partitions": {
            "training": "initial_train",
            "validation": "validation",
            "final_refit": "initial_train ∪ validation (M5 only)",
            "held_out": "held_out (reserved; never used in M4)",
        },
        "cutoffs": {
            "initial_fit_outcomes_available": "2015-11-01",
            "validation_observation": "2016-07-01",
            "final_refit": "2016-07-01",
            "held_out_acquisition": ["2016-07-01", "2016-09-30"],
            "administrative_observation_end": "2017-03-31",
        },
        "expected_validation_counts": cfg_e["analysis"]["expected_counts"]["validation"],
        "feature_policy": {
            "source": "M4 feature allowlists in configs/m4_c1.json and landmark FEATURE_CATALOG",
            "missing_value_policy": "model-specific preprocessing; train-fold fit only",
            "unseen_category_policy": "Ridge/GB unseen handling as in M4.C1",
            "no_future_outcomes_in_operational_inference": True,
        },
        "monetary_target": {
            "column": "remaining_payments_ntd",
            "projection": "scored metrics use max(pred, 0); raw retained",
            "no_winsorization": True,
            "no_log_transform": True,
        },
        "candidate_grids": {
            "c1_ridge_lambda": cfg_c1.get("analysis", {}).get("ridge_lambda_grid")
            or cfg_c1.get("models", {}).get("ridge", {}),
            "c1_gbr": cfg_c1.get("analysis", {}).get("gbr_grid") or cfg_c1.get("models", {}).get("gbr", {}),
            "c2_gbr": cfg_c2.get("analysis", {}).get("gbr_grid") or cfg_c2.get("models", {}),
            "d1_gbr": cfg_d1.get("analysis", {}).get("gbr_grid") or cfg_d1.get("models", {}),
            "d2_gbr": cfg_d2.get("analysis", {}).get("gbr_grid") or cfg_d2.get("models", {}),
        },
        "selected_models": {
            "c1": selected_c1,
            "c2_d3": selected_d3,
            "d1_summary": {
                k: d1_sum.get(k)
                for k in ("selected", "selected_models", "best_candidates", "status")
                if k in d1_sum
            }
            or d1_sum,
            "d2_candidates_best_effort": selected_d2,
        },
        "ridge_lambda_freeze": ridge,
        "m3_corrected_survival": {
            "config": "configs/m3_corrected.json",
            "optimizer": "L-BFGS-B",
            "specs": ["temporal", "full"],
            "analysis_keys": list((m3c.get("analysis") or {}).keys())[:30],
        },
        "primary_comparisons": [
            "L{L}: D2 vs B0 on F",
            "L{L}: D3 vs D2 on F",
            "L{L}: S2a-Full vs D2-R on R",
            "L{L}: S2b-Full vs S2a-Full on R",
            "D2 L60 vs D2 L30 on identical F",
        ],
        "secondary_note": "Includes D1/B0, hybrids, S2b vs D2-R, H150 S1 triples; not confirmatory primary",
        "bootstrap": {
            "m4_replicates": seeds["bootstrap_replicates_m4"],
            "m4_base_seed": seeds["bootstrap_seed"],
            "m5_replicates": seeds["m5"]["bootstrap_replicates"],
            "m5_base_seed": seeds["m5"]["bootstrap_seed"],
            "m5_bonferroni_k": seeds["m5"]["bonferroni_k"],
            "seed_manifest": "configs/m4_bootstrap_seeds.json",
            "method": "paired customer resample; percentile 95% CI; SE = std(replicates, ddof=1)",
        },
        "tolerances": {
            "metric_rtol": cfg_e["analysis"].get("metric_rtol", 1e-9),
            "metric_atol": cfg_e["analysis"].get("metric_atol", 1e-6),
            "selection_rtol": 1e-9,
            "selection_atol": 1e-12,
        },
        "model_inventory_m5": {
            "F_H180": ["B0", "D1", "D2", "D3"],
            "R_H180": ["B0-R", "D2-R", "S2a-Full", "S2b-Full"],
            "S_baseline_H180": ["B0-S"],
            "S_H150": ["B0-150", "D2-150", "S1-KM", "S1-Temporal", "S1-Full"],
            "derived_operational": ["Hybrid-S2a", "Hybrid-S2b"],
            "predeclared_sensitivities": ["S2a-Temporal", "S2b-Temporal", "S2a-KM", "S2b-KM"],
            "sensitivity_rule": "Same refitted conditional monetary regressors as Full; no retuning",
            "survival_primary_source": "Corrected M3 Logistic Full",
            "km_reference": "Training-fitted Kaplan–Meier",
        },
        "refit_order_m5": [
            "Validate freeze manifest",
            "Rebuild train-dependent preprocessing on final_refit population",
            "Refit corrected M3 survival (frozen params)",
            "Refit B0 / B0-R / B0-S / B0-150 baselines",
            "Refit D1, D2, D3, D2-150, D2-R",
            "Refit S2a/S2b conditional regressors; marginalize Full/Temporal/KM",
            "Build Hybrid-S2a/S2b",
            "Generate operational predictions (PIT only)",
            "Evaluate held-out outcomes separately",
        ],
        "artifact_ownership": {
            "authoritative_d2": "data/interim/m4/d2/ (Full models; no S2b Temporal/KM required)",
            "m4e_sensitivity_cache": "data/interim/m4/e/",
            "seed_manifest": "configs/m4_bootstrap_seeds.json (version-controlled)",
            "freeze_manifest": "configs/m4_freeze.json (version-controlled)",
        },
    }
    return freeze


def validate_freeze_against_artifacts(repo_root: Path, freeze: dict[str, Any]) -> list[dict[str, Any]]:
    """Detect drift between freeze and authoritative selected artifacts."""
    issues: list[dict[str, Any]] = []
    selected_c1 = _load(repo_root / "artifacts/m4/c1/selected_models.json")
    if freeze["selected_models"]["c1"] != selected_c1:
        issues.append({"item": "c1_selected_models", "status": "mismatch"})
    selected_d3 = _load(repo_root / "artifacts/m4/c2/selected_d3.json")
    if freeze["selected_models"]["c2_d3"] != selected_d3:
        issues.append({"item": "c2_selected_d3", "status": "mismatch"})
    seeds = load_bootstrap_seed_manifest(str(repo_root / "configs/m4_bootstrap_seeds.json"))
    if freeze["bootstrap"]["m4_base_seed"] != seeds["bootstrap_seed"]:
        issues.append({"item": "bootstrap_seed", "status": "mismatch"})
    # Primary seed presence
    for lab in seeds["comparisons"]["primary"]:
        if lab not in seeds["seeds_by_label"]:
            issues.append({"item": "missing_primary_seed", "label": lab})
    if not issues:
        issues.append({"item": "all_checks", "status": "ok"})
    return issues


def write_freeze_manifest(repo_root: Path) -> dict[str, Any]:
    freeze = build_m4_freeze_manifest(repo_root)
    path = repo_root / "configs/m4_freeze.json"
    write_json(path, freeze)
    checks = validate_freeze_against_artifacts(repo_root, freeze)
    write_json(repo_root / "artifacts/m4/f/freeze_validation.json", {"checks": checks})
    freeze["_validation_checks"] = checks
    return freeze
