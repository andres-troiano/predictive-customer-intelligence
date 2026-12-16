"""M5.C orchestration: outcome-blind preflight, gated outcome access, evaluation."""

from __future__ import annotations

import copy
import json
import platform
import time
from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd
import sklearn

from customer_intelligence.m4.bootstrap_e import paired_delta_rmse_bootstrap
from customer_intelligence.m5.common_c import FROZEN_MODELS, write_json
from customer_intelligence.m5.config_c import M5CConfig
from customer_intelligence.m5.diagnostics_c import (
    calibration,
    cohorts,
    d3_diagnostics,
    error_concentration,
    expiration_at_landmark,
    l30_vs_l60,
    plan_price,
    s1_h150,
    s2_decomposition,
    segments,
    value_capture,
)
from customer_intelligence.m5.evaluate_c import build_frames, monetary_tables, run_cross_landmark, run_pairwise
from customer_intelligence.m5.freeze_b import verify_prediction_freeze
from customer_intelligence.m5.outcomes_c import (
    assert_preflight_gate,
    load_heldout_outcomes,
    outcome_reconciliation,
    payment_windows,
    plan_price_flags,
    record_outcome_access,
    survival_labels,
    survival_reconciliation,
)
from customer_intelligence.m5.preflight_b import _git_state
from customer_intelligence.m5.preflight_c import file_hash_snapshot, load_frozen, run_preflight, write_preflight_record
from customer_intelligence.m5.protocol import file_sha256
from customer_intelligence.m5.reconcile_c import reconcile_bootstraps, reconcile_findings
from customer_intelligence.m5.spec_c import build_evaluation_specification
from customer_intelligence.m5.survival_c import evaluate_survival, survival_ordering_vs_validation


def _dirs(cfg: M5CConfig) -> None:
    for d in (cfg.interim_dir, cfg.artifacts_dir, cfg.private_dir):
        d.mkdir(parents=True, exist_ok=True)


def run_preflight_stage(cfg: M5CConfig) -> dict[str, Any]:
    _dirs(cfg)
    print("m5.c: outcome-blind preflight", flush=True)
    pre = run_preflight(cfg)
    if not pre["ok"]:
        write_json(cfg.artifacts_dir / "preflight.json", {**pre, "record": {"preflight_complete": False}})
        print(f"m5.c: PREFLIGHT FAILED — stopping before outcome access: {pre['issues']}", flush=True)
        return {"ok": False, "stage": "preflight", "issues": pre["issues"]}
    spec = build_evaluation_specification(cfg, pre)
    spec_sha = write_json(cfg.path("eval_spec"), spec)
    if file_sha256(cfg.path("eval_spec")) != spec_sha:
        raise RuntimeError("evaluation specification hash mismatch after write")
    rec = write_preflight_record(cfg, pre, spec_sha)
    write_json(cfg.artifacts_dir / "freeze_snapshot_before_evaluation.json", {"taken_at_utc": datetime.now(timezone.utc).isoformat(), "sha256": file_hash_snapshot(cfg)})
    print(f"m5.c: preflight complete; spec sha256={spec_sha}", flush=True)
    return {"ok": True, "stage": "preflight", "evaluation_specification_sha256": spec_sha, "record": rec,
            "replay": pre["independent_replay"], "runtime_seconds": pre["runtime_seconds"]}


def _integrity_checks(cfg: M5CConfig, frames: dict[int, dict[str, pd.DataFrame]], primary: list[dict[str, Any]], tables: dict[str, Any]) -> dict[str, Any]:
    checks: dict[str, Any] = {}
    p1 = next(p for p in primary if p["id"] == "P1")
    F = frames[30]["F"]
    ref = paired_delta_rmse_bootstrap(F["y"].to_numpy(float), F["pred::D2"].to_numpy(float), F["pred::B0"].to_numpy(float), n_boot=200, seed=int(p1["seed"]))
    from customer_intelligence.m5.bootstrap_c import paired_rmse_bootstrap

    mine, _ = paired_rmse_bootstrap(F["y"].to_numpy(float), F["pred::D2"].to_numpy(float), F["pred::B0"].to_numpy(float), n_boot=200, seed=int(p1["seed"]), batch_size=37)
    checks["batched_bootstrap_matches_m4_reference_P1_200"] = {
        "ref_ci": [ref["ci95_low"], ref["ci95_high"]], "batched_ci": [mine["nominal_ci_low"], mine["nominal_ci_high"]],
        "ref_se": ref["bootstrap_se"], "batched_se": mine["bootstrap_se"],
        "identical": bool(ref["ci95_low"] == mine["nominal_ci_low"] and ref["ci95_high"] == mine["nominal_ci_high"] and ref["bootstrap_se"] == mine["bootstrap_se"]),
    }
    worst = 0.0
    for L in tables:
        for t in tables[L].values():
            for row in t["rows"]:
                worst = max(worst, float(row.get("remaining_vs_total_error_max_abs_diff") or 0.0))
    checks["total_value_vs_remaining_error_identity_max_abs"] = worst
    checks["primary_rmse_matches_table"] = []
    for p in primary:
        L = str(p["landmark"])
        pop = p["population"]
        rows = {r["model"]: r for r in tables[L][f"{pop}_H180"]["rows"]}
        da = abs(rows[p["model_a"]]["rmse"] - p["rmse_a"])
        db = abs(rows[p["model_b"]]["rmse"] - p["rmse_b"])
        checks["primary_rmse_matches_table"].append({"id": p["id"], "max_abs_diff": max(da, db)})
    checks["se_ratios_boot_over_delta_method"] = {p["id"]: p["se_ratio_boot_over_delta_method"] for p in primary}
    checks["invalid_replicates_primary"] = {p["id"]: p["n_invalid_replicates"] for p in primary}
    checks["degenerate_replicates_primary"] = {p["id"]: p["n_degenerate_replicates"] for p in primary}
    return checks


def _smoke_config(cfg: M5CConfig, n_boot: int) -> M5CConfig:
    """Engineering smoke run: few replicates, outputs isolated from reported artifacts."""
    raw = copy.deepcopy(cfg.raw)
    raw["bootstrap"]["n_replicates"] = int(n_boot)
    raw["bootstrap"]["survival_n_replicates"] = int(n_boot)
    for key in ("artifacts_dir", "private_artifacts_dir", "interim_dir"):
        raw["paths"][key] = f"{raw['paths'][key].rstrip('/')}/_smoke"
    return M5CConfig(repo_root=cfg.repo_root, raw=raw)


def run_evaluation_stage(base_cfg: M5CConfig, *, smoke_n_boot: int | None = None) -> dict[str, Any]:
    t0 = time.perf_counter()
    gate = assert_preflight_gate(base_cfg)
    access = record_outcome_access(base_cfg, gate, purpose=f"engineering_smoke_n_boot_{smoke_n_boot}" if smoke_n_boot else "evaluation")
    cfg = _smoke_config(base_cfg, smoke_n_boot) if smoke_n_boot else base_cfg
    _dirs(cfg)
    print(f"m5.c: outcome access recorded (first {access['first_outcome_access_utc']}); outputs -> {cfg.artifacts_dir}", flush=True)
    spec = json.loads(cfg.path("eval_spec").read_text())
    timings: dict[str, float] = {}

    t = time.perf_counter()
    outcomes = load_heldout_outcomes(cfg)
    pay = payment_windows(cfg, outcomes)
    mon_recon = outcome_reconciliation(outcomes, pay, cfg.raw["expected_counts"])
    r_rows = outcomes.loc[outcomes["monetary_label_mature"].astype(bool) & outcomes["survival_risk_set_eligible"].astype(bool)]
    lab = survival_labels(cfg, r_rows)
    surv_recon = survival_reconciliation(lab, outcomes)
    write_json(cfg.artifacts_dir / "label_reconciliation.json", {"monetary": mon_recon, "survival": surv_recon})
    timings["outcomes_and_labels"] = time.perf_counter() - t
    if not (mon_recon["ok"] and surv_recon["ok"]):
        print(f"m5.c: LABEL INTEGRITY ISSUES — stopping: {mon_recon['issues'] + surv_recon['issues']}", flush=True)
        return {"ok": False, "stage": "labels", "issues": mon_recon["issues"] + surv_recon["issues"]}

    t = time.perf_counter()
    frozen = {L: {m: load_frozen(cfg, L, m) for m in FROZEN_MODELS} for L in cfg.landmarks_days}
    frames = build_frames(cfg, frozen, outcomes, pay, lab)
    for L, fr in frames.items():
        for pop, X in fr.items():
            X.drop(columns=[c for c in X.columns if X[c].dtype == object and c not in ("msno", "acq_month", "landmark_lifecycle_state", "outcome_class", "censoring_reason")]).to_parquet(
                cfg.interim_dir / f"eval_frame_L{L}_{pop}.parquet", index=False
            )
    timings["frames"] = time.perf_counter() - t

    t = time.perf_counter()
    tables = monetary_tables(frames)
    write_json(cfg.artifacts_dir / "monetary_tables.json", tables)
    timings["monetary_tables"] = time.perf_counter() - t

    print("m5.c: primary bootstraps", flush=True)
    t = time.perf_counter()
    prim_specs = [p for p in spec["primary_comparisons"] if p["id"] != "P9"]
    primary, boots_p = run_pairwise(frames, prim_specs, cfg=cfg, bonferroni=True)
    cross, boots_c = run_cross_landmark(frames, next(p for p in spec["primary_comparisons"] if p["id"] == "P9"), cfg=cfg)
    timings["primary_bootstrap"] = time.perf_counter() - t
    write_json(cfg.artifacts_dir / "primary_comparisons.json", {"pairwise": primary, "cross_landmark": cross})

    print("m5.c: secondary / supplementary / exploratory bootstraps", flush=True)
    t = time.perf_counter()
    others_spec = [c for c in spec["non_primary_comparisons"] if c["family"] in ("secondary", "supplementary_h150", "exploratory")]
    others, boots_o = run_pairwise(frames, others_spec, cfg=cfg, bonferroni=False)
    timings["non_primary_bootstrap"] = time.perf_counter() - t
    write_json(cfg.artifacts_dir / "secondary_and_sensitivity_comparisons.json", others)

    print("m5.c: survival evaluation", flush=True)
    t = time.perf_counter()
    surv_seeds = {c["label"]: int(c["seed"]) for c in spec["non_primary_comparisons"] if c["family"] == "survival"}
    surv, boots_s = evaluate_survival(cfg, frames, surv_seeds)
    surv_order = survival_ordering_vs_validation(cfg, surv)
    write_json(cfg.artifacts_dir / "survival_evaluation.json", {"by_landmark": surv, "ordering_vs_validation": surv_order})
    timings["survival"] = time.perf_counter() - t

    print("m5.c: diagnostics", flush=True)
    t = time.perf_counter()
    atol = float(cfg.raw["numerical_tolerances"]["prediction_atol"])
    diag = cfg.raw["diagnostics"]
    flags = {L: plan_price_flags(cfg, outcomes.loc[outcomes["monetary_label_mature"].astype(bool)], L) for L in cfg.landmarks_days}
    results = {
        "d3": d3_diagnostics(frames),
        "s2_decomposition": s2_decomposition(frames, atol=atol),
        "expiration_at_landmark": expiration_at_landmark(frames),
        "calibration": calibration(frames, int(diag["monetary_calibration_groups"])),
        "value_capture": value_capture(frames, [float(x) for x in diag["capture_fractions"]]),
        "cohorts": cohorts(frames, list(diag["acquisition_months"])),
        "error_concentration": error_concentration(frames, [float(x) for x in diag["error_concentration_fractions"]]),
        "plan_price": plan_price(frames, flags),
        "segments": segments(frames),
        "l30_vs_l60": l30_vs_l60(frames),
        "s1_h150": s1_h150(cfg.path("m5_b_interim"), frames),
    }
    for name, payload in results.items():
        write_json(cfg.artifacts_dir / f"diag_{name}.json", payload)
    timings["diagnostics"] = time.perf_counter() - t

    recon_b = reconcile_bootstraps(cfg, primary, cross, others)
    recon_f = reconcile_findings(cfg, tables=tables, d3=results["d3"], s2=results["s2_decomposition"], capture=results["value_capture"], plan=results["plan_price"], conc=results["error_concentration"])
    write_json(cfg.artifacts_dir / "validation_vs_heldout.json", {"bootstrap_comparisons": recon_b, "findings": recon_f, "survival_ordering": surv_order})

    integ = _integrity_checks(cfg, frames, primary, tables)
    write_json(cfg.artifacts_dir / "integrity_checks.json", integ)

    boots = {**{f"primary::{k}": v for k, v in boots_p.items()}, **{f"P9::{k}": v for k, v in boots_c.items()},
             **{f"non_primary::{k}": v for k, v in boots_o.items()}, **{f"survival::{k}": v for k, v in boots_s.items()}}
    np.savez_compressed(cfg.private_dir / "bootstrap_replicates.npz", **{k.replace("/", "_"): v for k, v in boots.items()})
    write_json(cfg.private_dir / "bootstrap_replicates_index.json", {"keys": sorted(boots), "dtype": "float64", "n_per_key": {k: int(len(v)) for k, v in boots.items()}})

    before = json.loads((base_cfg.artifacts_dir / "freeze_snapshot_before_evaluation.json").read_text())["sha256"]
    after = file_hash_snapshot(cfg)
    fz = verify_prediction_freeze(cfg.repo_root)
    freeze_after = {
        "verify_prediction_freeze_ok": bool(fz.get("ok")),
        "manifest_sha256_after": file_sha256(cfg.path("m5_b_manifest")),
        "matches_owner_expected": file_sha256(cfg.path("m5_b_manifest")) == cfg.raw["owner_expected_manifest_sha256"],
        "all_frozen_files_unchanged": before == after,
        "n_files_compared": len(after),
        "changed": sorted(k for k in after if before.get(k) != after[k]),
        "checked_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    write_json(cfg.artifacts_dir / "freeze_verification_after_evaluation.json", freeze_after)

    summary = {
        "ok": True,
        "milestone": "M5.C",
        "smoke_n_boot": smoke_n_boot,
        "n_boot_primary": int(cfg.raw["bootstrap"]["n_replicates"]),
        "first_outcome_access_utc": access["first_outcome_access_utc"],
        "outcome_access_log": access.get("access_log", []),
        "evaluation_specification_sha256": gate["evaluation_specification_sha256"],
        "freeze_after": freeze_after,
        "timings_seconds": timings,
        "runtime_seconds": time.perf_counter() - t0,
        "software": {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__, "sklearn": sklearn.__version__, "platform": platform.platform()},
        "git": _git_state(cfg.repo_root),
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    write_json(cfg.artifacts_dir / "m5_c_run_summary.json", summary)
    print(f"m5.c: evaluation complete in {summary['runtime_seconds']:.1f}s; freeze unchanged={freeze_after['all_frozen_files_unchanged']}", flush=True)
    return summary
