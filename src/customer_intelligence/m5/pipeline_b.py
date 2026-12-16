"""M5.B orchestration: preflight → blind held-out inference → freeze."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from customer_intelligence.m4.io_util import ensure_dirs, write_json
from customer_intelligence.m5.config_b import M5BConfig
from customer_intelligence.m5.freeze_b import build_prediction_freeze_manifest
from customer_intelligence.m5.heldout_data import (
    connect,
    load_heldout_landmarks_blind,
    reconcile_heldout_populations,
)
from customer_intelligence.m5.infer_monetary_b import run_heldout_monetary_inference
from customer_intelligence.m5.infer_survival_b import run_heldout_survival_inference
from customer_intelligence.m5.integrity_b import run_integrity_b
from customer_intelligence.m5.preflight_b import run_preflight
from customer_intelligence.m5.report_b import write_m5b_report


def run_m5_b(cfg: M5BConfig) -> dict[str, Any]:
    t0 = time.perf_counter()
    ensure_dirs(cfg.interim_dir, cfg.artifacts_dir, cfg.path("private_artifacts_dir"))

    print("m5.b: preflight (before held-out access)", flush=True)
    preflight = run_preflight(cfg)
    write_json(cfg.artifacts_dir / "preflight.json", preflight)
    if preflight.get("stop_before_heldout") or not preflight.get("ok"):
        raise RuntimeError(f"M5.B preflight failed: {preflight.get('issues')}")

    print("m5.b: load held-out landmarks (outcome-blind allowlist)", flush=True)
    con = connect(cfg)
    df, heldout_meta = load_heldout_landmarks_blind(cfg, con)
    populations = reconcile_heldout_populations(cfg, df, con)
    write_json(cfg.artifacts_dir / "population_reconciliation.json", populations)
    write_json(cfg.artifacts_dir / "heldout_load_meta.json", heldout_meta)
    if not populations["ok"]:
        raise RuntimeError(f"Held-out population reconciliation failed: {populations['discrepancies']}")

    print("m5.b: survival inference", flush=True)
    survival = run_heldout_survival_inference(cfg, df)

    print("m5.b: monetary inference", flush=True)
    monetary = run_heldout_monetary_inference(cfg, df)

    print("m5.b: integrity checks", flush=True)
    integrity = run_integrity_b(cfg, df)
    write_json(cfg.artifacts_dir / "integrity_checks.json", integrity)
    if not integrity["ok"]:
        raise RuntimeError(f"Integrity failed: {integrity.get('failed')}")

    print("m5.b: write prediction freeze", flush=True)
    manifest = build_prediction_freeze_manifest(
        cfg,
        preflight=preflight,
        heldout_meta=heldout_meta,
        populations=populations,
        survival=survival,
        monetary=monetary,
        integrity=integrity,
    )

    summary = {
        "milestone": "M5.B",
        "status": "prediction_freeze_complete",
        "elapsed_seconds": float(time.perf_counter() - t0),
        "outcome_blind": True,
        "held_out_outcomes_accessed": False,
        "populations_ok": populations["ok"],
        "integrity_ok": integrity["ok"],
        "pooled_counts": {str(c["landmark_days"]): c["counts"] for c in populations["cells"]},
        "manifest_sha256": manifest["manifest_sha256"],
        "freeze_manifest": "artifacts/m5/b/prediction_freeze_manifest.json",
        "artifacts_dir": "artifacts/m5/b",
        "interim_dir": "data/interim/m5/b",
    }
    write_json(cfg.artifacts_dir / "m5_b_run_summary.json", summary)

    report_path = write_m5b_report(
        cfg,
        preflight=preflight,
        heldout_meta=heldout_meta,
        populations=populations,
        survival=survival,
        monetary=monetary,
        integrity=integrity,
        manifest=manifest,
        summary=summary,
    )
    summary["report_path"] = str(Path(report_path).relative_to(cfg.repo_root))
    write_json(cfg.artifacts_dir / "m5_b_run_summary.json", summary)

    con.close()
    print(f"m5.b: complete in {summary['elapsed_seconds']:.1f}s", flush=True)
    return summary
