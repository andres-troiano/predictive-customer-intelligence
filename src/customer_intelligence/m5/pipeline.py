"""M5.A orchestration: protocol verify → pooled refit → integrity → stop."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import pandas as pd

from customer_intelligence.m4.io_util import ensure_dirs, write_json
from customer_intelligence.m5.config import M5AConfig
from customer_intelligence.m5.integrity import run_integrity_checks
from customer_intelligence.m5.manifest import build_final_refit_manifest
from customer_intelligence.m5.populations import (
    load_pooled_development,
    reconcile_pooled,
    verify_label_availability_at_refit_cutoff,
)
from customer_intelligence.m5.protocol import verify_protocol
from customer_intelligence.m5.readiness_m5bc import build_m5bc_readiness
from customer_intelligence.m5.refit_monetary import run_monetary_refit
from customer_intelligence.m5.refit_survival import run_survival_refit
from customer_intelligence.m5.report import write_m5a_report


def run_m5_a(cfg: M5AConfig) -> dict[str, Any]:
    t0 = time.perf_counter()
    ensure_dirs(cfg.interim_dir, cfg.artifacts_dir, cfg.path("private_artifacts_dir"))

    print("m5.a: protocol verification", flush=True)
    protocol = verify_protocol(cfg)
    write_json(cfg.artifacts_dir / "protocol_verification.json", protocol)
    if protocol.get("stop_before_fit") or not protocol.get("ok"):
        write_json(
            cfg.artifacts_dir / "m5_a_run_summary.json",
            {
                "milestone": "M5.A",
                "status": "stopped_before_fit",
                "protocol": protocol,
            },
        )
        raise RuntimeError(
            "M5.A stopped before fit due to protocol issues: "
            f"ambiguities={protocol.get('ambiguities')} issues={protocol.get('issues')}"
        )

    print("m5.a: load pooled development (no held-out)", flush=True)
    df, con, m4cfg = load_pooled_development(cfg)
    populations = reconcile_pooled(cfg, df, m4cfg)
    customers = pd.read_parquet(cfg.path("m3a_customers"))
    label_avail = verify_label_availability_at_refit_cutoff(cfg, df, customers)
    populations["label_availability"] = label_avail
    write_json(cfg.artifacts_dir / "population_reconciliation.json", populations)
    if not populations["ok"] or not label_avail["ok"]:
        raise RuntimeError(
            f"Population/label reconciliation failed: {populations.get('discrepancies')} "
            f"{label_avail.get('issues')}"
        )

    print("m5.a: survival refit", flush=True)
    survival = run_survival_refit(cfg)

    print("m5.a: monetary refit", flush=True)
    monetary = run_monetary_refit(cfg, df, m4cfg)

    print("m5.a: integrity checks", flush=True)
    integrity = run_integrity_checks(cfg, df)
    write_json(cfg.artifacts_dir / "integrity_checks.json", integrity)
    if not integrity["ok"]:
        failed = [c for c in integrity["checks"] if not c["ok"]]
        raise RuntimeError(f"Integrity checks failed: {failed}")

    readiness = build_m5bc_readiness(cfg)
    manifest = build_final_refit_manifest(
        cfg,
        protocol=protocol,
        populations=populations,
        survival=survival,
        monetary=monetary,
        integrity=integrity,
    )

    summary = {
        "milestone": "M5.A",
        "status": "complete_development_refit_only",
        "elapsed_seconds": float(time.perf_counter() - t0),
        "protocol_ok": protocol["ok"],
        "populations_ok": populations["ok"],
        "label_availability_ok": label_avail["ok"],
        "survival_elapsed_seconds": survival.get("elapsed_seconds"),
        "monetary_elapsed_seconds": monetary.get("elapsed_seconds"),
        "integrity_ok": integrity["ok"],
        "alpha_checks": monetary.get("alpha_checks"),
        "pooled_counts": {
            str(c["landmark_days"]): c["counts"] for c in populations["pooled_cells"]
        },
        "held_out_accessed": False,
        "artifacts_dir": str(cfg.artifacts_dir.relative_to(cfg.repo_root)),
        "interim_dir": str(cfg.interim_dir.relative_to(cfg.repo_root)),
        "manifest_path": "artifacts/m5/a/final_refit_manifest.json",
        "m5bc_readiness_path": "artifacts/m5/a/m5bc_readiness.json",
    }
    write_json(cfg.artifacts_dir / "m5_a_run_summary.json", summary)

    report_path = write_m5a_report(
        cfg,
        protocol=protocol,
        populations=populations,
        survival=survival,
        monetary=monetary,
        integrity=integrity,
        readiness=readiness,
        summary=summary,
        manifest=manifest,
    )
    summary["report_path"] = str(Path(report_path).relative_to(cfg.repo_root))
    write_json(cfg.artifacts_dir / "m5_a_run_summary.json", summary)

    con.close()
    print(f"m5.a: complete in {summary['elapsed_seconds']:.1f}s", flush=True)
    return summary
