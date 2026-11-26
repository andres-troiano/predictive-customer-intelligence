"""Orchestrate M1.A ingestion, dbt build, and reconciliation."""

from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from customer_intelligence.data.config import M1AConfig, load_m1a_config
from customer_intelligence.data.ingest import ingest_sources
from customer_intelligence.data.reconcile import run_reconciliation


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=str) + "\n", encoding="utf-8")


def measure_resources(cfg: M1AConfig) -> dict[str, Any]:
    total, used, free = shutil.disk_usage(cfg.repo_root)
    mem_bytes = None
    try:
        out = subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True).strip()
        mem_bytes = int(out)
    except (OSError, ValueError):
        mem_bytes = None
    return {
        "measured_at_utc": _utc_now(),
        "platform": platform.platform(),
        "python": sys.version.split()[0],
        "cpu_count": os.cpu_count(),
        "ram_bytes": mem_bytes,
        "ram_gb": None if mem_bytes is None else round(mem_bytes / (1024**3), 1),
        "disk_free_gb": round(free / (1024**3), 1),
    }


def run_dbt(
    cfg: M1AConfig,
    *,
    select: str | None = None,
    full_refresh: bool = True,
) -> dict[str, Any]:
    """Run dbt build against the project-local profiles directory."""
    env = os.environ.copy()
    env["M1A_DUCKDB_PATH"] = str(cfg.duckdb_path.resolve())
    env["M1A_TRANSACTIONS_PARQUET"] = str(cfg.transactions_parquet.resolve())
    env["M1A_MEMBERS_PARQUET"] = str(cfg.members_parquet.resolve())
    env["DBT_PROFILES_DIR"] = str(cfg.dbt_project_dir.resolve())

    cfg.duckdb_path.parent.mkdir(parents=True, exist_ok=True)
    if full_refresh and cfg.duckdb_path.exists():
        cfg.duckdb_path.unlink()
        wal = Path(str(cfg.duckdb_path) + ".wal")
        if wal.exists():
            wal.unlink()

    dbt_bin = shutil.which("dbt") or str(cfg.repo_root / ".venv" / "bin" / "dbt")
    cmd = [
        dbt_bin,
        "build",
        "--project-dir",
        str(cfg.dbt_project_dir),
        "--profiles-dir",
        str(cfg.dbt_project_dir),
    ]
    if select:
        cmd.extend(["--select", select])

    t0 = time.perf_counter()
    proc = subprocess.run(
        cmd,
        cwd=str(cfg.dbt_project_dir),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    elapsed = round(time.perf_counter() - t0, 3)
    log_path = cfg.private_artifacts_dir / "dbt_build_log.txt"
    cfg.private_artifacts_dir.mkdir(parents=True, exist_ok=True)
    log_path.write_text(
        "CMD: " + " ".join(cmd) + "\n\nSTDOUT:\n" + proc.stdout + "\n\nSTDERR:\n" + proc.stderr,
        encoding="utf-8",
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"dbt build failed with exit code {proc.returncode}. "
            f"See {log_path}"
        )
    return {
        "seconds": elapsed,
        "returncode": proc.returncode,
        "log_path": str(log_path),
    }


def run_m1a(cfg: M1AConfig | None = None, *, skip_ingest: bool = False) -> dict[str, Any]:
    """Execute the full M1.A analytical foundation pipeline."""
    cfg = cfg or load_m1a_config()
    cfg.artifacts_dir.mkdir(parents=True, exist_ok=True)
    cfg.private_artifacts_dir.mkdir(parents=True, exist_ok=True)
    cfg.interim_dir.mkdir(parents=True, exist_ok=True)

    started = _utc_now()
    t_wall = time.perf_counter()
    resources = measure_resources(cfg)

    ingest_result = None
    if skip_ingest and cfg.transactions_parquet.exists() and cfg.members_parquet.exists():
        ingest_result = {"skipped": True, "manifest": str(cfg.source_manifest_path)}
    else:
        ingest_result = ingest_sources(cfg)

    dbt_result = run_dbt(cfg, full_refresh=True)
    recon = run_reconciliation(cfg)

    summary = {
        "started_at_utc": started,
        "finished_at_utc": _utc_now(),
        "wall_seconds": round(time.perf_counter() - t_wall, 3),
        "resources": resources,
        "ingest": {
            "wall_seconds": ingest_result.get("wall_seconds") if isinstance(ingest_result, dict) else None,
            "n_transaction_rows": (
                ingest_result.get("transactions", {}).get("n_rows_total")
                if isinstance(ingest_result, dict)
                else None
            ),
            "n_member_rows": (
                ingest_result.get("members", {}).get("n_rows")
                if isinstance(ingest_result, dict)
                else None
            ),
            "skipped": ingest_result.get("skipped", False)
            if isinstance(ingest_result, dict)
            else False,
        },
        "dbt": dbt_result,
        "reconciliation": {
            "population_c": recon["population_c"],
            "monetary_reconciliation": recon["monetary_reconciliation"],
            "cross_file_exact_overlap": recon["cross_file_exact_overlap"],
            "dedupe_totals": recon["dedupe_totals"],
            "population_c_vs_m0": recon["population_c_vs_m0"],
        },
        "artifact_dir": str(cfg.artifacts_dir),
        "duckdb_path": str(cfg.duckdb_path),
    }
    _write_json(cfg.artifacts_dir / "m1a_run_summary.json", summary)
    _write_json(cfg.artifacts_dir / "resources.json", resources)
    return summary
