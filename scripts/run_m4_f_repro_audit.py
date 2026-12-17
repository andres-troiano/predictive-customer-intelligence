#!/usr/bin/env python3
"""Isolated M4 development reproducibility audit (M4.F). Does not overwrite authoritative artifacts."""

from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from customer_intelligence.script_cli import parse_no_args  # noqa: E402


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(argv: list[str] | None = None) -> int:
    parse_no_args(description=__doc__, argv=argv)

    from customer_intelligence.m0.config import find_repo_root
    from customer_intelligence.m4.config import load_m4_c1_config
    from customer_intelligence.m4.config_c2 import load_m4_c2_config
    from customer_intelligence.m4.config_d1 import load_m4_d1_config
    from customer_intelligence.m4.config_d2 import load_m4_d2_config
    from customer_intelligence.m4.config_e import load_m4_e_config
    from customer_intelligence.m4.pipeline import run_m4_c1
    from customer_intelligence.m4.pipeline_c2 import run_m4_c2
    from customer_intelligence.m4.pipeline_d1 import run_m4_d1
    from customer_intelligence.m4.pipeline_d2 import run_m4_d2
    from customer_intelligence.m4.pipeline_e import run_m4_e
    from customer_intelligence.m4.pipeline_e_review import run_m4_e_targeted_review
    from customer_intelligence.m4a.config import load_m4a_config
    from customer_intelligence.m4a.pipeline import run_m4a

    repo = find_repo_root(Path(__file__).resolve())
    cfg_dir = repo / "configs" / "m4_f_repro"
    out = repo / "artifacts" / "m4" / "f"
    out.mkdir(parents=True, exist_ok=True)

    auth_paths = sorted((repo / "data/interim/m4/d2").glob("val_predictions_L*_*.parquet"))
    before = {p.name: _sha(p) for p in auth_paths}

    log: dict = {"steps": [], "authoritative_d2_before": before}
    t0 = time.perf_counter()

    steps = [
        ("m4a", lambda: run_m4a(load_m4a_config(path=cfg_dir / "m4a.json", repo_root=repo))),
        ("c1", lambda: run_m4_c1(load_m4_c1_config(repo_root=repo, config_path=cfg_dir / "c1.json"))),
        ("c2", lambda: run_m4_c2(load_m4_c2_config(repo_root=repo, config_path=cfg_dir / "c2.json"))),
        ("d1", lambda: run_m4_d1(load_m4_d1_config(repo_root=repo, config_path=cfg_dir / "d1.json"))),
        ("d2", lambda: run_m4_d2(load_m4_d2_config(repo_root=repo, config_path=cfg_dir / "d2.json"))),
        ("e", lambda: run_m4_e(load_m4_e_config(repo_root=repo, config_path=cfg_dir / "e.json"))),
        ("e_review", lambda: run_m4_e_targeted_review(load_m4_e_config(repo_root=repo, config_path=cfg_dir / "e.json"))),
    ]

    for name, fn in steps:
        ts = time.perf_counter()
        print(f"[m4f-repro] starting {name}", flush=True)
        try:
            result = fn()
            status = "ok"
        except Exception as exc:  # noqa: BLE001
            result = {"error": str(exc)}
            status = "error"
            print(f"[m4f-repro] ERROR {name}: {exc}", flush=True)
        elapsed = time.perf_counter() - ts
        log["steps"].append({"name": name, "status": status, "elapsed_seconds": elapsed, "result": result})
        print(f"[m4f-repro] finished {name} status={status} elapsed={elapsed:.1f}s", flush=True)
        if status == "error":
            break

    after = {p.name: _sha(p) for p in auth_paths}
    log["authoritative_d2_after"] = after
    log["authoritative_d2_unchanged"] = before == after
    log["total_elapsed_seconds"] = time.perf_counter() - t0
    (out / "repro_audit_run_log.json").write_text(json.dumps(log, indent=2, default=str) + "\n")
    print(json.dumps({"status": "complete", "unchanged": log["authoritative_d2_unchanged"], "elapsed": log["total_elapsed_seconds"]}, indent=2))
    return 0 if all(s["status"] == "ok" for s in log["steps"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
