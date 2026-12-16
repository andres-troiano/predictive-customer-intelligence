"""Prediction freeze manifest, verifier, and overwrite protection."""

from __future__ import annotations

import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import sklearn

from customer_intelligence.m4.io_util import write_json
from customer_intelligence.m5.config_b import M5BConfig
from customer_intelligence.m5.heldout_contract import ALLOWED_COLUMNS, FORBIDDEN_OUTCOME_COLUMNS
from customer_intelligence.m5.integrity_b import REQUIRED_PRED_STEMS
from customer_intelligence.m5.preflight_b import _git_state, _hash_sources
from customer_intelligence.m5.protocol import file_sha256


def _collect_checksums(root: Path, base: Path) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    if not root.exists():
        return out
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        rel = str(path.relative_to(base))
        info: dict[str, Any] = {
            "sha256": file_sha256(path),
            "size_bytes": path.stat().st_size,
        }
        if path.suffix == ".parquet":
            try:
                import pyarrow.parquet as pq

                pf = pq.ParquetFile(path)
                info["num_rows"] = pf.metadata.num_rows
                info["columns"] = list(pf.schema_arrow.names)
            except Exception:
                pass
        elif path.suffix == ".npy":
            arr = np.load(path, mmap_mode="r")
            info["shape"] = list(arr.shape)
            info["dtype"] = str(arr.dtype)
        out[rel] = info
    return out


def build_prediction_freeze_manifest(
    cfg: M5BConfig,
    *,
    preflight: dict[str, Any],
    heldout_meta: dict[str, Any],
    populations: dict[str, Any],
    survival: dict[str, Any],
    monetary: dict[str, Any],
    integrity: dict[str, Any],
) -> dict[str, Any]:
    if not integrity.get("ok"):
        raise RuntimeError("Cannot freeze: integrity checks failed")

    files = _collect_checksums(cfg.interim_dir, cfg.repo_root)
    files.update(_collect_checksums(cfg.artifacts_dir, cfg.repo_root))

    manifest = {
        "schema_version": "1.0",
        "milestone": "M5.B",
        "freeze_status": "complete",
        "outcome_blind_execution": True,
        "held_out_outcomes_accessed": False,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "git": _git_state(cfg.repo_root),
        "source_hashes": _hash_sources(cfg.repo_root),
        "config_hashes": {
            "configs/m5_b.json": file_sha256(cfg.repo_root / "configs/m5_b.json"),
            "configs/m5_a.json": file_sha256(cfg.repo_root / "configs/m5_a.json"),
            "configs/m4_freeze.json": file_sha256(cfg.repo_root / "configs/m4_freeze.json"),
        },
        "m5_a_final_refit_manifest_sha256": preflight.get("m5a_manifest_sha256"),
        "m5_a_artifact_hashes": preflight.get("m5a_artifact_hashes"),
        "software_versions": {
            "python": sys.version,
            "platform": platform.platform(),
            "numpy": np.__version__,
            "sklearn": sklearn.__version__,
        },
        "held_out": cfg.raw["held_out"],
        "allowed_input_columns": list(ALLOWED_COLUMNS),
        "forbidden_outcome_columns": list(FORBIDDEN_OUTCOME_COLUMNS),
        "heldout_load_meta": heldout_meta,
        "populations": populations,
        "survival": survival,
        "monetary_inventory": monetary,
        "customer_key": ["msno", "landmark_days"],
        "key_order_survival_R": "lexicographic_ascending_msno",
        "projection_convention": "scored = max(raw, 0); raw retained where applicable",
        "numerical_tolerances": cfg.raw["numerical_tolerances"],
        "integrity": integrity,
        "files": files,
        "required_prediction_stems": REQUIRED_PRED_STEMS,
    }
    path = cfg.path("freeze_manifest")
    write_json(path, manifest)
    digest = file_sha256(path)
    write_json(
        cfg.artifacts_dir / "prediction_freeze_manifest.sha256.json",
        {"path": str(path.relative_to(cfg.repo_root)), "sha256": digest},
    )
    # Overwrite protection lock
    lock = cfg.path("freeze_lock")
    lock.write_text(
        json.dumps(
            {
                "freeze_complete": True,
                "manifest_sha256": digest,
                "created_at_utc": manifest["created_at_utc"],
                "note": "Do not overwrite. M5.C must verify this freeze before outcome access.",
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    manifest["manifest_sha256"] = digest
    return manifest


def verify_prediction_freeze(repo_root: Path, *, artifacts_dir: Path | None = None) -> dict[str, Any]:
    """Validate a complete M5.B prediction freeze before any outcome access (for M5.C)."""
    art = artifacts_dir or (repo_root / "artifacts/m5/b")
    interim = repo_root / "data/interim/m5/b"
    issues: list[str] = []
    lock = art / "FREEZE_COMPLETE.lock"
    man_path = art / "prediction_freeze_manifest.json"
    if not lock.exists():
        issues.append("FREEZE_COMPLETE.lock missing")
    if not man_path.exists():
        issues.append("prediction_freeze_manifest.json missing")
        return {"ok": False, "issues": issues}

    manifest = json.loads(man_path.read_text())
    if manifest.get("freeze_status") != "complete":
        issues.append("freeze_status is not complete")
    if not manifest.get("outcome_blind_execution"):
        issues.append("outcome_blind_execution is not true")
    if manifest.get("held_out_outcomes_accessed"):
        issues.append("held_out_outcomes_accessed is true")

    actual_sha = file_sha256(man_path)
    sidecar = art / "prediction_freeze_manifest.sha256.json"
    if sidecar.exists():
        recorded = json.loads(sidecar.read_text()).get("sha256")
        if recorded != actual_sha:
            issues.append("manifest sha256 sidecar mismatch (tamper?)")
    if lock.exists():
        lock_data = json.loads(lock.read_text())
        if lock_data.get("manifest_sha256") and lock_data["manifest_sha256"] != actual_sha:
            issues.append("lock manifest_sha256 mismatch")

    # Re-hash critical prediction files
    files = manifest.get("files", {})
    for rel, meta in files.items():
        if not rel.startswith("data/interim/m5/b/pred_") and not rel.startswith(
            "data/interim/m5/b/survival/"
        ):
            continue
        path = repo_root / rel
        if not path.exists():
            issues.append(f"missing frozen file: {rel}")
            continue
        if file_sha256(path) != meta.get("sha256"):
            issues.append(f"checksum mismatch (modified?): {rel}")

    # Required stems present for both landmarks
    for L in (30, 60):
        for stem in REQUIRED_PRED_STEMS:
            rel = f"data/interim/m5/b/pred_L{L}_{stem}.parquet"
            if rel not in files and not (interim / f"pred_L{L}_{stem}.parquet").exists():
                issues.append(f"missing prediction: {rel}")

    return {
        "ok": not issues,
        "issues": issues,
        "manifest_sha256": actual_sha,
        "freeze_status": manifest.get("freeze_status"),
    }
