"""Preflight verification of M5.A artifacts before held-out access."""

from __future__ import annotations

import hashlib
import subprocess
from pathlib import Path
from typing import Any

from customer_intelligence.m5.config import load_json, load_m5_a_config
from customer_intelligence.m5.config_b import M5BConfig
from customer_intelligence.m5.protocol import file_sha256, verify_protocol


REQUIRED_M5A_INTERIM = [
    "ridge_prep_L{L}.joblib",
    "ridge_model_L{L}.joblib",
    "gb_prep_L{L}.joblib",
    "gb_model_L{L}.joblib",
    "d3_clf_prep_L{L}.joblib",
    "d3_reg_prep_L{L}.joblib",
    "d3_clf_L{L}.joblib",
    "d3_reg_L{L}.joblib",
    "d2r_prep_L{L}.joblib",
    "d2r_model_L{L}.joblib",
    "d2150_prep_L{L}.joblib",
    "d2150_model_L{L}.joblib",
    "s2a_prep_L{L}.joblib",
    "s2a_model_L{L}.joblib",
    "s2b_prep_L{L}.joblib",
    "s2b_model_L{L}.joblib",
    "survival/model_L{L}_temporal.joblib",
    "survival/model_L{L}_full.joblib",
    "survival/km_curve_L{L}.npy",
]


def _git_state(repo: Path) -> dict[str, Any]:
    def run(args: list[str]) -> str:
        try:
            return subprocess.check_output(args, cwd=repo, stderr=subprocess.DEVNULL, text=True).strip()
        except Exception:
            return "unavailable"

    status = run(["git", "status", "--porcelain"])
    return {
        "revision": run(["git", "rev-parse", "HEAD"]),
        "branch": run(["git", "rev-parse", "--abbrev-ref", "HEAD"]),
        "status_porcelain": status,
        "working_tree_clean": status == "",
    }


def _hash_sources(repo: Path) -> dict[str, str]:
    paths = [
        "configs/m5_a.json",
        "configs/m5_b.json",
        "configs/m4_freeze.json",
        "src/customer_intelligence/m5/heldout_contract.py",
        "src/customer_intelligence/m5/pipeline_b.py",
        "src/customer_intelligence/m5/heldout_data.py",
        "src/customer_intelligence/m5/infer_survival_b.py",
        "src/customer_intelligence/m5/infer_monetary_b.py",
        "src/customer_intelligence/m5/freeze_b.py",
    ]
    out = {}
    for rel in paths:
        p = repo / rel
        if p.exists():
            out[rel] = file_sha256(p)
    return out


def run_preflight(cfg: M5BConfig) -> dict[str, Any]:
    issues: list[str] = []
    m5a = load_m5_a_config(repo_root=cfg.repo_root, config_path=cfg.path("m5_a_config"))
    protocol = verify_protocol(m5a)
    if not protocol.get("ok"):
        issues.append(f"M5.A protocol verification failed: {protocol.get('issues')}")

    manifest_path = cfg.path("m5_a_manifest")
    if not manifest_path.exists():
        issues.append(f"Missing M5.A manifest: {manifest_path}")
        return {"ok": False, "issues": issues, "stop_before_heldout": True}

    manifest = load_json(manifest_path)
    manifest_sha = file_sha256(manifest_path)
    sha_sidecar = cfg.path("m5_a_manifest_sha")
    if sha_sidecar.exists():
        recorded = load_json(sha_sidecar).get("sha256")
        if recorded and recorded != manifest_sha:
            issues.append("M5.A manifest sha256 sidecar mismatch")

    interim = cfg.path("m5_a_interim")
    missing = []
    present_hashes: dict[str, str] = {}
    for L in cfg.landmarks_days:
        for pattern in REQUIRED_M5A_INTERIM:
            rel = pattern.format(L=L)
            p = interim / rel
            if not p.exists():
                missing.append(rel)
            else:
                present_hashes[f"data/interim/m5/a/{rel}"] = file_sha256(p)
    if missing:
        issues.append(f"Missing M5.A interim artifacts: {missing[:10]}...")

    baselines = cfg.path("m5_a_artifacts") / "historical_baselines.json"
    if not baselines.exists():
        issues.append("Missing historical_baselines.json")
    else:
        bl = load_json(baselines)
        for L in ("30", "60"):
            means = bl["landmarks"][L]["means"]
            for k in ("B0", "B0_R", "B0_S", "B0_150"):
                if k not in means:
                    issues.append(f"Missing baseline {k} L{L}")

    # Confirm resolved zeros in m5_a config
    for fam in ("D2", "D2_R", "S2a", "S2b", "D2_150"):
        for L in (30, 60):
            if fam not in m5a.resolved_selected:
                continue
            block = m5a.selected(fam, L)
            if "l2_regularization" in block and block["l2_regularization"] is None:
                issues.append(f"{fam} L{L} l2_regularization is None")

    freeze_lock = cfg.path("freeze_lock")
    if freeze_lock.exists():
        issues.append(
            "M5.B freeze already complete (FREEZE_COMPLETE.lock present). "
            "Refusing to overwrite authoritative prediction freeze."
        )

    ok = not issues
    return {
        "ok": ok,
        "stop_before_heldout": bool(issues),
        "issues": issues,
        "m5a_protocol_ok": protocol.get("ok"),
        "m5a_manifest_sha256": manifest_sha,
        "m5a_resolved_note": m5a.resolved_selected.get("note"),
        "m5a_artifact_hashes": present_hashes,
        "git": _git_state(cfg.repo_root),
        "source_hashes": _hash_sources(cfg.repo_root),
        "baselines_path": str(baselines.relative_to(cfg.repo_root)) if baselines.exists() else None,
        "incomplete_freeze_summaries_resolved_via_m5a": True,
    }
