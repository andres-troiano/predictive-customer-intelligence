"""Machine-readable final-refit reproducibility manifest."""

from __future__ import annotations

import hashlib
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import sklearn

from customer_intelligence.m4.io_util import write_json
from customer_intelligence.m5.config import M5AConfig
from customer_intelligence.m5.protocol import file_sha256


def _git_state(repo: Path) -> dict[str, Any]:
    def run(args: list[str]) -> str:
        try:
            out = subprocess.check_output(args, cwd=repo, stderr=subprocess.DEVNULL, text=True)
            return out.strip()
        except Exception:
            return "unavailable"

    return {
        "revision": run(["git", "rev-parse", "HEAD"]),
        "describe": run(["git", "describe", "--always", "--dirty"]),
        "branch": run(["git", "rev-parse", "--abbrev-ref", "HEAD"]),
        "status_porcelain": run(["git", "status", "--porcelain"]),
        "working_tree_clean": run(["git", "status", "--porcelain"]) == "",
    }


def _collect_artifact_checksums(root: Path, base: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    if not root.exists():
        return out
    for path in sorted(root.rglob("*")):
        if path.is_file():
            rel = str(path.relative_to(base))
            out[rel] = file_sha256(path)
    return out


def build_final_refit_manifest(
    cfg: M5AConfig,
    *,
    protocol: dict[str, Any],
    populations: dict[str, Any],
    survival: dict[str, Any],
    monetary: dict[str, Any],
    integrity: dict[str, Any],
) -> dict[str, Any]:
    freeze_path = cfg.path("m4_freeze")
    manifest = {
        "schema_version": "1.0",
        "milestone": "M5.A",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_freeze": {
            "path": str(freeze_path.relative_to(cfg.repo_root)),
            "sha256": protocol.get("freeze_sha256"),
        },
        "git": _git_state(cfg.repo_root),
        "software_versions": {
            "python": sys.version,
            "platform": platform.platform(),
            "numpy": np.__version__,
            "sklearn": sklearn.__version__,
        },
        "cutoff": cfg.final_refit_cutoff,
        "training_population": "initial_train ∪ validation",
        "excluded_partitions": cfg.raw["excluded_partitions"],
        "resolved_model_configurations": cfg.resolved_selected,
        "m3_selected_C": cfg.raw["m3_selected_C"],
        "feature_and_preprocessing_contracts": {
            "source": "M4 allowlists + Ridge/GB preprocessors refit on pooled development",
            "projection": "max(pred, 0) for scored metrics; raw retained at inference boundary",
            "no_survival_probs_as_supervised_features": True,
        },
        "random_seeds": {
            "gb_random_state": 20251216,
            "note": "Frozen from M4 selected configs; no new seeds introduced for fitting",
        },
        "populations": populations,
        "survival_diagnostics": {
            L: {
                "n_customers": survival["landmarks"][L]["n_customers"],
                "km": survival["landmarks"][L]["km"],
                "logistic": {
                    spec: {
                        k: survival["landmarks"][L]["logistic"][spec][k]
                        for k in (
                            "C",
                            "person_day_rows",
                            "n_events",
                            "n_features_red",
                            "accepted",
                            "objective_sum",
                            "feature_grad_inf_norm_sum",
                            "model_path",
                        )
                        if k in survival["landmarks"][L]["logistic"][spec]
                    }
                    for spec in ("temporal", "full")
                },
            }
            for L in survival["landmarks"]
        },
        "monetary_inventory": {
            L: {
                k: monetary["landmarks"][L][k]
                for k in monetary["landmarks"][L]
                if k
                in (
                    "n_F",
                    "n_R",
                    "n_S_h150",
                    "n_positive_F",
                    "D1",
                    "D2",
                    "D3",
                    "D2_R",
                    "D2_150",
                    "S2a",
                    "S2b",
                    "S1_dependencies",
                    "Hybrid_dependencies",
                    "paths",
                )
            }
            for L in monetary["landmarks"]
        },
        "historical_baselines": monetary.get("baselines"),
        "alpha_checks": monetary.get("alpha_checks"),
        "integrity": integrity,
        "serialized_model_paths": _collect_artifact_checksums(
            cfg.interim_dir, cfg.repo_root
        ),
        "artifact_checksums": _collect_artifact_checksums(cfg.artifacts_dir, cfg.repo_root),
        "downstream_inference_contract": {
            "load_joblibs_from": "data/interim/m5/a/",
            "survival_models": "data/interim/m5/a/survival/model_L{L}_{temporal|full}.joblib",
            "km_curves": "data/interim/m5/a/survival/km_curve_L{L}.npy",
            "baselines": "artifacts/m5/a/historical_baselines.json",
            "no_runtime_dependency_on_private_docs": True,
            "no_runtime_dependency_on_m4_selection_grids": True,
        },
        "scope_enforcement": cfg.raw["scope"],
    }
    path = cfg.artifacts_dir / "final_refit_manifest.json"
    write_json(path, manifest)
    # Also write a compact checksum of the manifest itself
    write_json(
        cfg.artifacts_dir / "final_refit_manifest.sha256.json",
        {"path": str(path.relative_to(cfg.repo_root)), "sha256": file_sha256(path)},
    )
    return manifest
