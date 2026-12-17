"""M4.F freeze, portable seeds, and plan/price reconciliation tests."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from customer_intelligence.m4.seeds_e import (
    comparison_identifier,
    frozen_comparison_seeds,
    resolve_bootstrap_seed,
    stable_seed_from_identifier,
)
from customer_intelligence.m4.freeze import build_m4_freeze_manifest, validate_freeze_against_artifacts


REPO = Path(__file__).resolve().parents[1]


def test_frozen_primary_seeds_match_official_artifact_when_present():
    seeds = frozen_comparison_seeds(REPO / "configs/m4_bootstrap_seeds.json")
    art = REPO / "artifacts/m4/e/bootstrap_primary.json"
    if not art.exists():
        # Still require nine primary labels in the version-controlled manifest
        primary_labels = [
            "L30: D2 vs B0 on F",
            "L30: D3 vs D2 on F",
            "L30: S2a-Full vs D2-R on R",
            "L30: S2b-Full vs S2a-Full on R",
            "L60: D2 vs B0 on F",
            "L60: D3 vs D2 on F",
            "L60: S2a-Full vs D2-R on R",
            "L60: S2b-Full vs S2a-Full on R",
            "D2 L60 vs D2 L30 on identical F",
        ]
        for lab in primary_labels:
            assert lab in seeds
        return
    official = json.loads(art.read_text())
    for row in official:
        if "seed" not in row:
            continue
        assert seeds[row["label"]] == int(row["seed"])
    cross = json.loads((REPO / "artifacts/m4/e/cross_landmark_d2.json").read_text())
    assert seeds[cross["label"]] == int(cross["seed"])


def test_resolve_bootstrap_seed_does_not_use_builtin_hash():
    lab = "L30: D2 vs B0 on F"
    a = resolve_bootstrap_seed(lab, identifier="unused")
    b = resolve_bootstrap_seed(lab, identifier="different")
    assert a == b  # frozen label wins
    # New comparison uses SHA, stable across calls
    ident = comparison_identifier(
        family="secondary", landmark_days=30, model_a="X", model_b="Y", population="F"
    )
    s1 = stable_seed_from_identifier(ident, base_seed=20251216, offset=100)
    s2 = stable_seed_from_identifier(ident, base_seed=20251216, offset=100)
    assert s1 == s2
    assert s1 != hash("anything")  # not relying on builtin hash equality


def test_cross_process_seed_derivation_independent_of_pythonhashseed():
    code = (
        "from customer_intelligence.m4.seeds_e import frozen_comparison_seeds, "
        "stable_seed_from_identifier; "
        "s=frozen_comparison_seeds(); "
        "print(s['L30: D2 vs B0 on F'], "
        "stable_seed_from_identifier('m4|test', base_seed=1, offset=0))"
    )
    outs = []
    for hs in ("0", "1", "42"):
        env = {**os.environ, "PYTHONHASHSEED": hs}
        p = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            env=env,
            cwd=str(REPO),
            check=True,
        )
        outs.append(p.stdout.strip())
    assert len(set(outs)) == 1


def test_freeze_manifest_schema_and_ridge_lambda():
    selected = REPO / "artifacts/m4/c1/selected_models.json"
    if not selected.is_file():
        pytest.skip(
            "Development M4 selected-model artifacts not present in this checkout "
            "(required to assemble the freeze manifest from historical fits)."
        )
    freeze = build_m4_freeze_manifest(REPO)
    assert freeze["schema_version"] == "1.0"
    assert freeze["horizons"]["primary_monetary"] == 180
    assert "D2" in freeze["model_inventory_m5"]["F_H180"]
    assert "S2a-Temporal" in freeze["model_inventory_m5"]["predeclared_sensitivities"]
    ridge = freeze["ridge_lambda_freeze"]
    assert ridge["30"]["selected_lambda"] == 1.0
    assert "n_refit * selected_lambda" in ridge["30"]["refit_rule"]
    checks = validate_freeze_against_artifacts(REPO, freeze)
    assert any(c.get("status") == "ok" for c in checks)


def test_version_controlled_seed_manifest_exists():
    path = REPO / "configs/m4_bootstrap_seeds.json"
    assert path.exists()
    raw = json.loads(path.read_text())
    assert raw["bootstrap_replicates_m4"] == 1000
    assert raw["m5"]["bootstrap_replicates"] == 10000
    assert len(raw["comparisons"]["primary"]) == 9


def test_plan_price_reconciliation_subset_property():
    recon = REPO / "artifacts/m4/f/plan_price_reconciliation.json"
    if not recon.exists():
        duck = REPO / "data/interim/m1a/m1a.duckdb"
        if not duck.is_file():
            pytest.skip(
                "Neither plan_price_reconciliation.json nor interim M1A DuckDB is "
                "present; cannot rebuild reconciliation without licensed interim data."
            )
        from customer_intelligence.m4.plan_price_reconcile import run_plan_price_reconciliation

        run_plan_price_reconciliation(
            repo_root=REPO,
            landmarks_glob="data/interim/m1c/landmarks_part_*.parquet",
            out_path=recon,
        )
    data = json.loads(recon.read_text())
    for L in ("30", "60"):
        assert data["by_landmark"][L]["subset_checks"]["S_price_n_le_F_price_n"]
        assert data["by_landmark"][L]["matches_published_m4a_S"]["price_share"]


def test_held_out_not_in_development_configs():
    for name in ("m4_c1.json", "m4_c2.json", "m4_d1.json", "m4_d2.json", "m4_e.json"):
        raw = json.loads((REPO / "configs" / name).read_text())
        parts = raw.get("analysis", {}).get("development_partitions", ["initial_train", "validation"])
        assert "held_out" not in parts
        assert set(parts) <= {"initial_train", "validation"}
        # No held-out paths in path configs
        for key, val in (raw.get("paths") or {}).items():
            assert "held_out" not in str(key).lower()
            assert "held_out" not in str(val).lower()
