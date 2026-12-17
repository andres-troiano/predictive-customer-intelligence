"""Focused tests for M5.D1 POST HOC / EXPLORATORY diagnostics."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from customer_intelligence.m0.config import find_repo_root
from customer_intelligence.m5 import calibration_d1 as cal
from customer_intelligence.m5 import heterogeneity_d1 as het
from customer_intelligence.m5 import transitions_d1 as tr
from customer_intelligence.m5.pipeline_d1 import load_d1_config
from customer_intelligence.m5.protocol import file_sha256


@pytest.fixture(scope="module")
def repo() -> Path:
    return find_repo_root(Path.cwd())


@pytest.fixture(scope="module")
def d1(repo: Path):
    return load_d1_config(repo_root=repo)


def test_expected_digests_still_match(d1):
    man = d1.path("m5_b_manifest")
    spec = d1.path("m5_c_eval_spec")
    if not man.is_file() or not spec.is_file():
        pytest.skip(
            "Historical M5.B/C scientific artifacts not present in this checkout "
            "(required only for archived-experiment digest verification)."
        )
    assert file_sha256(man) == d1.raw["expected_digests"]["m5_b_manifest"]
    assert file_sha256(spec) == d1.raw["expected_digests"]["m5_c_eval_spec"]


def test_disjoint_segment_partitions():
    n = 20
    X = pd.DataFrame(
        {
            "in_R": [True] * 15 + [False] * 5,
            "in_S": [True] * 10 + [False] * 10,
        }
    )
    # Fix nesting: last 5 of the "S=False" among first 15 are R\\S; last 5 are F\\R with in_S False
    X.loc[15:, "in_S"] = False
    parts = het.segment_masks(X, "F")
    het.check_partition(parts, n)
    assert parts["S"].sum() == 10
    assert parts["R_minus_S"].sum() == 5
    assert parts["F_minus_R"].sum() == 5
    with pytest.raises(RuntimeError):
        het.segment_masks(pd.DataFrame({"in_R": [False], "in_S": [True]}), "F")


def test_sse_contribution_reconciliation():
    rng = np.random.default_rng(0)
    n = 100
    y = rng.normal(100, 20, size=n)
    b = y + rng.normal(0, 10, size=n)
    a = b + rng.normal(-2, 5, size=n)
    parts = {
        "S": np.arange(n) < 60,
        "R_minus_S": (np.arange(n) >= 60) & (np.arange(n) < 85),
        "F_minus_R": np.arange(n) >= 85,
    }
    het.check_partition(parts, n)
    out = het.sse_contrast(y, a, b, parts)
    assert abs(out["additivity_residual"]) < 1e-9
    assert abs(out["sse_improvement_total"] - sum(p["sse_improvement"] for p in out["parts"].values())) < 1e-9
    # Matches total SSE(B)-SSE(A)
    assert abs(out["sse_improvement_total"] - (float(np.sum((b - y) ** 2) - np.sum((a - y) ** 2)))) < 1e-9


def test_signed_error_contribution_reconciliation():
    rng = np.random.default_rng(1)
    n = 80
    y = rng.uniform(0, 500, size=n)
    p = y + rng.normal(-20, 30, size=n)
    any_chg = rng.random(n) < 0.15
    in_r = np.ones(n, bool)
    in_r[-8:] = False
    in_s = np.arange(n) < 50
    in_s[-8:] = False
    X = pd.DataFrame(
        {
            "y": y,
            "pred::D2": p,
            "pred::B0": np.full(n, float(y.mean())),
            "plan_chg": any_chg,
            "price_chg": any_chg,
            "longer_plan": any_chg & (rng.random(n) < 0.5),
            "in_R": in_r,
            "in_S": in_s,
            "n_future_payments": np.where(any_chg, 2, 0),
        }
    )
    out = tr.transitions_analysis(X, ["D2", "B0"], [["D2", "B0"]], unstable_ratio=0.1)
    for mid in ("D2", "B0"):
        rec = out["exclusive"][mid]["reconciliation"]
        assert abs(rec["sse_residual"]) < 1e-6
        assert abs(rec["signed_residual"]) < 1e-6
        assert abs(rec["abs_residual"]) < 1e-6


def test_calibration_gap_decomposition_additivity():
    rng = np.random.default_rng(2)
    n = 200
    z = (rng.random(n) < 0.8).astype(float)
    p = np.clip(z + rng.normal(-0.1, 0.15, size=n), 0, 1)
    r = rng.choice([0, 3, 10, 20, 30, 40], size=n)
    bands = ["r_eq_0", "r_1_7", "r_8_15", "r_16_29", "r_eq_30", "r_gt_30"]
    masks = cal.band_masks(r.astype(float), bands)
    decomp = cal.decompositions({"Full": p}, z, {"entitlement_band": masks}, unstable_ratio=0.1)
    blk = decomp["entitlement_band"]["Full"]
    assert abs(blk["additivity_residual_pp"]) < 1e-9
    contrib = sum(g["contribution_pp"] for g in blk["groups"].values())
    assert abs(contrib - blk["gap_pp"]) < 1e-9


def test_change_decomposition_identity():
    rng = np.random.default_rng(3)
    bands = ["r_eq_0", "r_1_7", "r_8_15", "r_16_29", "r_eq_30", "r_gt_30"]

    def one(n: int, seed: int) -> dict:
        rr = np.random.default_rng(seed)
        z = (rr.random(n) < 0.75).astype(float)
        p = np.clip(z + rr.normal(-0.08, 0.12, size=n), 0, 1)
        r = rr.choice([0, 3, 10, 20, 30, 40], size=n)
        return cal.gap_decomposition(p, z, cal.band_masks(r.astype(float), bands))

    g1, g2 = one(300, 4), one(400, 5)
    for ref in cal.REFERENCES:
        ch = cal.change_decomposition(g1, g2, reference=ref)
        assert abs(ch["additivity_residual_pp"]) < 1e-9
        assert abs(ch["composition_pp"] + ch["within_pp"] - ch["change_pp"]) < 1e-9


def test_owner_checks_artifact_if_present(repo: Path):
    path = repo / "artifacts/m5/d1/d1_owner_checks.json"
    if not path.exists():
        pytest.skip("D1 artifacts not present")
    checks = json.loads(path.read_text())["checks"]
    for row in checks.values():
        assert row["consistent_at_reported_rounding"]
        assert row["abs_diff"] < 0.01


def test_artifacts_reconcile_to_m5c_if_present(repo: Path):
    path = repo / "artifacts/m5/d1/d1_heterogeneity.json"
    if not path.exists():
        pytest.skip("D1 artifacts not present")
    het_art = json.loads(path.read_text())["heldout"]
    for L in ("30", "60"):
        for pop in ("F", "R"):
            for label, cell in het_art["landmarks"][L]["reconciliation"][pop].items():
                if label.startswith("vs_"):
                    continue
                assert abs(cell["additivity_residual"]) < 1e-6
                assert cell["vs_monetary_tables_abs_diff"] < 1e-4
                for m in cell.get("matched_m5c_comparisons", []):
                    assert m["abs_diff"] < 1e-4
