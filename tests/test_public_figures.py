"""Tests for M5 public figure export/render (no customer data, no pipeline imports)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from customer_intelligence.m0.config import find_repo_root
from customer_intelligence.public_figures.export_aggregates import (
    SCHEMA_VERSION,
    build_figure_data,
)
from customer_intelligence.public_figures.render import render_all_figures

ROOT = find_repo_root(Path(__file__).resolve())
FIXTURE = ROOT / "tests" / "fixtures" / "public_figures_minimal.json"


@pytest.fixture(scope="module")
def minimal_figure_data() -> dict:
    with FIXTURE.open(encoding="utf-8") as f:
        return json.load(f)


def test_fixture_schema_and_identity_checks(minimal_figure_data: dict) -> None:
    assert minimal_figure_data["schema_version"] == SCHEMA_VERSION
    hyb_l60 = next(
        s
        for s in minimal_figure_data["segment_sse_contributions"]["segments"]
        if s["landmark"] == 60 and s["contrast"] == "Hybrid-S2a vs D2"
    )
    total = hyb_l60["sse_improvement_total_ntd2"]
    assert total == pytest.approx(78_395_201.83, rel=1e-6)
    part_sum = sum(p["sse_improvement_ntd2"] for p in hyb_l60["parts"])
    assert part_sum == pytest.approx(total, abs=1.0)


def test_exported_payload_has_no_forbidden_keys(minimal_figure_data: dict) -> None:
    raw = json.dumps(minimal_figure_data)
    assert "msno" not in raw
    assert "bootstrap_draw" not in raw
    for comp in minimal_figure_data["primary_delta_rmse_forest"]["comparisons"]:
        assert "bonferroni_ci_low" in comp
        assert comp["bonferroni_ci_low"] <= comp["point"] <= comp["bonferroni_ci_high"]


def test_s2a_decomp_validation_heldout_signs(minimal_figure_data: dict) -> None:
    rows = minimal_figure_data["s2a_full_minus_temporal_decomp"]
    held_l30 = next(r for r in rows if r["landmark"] == 30 and r["split"] == "heldout")
    assert held_l30["Delta_MSE"] == pytest.approx(-6936.50, rel=1e-3)
    assert held_l30["A_prob_squared_diff"] == pytest.approx(-3078.59, rel=1e-3)
    val_l30 = next(r for r in rows if r["landmark"] == 30 and r["split"] == "validation")
    assert val_l30["Delta_MSE"] == pytest.approx(3743.97, rel=1e-3)


def test_renderer_runs_in_tmpdir(minimal_figure_data: dict, tmp_path: Path) -> None:
    out = tmp_path / "figs"
    res = render_all_figures(minimal_figure_data, out)
    assert res["ok"] is True
    expected = [
        "commercial_transition_shares.png",
        "experimental_timeline.png",
        "heldout_mse_skill_F.png",
        "primary_delta_rmse_forest.png",
        "s2a_full_minus_temporal_decomp.png",
        "segment_sse_contributions.png",
        "survival_ranking_calibration_heldout.png",
    ]
    for name in expected:
        assert (out / name).is_file() and (out / name).stat().st_size > 0


def test_build_from_live_aggregates_if_present() -> None:
    """Optional: validate live export when M5 artifacts exist (read-only)."""
    rel_paths = [
        ROOT / "artifacts/m5/c/monetary_tables.json",
        ROOT / "artifacts/m5/d1/d1_heterogeneity.json",
    ]
    if not all(p.is_file() for p in rel_paths):
        pytest.skip("M5 aggregate artifacts not available")
    sources = {}
    for rel in (
        "artifacts/m5/c/monetary_tables.json",
        "artifacts/m5/c/primary_comparisons.json",
        "artifacts/m5/c/diag_s2_decomposition.json",
        "artifacts/m5/c/validation_vs_heldout.json",
        "artifacts/m5/c/survival_evaluation.json",
        "artifacts/m5/d1/d1_transitions.json",
        "artifacts/m5/d1/d1_heterogeneity.json",
    ):
        with (ROOT / rel).open(encoding="utf-8") as f:
            sources[rel] = json.load(f)
    payload = build_figure_data(sources)
    p8 = next(c for c in payload["primary_delta_rmse_forest"]["comparisons"] if c["id"] == "P8")
    assert p8["point"] == pytest.approx(0.058, abs=0.01)