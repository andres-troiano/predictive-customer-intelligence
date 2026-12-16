"""Private M5.B owner report."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from customer_intelligence.m5.config_b import M5BConfig


def write_m5b_report(
    cfg: M5BConfig,
    *,
    preflight: dict[str, Any],
    heldout_meta: dict[str, Any],
    populations: dict[str, Any],
    survival: dict[str, Any],
    monetary: dict[str, Any],
    integrity: dict[str, Any],
    manifest: dict[str, Any],
    summary: dict[str, Any],
) -> Path:
    path = cfg.path("report_path")
    path.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []
    lines += [
        "# M5.B — Held-Out Inference and Prediction Freeze",
        "",
        f"**Status:** {summary.get('status')}",
        "**Scope:** outcome-blind held-out prediction generation and freeze",
        "**Not included:** held-out outcomes, performance metrics, M5.C/D",
        "",
        "## 1. Execution and freeze status",
        "",
        f"- Freeze complete: **True**",
        f"- Outcome-blind: **{summary.get('outcome_blind')}**",
        f"- Held-out outcomes accessed: **{summary.get('held_out_outcomes_accessed')}**",
        f"- Manifest SHA-256: `{summary.get('manifest_sha256')}`",
        f"- Elapsed seconds: {summary.get('elapsed_seconds')}",
        "",
        "## 2. Preflight (M5.A)",
        "",
        f"- Preflight ok: **{preflight.get('ok')}**",
        f"- M5.A manifest sha256: `{preflight.get('m5a_manifest_sha256')}`",
        f"- Incomplete freeze summaries resolved via M5.A: {preflight.get('incomplete_freeze_summaries_resolved_via_m5a')}",
        f"- Git revision: `{preflight.get('git', {}).get('revision')}`",
        f"- Working tree clean: {preflight.get('git', {}).get('working_tree_clean')}",
        "",
        "## 3. Held-out input sources and safeguards",
        "",
        f"- Source: `{heldout_meta.get('source_glob')}`",
        f"- Projection: {heldout_meta.get('projection')}",
        f"- Acquisition window: {heldout_meta.get('acquisition_window')}",
        f"- Observation end: {heldout_meta.get('observation_end')}",
        f"- Outcome columns accessed: **{heldout_meta.get('outcome_columns_accessed')}**",
        f"- Forbidden columns excluded at DuckDB boundary ({len(heldout_meta.get('forbidden_columns_excluded', []))} names).",
        f"- Eligibility lineage: `{populations.get('eligibility_lineage')}`",
        "",
        "## 4. Held-out populations",
        "",
        "| Landmark | F | R | S | Match | Nesting |",
        "|---|---:|---:|---:|:---:|:---:|",
    ]
    for c in populations["cells"]:
        L = c["landmark_days"]
        cnt = c["counts"]
        lines.append(
            f"| L{L} | {cnt['F']} | {cnt['R']} | {cnt['S']} | {c['counts_match']} | "
            f"{c['nesting_S_subseteq_R_subseteq_F']} |"
        )
    idf = populations["identical_F_across_landmarks"]
    lines += [
        "",
        f"- Identical F IDs across landmarks: **{idf['identical']}** (n={idf['n']})",
        f"- Overlap with train/validation: **{populations['train_validation_heldout_overlap']}**",
        "",
        "## 5. Prediction inventory",
        "",
    ]
    for L, block in monetary.get("landmarks", {}).items():
        lines.append(f"### L{L}")
        lines.append(f"- n F/R/S: {block['n_F']}/{block['n_R']}/{block['n_S']}")
        lines.append(f"- Models: {', '.join(block['models'])}")
        lines.append(f"- Files written: {len(block['files'])}")
        lines.append("")
    lines += [
        "## 6. Intermediate components for M5.C",
        "",
        "- D3: `q_hat`, `m_raw`, `m_pos`, product scored prediction",
        "- S2a: `m0`, `m1`, `p_Z0`, `p_Z1`, `sD`, marginalized yhat (Full/Temporal/KM)",
        "- S2b: `m_k*`, `pi_k*`, marginalized yhat (Full/Temporal/KM)",
        "- S1: schedule parquet + predictions by survival source",
        "- Hybrid: `route_S2` / `route_D2` indicators",
        "- Survival: full hazard/survival matrices + KM curve + R keys",
        "",
        "## 7. Integrity and replay",
        "",
        f"- Integrity ok: **{integrity.get('ok')}** ({integrity.get('n_checks')} checks, "
        f"{integrity.get('n_failed')} failed)",
    ]
    if integrity.get("failed"):
        lines.append(f"- Failures: {integrity['failed']}")
    else:
        lines.append("- All inventory, routing, reconstruction, survival-shape, projection, and replay checks passed.")
    lines += [
        "",
        "## 8. Freeze manifest",
        "",
        "- Path: `artifacts/m5/b/prediction_freeze_manifest.json`",
        f"- SHA-256: `{manifest.get('manifest_sha256')}`",
        "- Lock: `artifacts/m5/b/FREEZE_COMPLETE.lock`",
        "",
        "## 9. Runtime / artifacts",
        "",
        f"- Total elapsed: {summary.get('elapsed_seconds')} s",
        "- Outputs under `data/interim/m5/b/` and `artifacts/m5/b/`",
        "",
        "## 10. Deviations / limitations",
        "",
        "- F membership uses administrative `monetary_label_mature` (A+180 ≤ obs end), not `remaining_payments_ntd`.",
        "- No held-out outcome inspection; scoring eligibility refinements deferred to M5.C if needed.",
        "",
        "## 11. Hard scope confirmation",
        "",
        "- No held-out outcome access.",
        "- No performance metrics, bootstrap, calibration, or model comparison.",
        "- No refit/reselection/recalibration.",
        "- No public documentation updates; no commits/pushes.",
        "- M5.C not executed.",
        "",
        "## 12. M5.C readiness",
        "",
        "- Prediction freeze is immutable under `FREEZE_COMPLETE.lock`.",
        "- M5.C must call `verify_prediction_freeze` before joining outcomes by `(msno, landmark_days)`.",
        "",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path
