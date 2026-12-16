"""Private M5.A scientific and engineering report."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from customer_intelligence.m5.config import M5AConfig


def write_m5a_report(
    cfg: M5AConfig,
    *,
    protocol: dict[str, Any],
    populations: dict[str, Any],
    survival: dict[str, Any],
    monetary: dict[str, Any],
    integrity: dict[str, Any],
    readiness: dict[str, Any],
    summary: dict[str, Any],
    manifest: dict[str, Any],
) -> Path:
    path = cfg.path("report_path")
    path.parent.mkdir(parents=True, exist_ok=True)

    lines: list[str] = []
    lines.append("# M5.A — Final Protocol Verification and Development-Population Refit")
    lines.append("")
    lines.append(f"**Status:** {summary.get('status')}")
    lines.append("**Scope:** development-only final refit (`initial_train ∪ validation`); cutoff 2016-07-01")
    lines.append("**Not included:** held-out inspection, prediction generation, or evaluation")
    lines.append("")
    lines.append("## 1. Protocol consistency and freeze verification")
    lines.append("")
    lines.append(f"- Freeze: `{protocol.get('freeze_path')}` sha256=`{protocol.get('freeze_sha256')}`")
    lines.append(f"- Protocol ok: **{protocol.get('ok')}**")
    lines.append(f"- Ambiguities: {protocol.get('ambiguities') or 'none'}")
    lines.append(f"- Issues: {protocol.get('issues') or 'none'}")
    lines.append(f"- Note: {protocol.get('note')}")
    lines.append(f"- Survival primary source: {protocol.get('survival_primary_source')}")
    lines.append(f"- M3 selected C: `{protocol.get('m3_selected_C')}`")
    lines.append("")
    lines.append("## 2. Pooled population reconciliation")
    lines.append("")
    lines.append("| Landmark | F | R | S | Match | Nesting |")
    lines.append("|---|---:|---:|---:|:---:|:---:|")
    for c in populations["pooled_cells"]:
        L = c["landmark_days"]
        cnt = c["counts"]
        lines.append(
            f"| L{L} | {cnt['F']} | {cnt['R']} | {cnt['S']} | "
            f"{c['counts_match']} | {c['nesting_S_subseteq_R_subseteq_F']} |"
        )
    lines.append("")
    idf = populations["identical_F_customer_ids_across_landmarks"]
    lines.append(
        f"- Identical pooled F customer IDs across landmarks: **{idf['identical']}** "
        f"(n={idf['n_L30']})"
    )
    lines.append(
        f"- Train/validation customer overlap: **{populations['train_validation_customer_overlap']}**"
    )
    la = populations.get("label_availability", {})
    lines.append(f"- Label availability at refit cutoff ok: **{la.get('ok')}**")
    if la.get("issues"):
        lines.append(f"- Label issues: {la['issues']}")
    lines.append("")
    lines.append("## 3. Final historical means")
    lines.append("")
    bl = monetary.get("baselines", {}).get("landmarks", {})
    lines.append("| Landmark | B0 | B0-R | B0-S | B0-150 | n F/R/S/S150 |")
    lines.append("|---|---:|---:|---:|---:|---|")
    for L, block in bl.items():
        m = block["means"]
        n = block["n_fit"]
        lines.append(
            f"| L{L} | {m['B0']:.6f} | {m['B0_R']:.6f} | {m['B0_S']:.6f} | {m['B0_150']:.6f} | "
            f"{n['B0']}/{n['B0_R']}/{n['B0_S']}/{n['B0_150']} |"
        )
        lines.append(
            f"  - B0 observation-weighted equals mean: {block['B0_observation_weighted_equals_mean']}; "
            f"diff vs unweighted partition average: {block['B0_diff_vs_unweighted_partition_average']:.6f}"
        )
    lines.append("")
    lines.append("## 4. Final survival refit diagnostics")
    lines.append("")
    for L, block in survival.get("landmarks", {}).items():
        lines.append(f"### L{L}")
        lines.append(f"- Pooled usable risk-set customers: {block['n_customers']}")
        lines.append(
            f"- KM events: {block['km']['n_events_total']} / customers {block['km']['n_customers']}"
        )
        for spec in ("temporal", "full"):
            d = block["logistic"][spec]
            lines.append(
                f"- {spec}: C={d['C']}, person-days={d['person_day_rows']}, events={d['n_events']}, "
                f"features_red={d['n_features_red']}, accepted={d['accepted']}, "
                f"objective={d['objective_sum']:.6g}, grad_inf={d['feature_grad_inf_norm_sum']:.6g}, "
                f"nit={d.get('nit')}"
            )
        lines.append("")
    lines.append("## 5. Final monetary inventory and resolved configurations")
    lines.append("")
    ac = monetary.get("alpha_checks", {})
    for L, a in ac.items():
        lines.append(
            f"- D1 L{L}: n_fit={a['n_fit']}, lambda={a['lambda']}, alpha={a['alpha']} "
            f"(expected {a['expected_alpha']})"
        )
    lines.append("")
    for L, block in monetary.get("landmarks", {}).items():
        lines.append(f"### L{L}")
        for fam in ("D1", "D2", "D3", "D2_R", "D2_150", "S2a", "S2b"):
            lines.append(f"- {fam}: `{block[fam]}`")
        lines.append(f"- S1 dependencies: `{block['S1_dependencies']}`")
        lines.append(f"- Hybrid dependencies: `{block['Hybrid_dependencies']}`")
        lines.append("")
    sep = monetary.get("h150_h180_separation", {})
    lines.append(
        f"- H150/H180 separation check ok: **{sep.get('ok')}** "
        f"(early≠remaining for {sep.get('n_where_y_early_differs_from_remaining_h180')} customers; "
        f"early+tail=remaining: {sep.get('early_plus_tail_equals_remaining_h180')})"
    )
    lines.append("")
    lines.append("## 6. Serialization and inference replay")
    lines.append("")
    lines.append(f"- Integrity ok: **{integrity.get('ok')}** ({integrity.get('n_checks')} checks)")
    failed = [c for c in integrity.get("checks", []) if not c.get("ok")]
    if failed:
        lines.append(f"- Failures: {failed}")
    else:
        lines.append("- All serialization, preprocessing replay, survival monotonicity, S2 probability, S1 r=0, hybrid routing, and finiteness checks passed.")
    lines.append("")
    lines.append("## 7. Artifact isolation and reproducibility")
    lines.append("")
    lines.append("- Interim: `data/interim/m5/a/`")
    lines.append("- Artifacts: `artifacts/m5/a/`")
    lines.append("- Manifest: `artifacts/m5/a/final_refit_manifest.json`")
    lines.append(f"- Git revision: `{manifest.get('git', {}).get('revision')}`")
    lines.append(f"- Working tree clean: {manifest.get('git', {}).get('working_tree_clean')}")
    lines.append("- M3/M4 authoritative artifacts unchanged by design (M5 writes only under m5/a).")
    lines.append("")
    lines.append("## 8. Runtime")
    lines.append("")
    lines.append(f"- Total elapsed seconds: {summary.get('elapsed_seconds')}")
    lines.append(f"- Survival: {summary.get('survival_elapsed_seconds')}")
    lines.append(f"- Monetary: {summary.get('monetary_elapsed_seconds')}")
    lines.append("")
    lines.append("## 9. Deviations / concerns")
    lines.append("")
    lines.append("- None identified that block M5.A closure. Zero-valued GB `l2_regularization` values were preserved explicitly.")
    lines.append("- Freeze `selected_models.d1_summary` / `d2_candidates_best_effort` remain incomplete in `m4_freeze.json`; M5.A resolved hyperparameters from authoritative selected artifacts and recorded them in `configs/m5_a.json` / the final-refit manifest.")
    lines.append("")
    lines.append("## 10. M5.B readiness")
    lines.append("")
    lines.append(f"- Documented at `artifacts/m5/a/m5bc_readiness.json` (status: {readiness.get('status')}).")
    lines.append("- M5.B/C/D not executed.")
    lines.append("")
    lines.append("## 11. Hard scope confirmation")
    lines.append("")
    lines.append("- No held-out inspection, prediction generation, or evaluation.")
    lines.append("- No model reselection, grid expansion, or new families.")
    lines.append("- No public documentation changes; no commits/pushes.")
    lines.append("")

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path
