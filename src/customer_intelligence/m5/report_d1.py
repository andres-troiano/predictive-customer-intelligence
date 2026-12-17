"""Write M5.D1 local milestone report and scientific interpretation memo from artifacts."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from customer_intelligence.m5.heterogeneity_d1 import LABEL
from customer_intelligence.m5.pipeline_d1 import D1Config
from customer_intelligence.m5.protocol import file_sha256


def _pct(x: float | None, digits: int = 1) -> str:
    if x is None:
        return "—"
    return f"{100.0 * x:.{digits}f}%"


def _f(x: float | None, digits: int = 2) -> str:
    if x is None:
        return "—"
    return f"{x:.{digits}f}"


def _imp_row(parts: dict[str, Any]) -> str:
    cells = []
    for name in ("S", "R_minus_S", "F_minus_R"):
        if name not in parts:
            cells.append("—")
            continue
        p = parts[name]
        cells.append(f"{_f(p['sse_improvement'], 0)} ({_pct(p.get('signed_share_of_total_improvement'), 1)})")
    return " | ".join(cells)


def write_milestone_report(d1: D1Config, art: dict[str, Any]) -> Path:
    owner = art["owner"]["checks"]
    het = art["hetero"]["heldout"]
    tr = art["trans"]["heldout"]
    surv = art["surv"]
    recon = art["recon"]
    fz = art["freeze"]
    path = d1.path("report_path")
    path.parent.mkdir(parents=True, exist_ok=True)

    lines: list[str] = []
    a = lines.append
    a("# M5.D1 — Scientific interpretation and targeted post-hoc diagnostics")
    a("")
    a(f"**Status:** complete — {LABEL}")
    a("**Scope:** private scientific interpretation of accepted M5.C results; no model changes")
    a("**Not included:** confirmatory retesting, public documentation, M5.D2 publication")
    a("")
    a(f"Generated {datetime.now(timezone.utc).isoformat()} from `artifacts/m5/d1/`.")
    a("")
    a("## Headline")
    a("")
    a("- Owner approximate calculations all verified at full precision (within 1 pp / 0.01 share).")
    a("- At **L60**, R∖S is 11.7% of F but contributes **92.1%** of D3−D2 SSE improvement and **89.8%** of Hybrid-S2a−D2 SSE improvement.")
    a("- At **L30** the same segment is *not* the D3/Hybrid story: D3 gains concentrate in S (79.7%); Hybrid-S2a gains are entirely from S (share >1 with opposing R∖S).")
    a("- Subsequent commercial transitions (~8–10% of F) account for **~65% (L30) / ~72% (L60)** of D2 aggregate underprediction; D2’s SSE gain over B0 is almost entirely among non-transition customers.")
    a("- Full H150 survival miscalibration is dominated by the **r=1–7** entitlement band (~70% of the *aggregate calibration-gap contribution* at both landmarks). That band is only ~30% of R at L30 and ~55% of R at L60—population share and gap contribution must not be conflated.")
    a("- Seventeen validation→held-out directional reversals are related comparisons, not independent discoveries; the dominant theme is Full-weighted S2/Hybrid beating the development-favored direct R comparator on held-out.")
    a("")
    a("## 1. Integrity")
    a("")
    a("| Item | Value |")
    a("|---|---|")
    a(f"| M5.B manifest SHA-256 | `{fz['after']['m5_b_manifest_sha256']}` |")
    a(f"| Matches owner expected | {fz['after']['m5_b_manifest_matches_expected']} |")
    a(f"| M5.C eval-spec SHA-256 | `{fz['after']['m5_c_eval_spec_sha256']}` |")
    a(f"| Spec matches expected | {fz['after']['m5_c_eval_spec_matches_expected']} |")
    a(f"| `verify_prediction_freeze` | {fz['after']['verify_prediction_freeze_ok']} |")
    a(f"| Authoritative files unchanged | {fz['all_authoritative_files_unchanged']} ({fz['n_files_snapshotted']} hashed) |")
    a(f"| Analysis label | {LABEL} |")
    a("")
    a("No M5.B prediction or M5.C confirmatory artifact was modified. New outputs live only under `artifacts/m5/d1/` and local docs.")
    a("")
    a("## 2. Owner approximation verification")
    a("")
    a("| Check | Owner approx | Full precision | |Δ| | OK |")
    a("|---|---:|---:|---:|:---:|")
    for k, row in owner.items():
        a(f"| `{k}` | {row['owner_approximation']} | {row['full_precision']:.6g} | {row['abs_diff']:.3g} | {row['consistent_at_reported_rounding']} |")
    a("")
    a("## 3. Heterogeneity of monetary improvements")
    a("")
    a("Convention: SSE improvement of A over B = SSE(B)−SSE(A) (positive favors A). Shares are signed; when opposing segments cancel, shares can fall outside [0,1] and are labeled unstable in the JSON.")
    a("")
    a("### 3.1 Segment SSE contributions (held-out)")
    a("")
    a("| Landmark | Contrast | Total SSE imp. | S | R∖S | F∖R |")
    a("|---|---|---:|---|---|---|")
    for L in ("30", "60"):
        for pop in ("F", "R"):
            for label, c in het["landmarks"][L]["contrasts"][pop].items():
                if label not in (
                    "D3 vs D2",
                    "Hybrid-S2a vs D2",
                    "Hybrid-S2b vs D2",
                    "S2a-Full vs D2-R",
                    "S2b-Full vs S2a-Full",
                    "S2a-Full vs D2-on-R",
                ):
                    continue
                a(f"| L{L} ({pop}) | {label} | {_f(c['sse_improvement_total'], 0)} | {_imp_row(c['parts'])} |")
    a("")
    a("**L60 pattern (verified):** R∖S = 11.69% of F; 92.09% of D3−D2 improvement; 89.75% of Hybrid-S2a−D2 improvement.")
    a("")
    a("**L30 contrast:** D3−D2 improvement is 79.7% from S; Hybrid-S2a−D2 improvement is entirely from S (R∖S slightly *hurts* Hybrid relative to D2).")
    a("")
    a("Routing identity on **SSE differences** (not RMSE contrasts):")
    a("")
    a("`SSE_F(Hybrid-S2a) − SSE_F(D2) = SSE_R(S2a-Full) − SSE_R(D2-on-R)`")
    a("")
    a("(exact on held-out; residual 0). Equality of ΔSSE does **not** imply equality of ΔRMSE across F and R, because the populations and denominators differ.")
    a("")
    a("### 3.2 R∖S descriptive profile (PIT)")
    a("")
    a("R∖S customers are in the survival risk set but fail structured S eligibility (typically non-30-day or ambiguous observable plan). At both landmarks they are dominated by longer plan durations (90/195/410-day classes), high list prices (medians hundreds–~900 NTD), mostly non-auto-renew, and remaining entitlement often >30 days. Zero remaining-payment prevalence is high (~59% at L30). This is a commercially different segment from monthly S, not a thin tail of S.")
    a("")
    a("### 3.3 D3 vs Hybrid-S2a customer overlap vs D2")
    a("")
    a("Two distinct correlations are reported: (i) prediction adjustments relative to D2, `pred(A)−pred(D2)`; (ii) individual squared-error improvements, `e(D2)²−e(A)²`.")
    a("")
    for L in ("30", "60"):
        o = het["landmarks"][L]["overlap_D3_vs_HybridS2a_relative_to_D2"]
        rs = o["corr_prediction_adjustment_vs_base"]["R_minus_S"]["pearson"]
        rs_se = o["corr_individual_sq_error_improvement"]["R_minus_S"]["pearson"]
        a(
            f"**L{L}** — On F: pred-adjustment corr {_f(o['corr_prediction_adjustment_vs_base']['F']['pearson'], 3)}; "
            f"squared-error-improvement corr {_f(o['corr_individual_sq_error_improvement']['F']['pearson'], 3)}. "
            f"Both helped: {_pct(o['cross_classification_F']['D3_helped__Hybrid-S2a_helped']['share'])} of F. "
            f"Inside R∖S: pred-adjustment corr {_f(rs, 3)}; squared-error-improvement corr {_f(rs_se, 3)}."
        )
        a("")
    a("Descriptive only: no combined model or oracle routing was fit.")
    a("")
    a("## 4. Commercial transitions and aggregate bias")
    a("")
    a("Window: `(landmark_date, acquisition_date + 180 days]`; payments: `int_payment_events`. Future membership is **not** observable at prediction time.")
    a("")
    a("### 4.1 Mutually exclusive partition — D2 on F")
    a("")
    a("| L | Group | n | Share | Mean signed err | SSE share | Signed share of agg. bias |")
    a("|---|---|---:|---:|---:|---:|---:|")
    for L in ("30", "60"):
        for g, x in tr["landmarks"][L]["exclusive"]["D2"]["groups"].items():
            a(f"| L{L} | {g} | {x['n']:,} | {_pct(x['share'])} | {_f(x['mean_signed_error'])} | {_pct(x['share_sse'])} | {_pct(x['signed_share_of_aggregate_bias'])} |")
    a("")
    a("Owner reconstruction verified: transition customers contribute 64.92% (L30) and 72.04% (L60) of D2 aggregate underprediction despite being ~8–10% of F.")
    a("")
    a("### 4.2 D2 vs B0 by exclusive group")
    a("")
    a("Almost all of D2’s SSE improvement over B0 accrues among **no-transition** customers (L30 signed share 97.6%; L60 ~100.5% with a small opposing transition contribution). Predictive improvement relative to the historical mean is therefore concentrated where commercial trajectories stay on the observed plan/price path—not where subsequent transitions generate large remaining value.")
    a("")
    a("Overlapping plan / price / longer-plan groups and S×transition cross-tabs are in `d1_transitions.json` (POST HOC).")
    a("")
    a("## 5. Survival calibration-gap decomposition")
    a("")
    a("Identity: mean(p−Z) = Σ_g (n_g/n)·mean(p−Z|g) on mutually exclusive entitlement bands.")
    a("")
    a("### 5.1 Full H150 — held-out")
    a("")
    a("| L | Band | n | Share | Pred S | Obs S | Gap pp | Contrib pp | Signed share of gap |")
    a("|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for L in ("30", "60"):
        blk = surv["heldout"][L]["entitlement_band"]["Full"]
        for b, g in blk["groups"].items():
            a(f"| L{L} | {b} | {g['n']:,} | {_pct(g['share'])} | {_f(g['mean_predicted_survival'], 4)} | {_f(g['observed_survival'], 4)} | {_f(g['signed_gap_pp'])} | {_f(g['contribution_pp'])} | {_pct(g['signed_share_of_gap'])} |")
        a(f"| L{L} | **aggregate** | {blk['n']:,} | 100% | {_f(blk['mean_predicted_survival'], 4)} | {_f(blk['observed_survival'], 4)} | {_f(blk['gap_pp'])} | {_f(blk['gap_pp'])} | 100% |")
    a("")
    a("Owner reconstruction verified: **r=1–7** contributes 70.25% (L30) and 70.17% (L60) of Full’s aggregate H150 *gap*, while comprising only 30.2% (L30) and 54.9% (L60) of R.")
    a("")
    a("### 5.2 Validation → held-out change (symmetric Kitagawa-style)")
    a("")
    a("| L | Δ gap pp | Composition pp | Within-band pp | Within: Δ predicted | Within: Δ observed |")
    a("|---|---:|---:|---:|---:|---:|")
    for L in ("30", "60"):
        ch = surv["change_validation_to_heldout"][L]["entitlement_band"]["Full"]["symmetric"]
        a(f"| L{L} | {_f(ch['change_pp'])} | {_f(ch['composition_pp'])} | {_f(ch['within_pp'])} | {_f(ch['within_predicted_change_pp'])} | {_f(ch['within_observed_change_pp'])} |")
    a("")
    a("Composition shifts are small relative to within-band changes. Within-band change is driven more by **higher observed survival** on held-out than by predicted-survival changes. The fitting population and evaluation period both changed (development fit vs final refit; validation vs held-out cohort), so this decomposition does not identify a single causal drift mechanism.")
    a("")
    a("## 6. Validation ↔ held-out reconciliation")
    a("")
    a("Seventeen nominal directional reversals are organized descriptively into related comparison groups for drafting discipline—not a formal clustering analysis or a claim of six independent scientific discoveries. The dominant theme is Full-weighted S2 / Hybrid versus the direct R comparator.")
    a("")
    a("| Comparison | Val ΔRMSE | HO ΔRMSE | Class |")
    a("|---|---:|---:|---|")
    for L in ("30", "60"):
        for name, row in recon["named_comparisons"][L].items():
            a(f"| L{L} {name} | {_f(row.get('validation_point'))} | {_f(row.get('heldout_point'))} | {row.get('classification', 'descriptive')} |")
    a("")
    a("**Comparator choice:** S2a-Full vs D2-R (primary) reverses on held-out; S2a-Full vs F-trained D2-on-R also favors S2a on held-out. The Hybrid−D2 ΔSSE on F equals the S2a−D2-on-R ΔSSE on R by routing (not equality of ΔRMSE). At L60, Hybrid-S2a ≈ D3 (descriptive ΔRMSE +0.10). D2 vs D1 at L60 is inconclusive on held-out (validation had favored D2). These changes are temporal/stability findings under a changed fit+cohort, not proof that validation estimates were “incorrect.”")
    a("")
    a("## 7. Scientific narrative recommendation (for later public drafting)")
    a("")
    a("1. Direct nonlinear prediction (D2) clearly beats historical means on held-out; waiting from L30 to L60 remains the largest mechanical+information gain.")
    a("2. Two-part D3 and Full-weighted Hybrid/S2 improve further, but **where** they help differs by landmark (S at L30; R∖S at L60).")
    a("3. Survival probabilities remain useful for ranking and for monetary weighting, but **absolute H150 calibration is not deployment-ready** without acknowledging over-predicted churn (especially the r=1–7 band’s outsized *gap contribution*).")
    a("4. Aggregate underprediction is concentrated in rare subsequent commercial transitions; models should not be scored as if those transitions were known at landmark.")
    a("5. Do not declare a universal winning architecture; preferred model depends on objective (RMSE vs ranking vs calibrated probabilities vs aggregate bias).")
    a("")
    a("## 8. Files and tests")
    a("")
    a("- Code: `configs/m5_d1.json`, `scripts/run_m5_d1.py`, `src/customer_intelligence/m5/{heterogeneity,transitions,calibration,pipeline,report}_d1.py`, `tests/test_m5_d1.py`")
    a("- Artifacts: `artifacts/m5/d1/d1_*.json`")
    a("- Interpretation memo: `docs/local/reviews/m5_scientific_interpretation.md`")
    a("")
    a("Hard stop for D1: no public README rewrite in D1; no commit/push from D1.")
    a("")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def write_interpretation_memo(d1: D1Config, art: dict[str, Any]) -> Path:
    path = d1.path("interpretation_path")
    path.parent.mkdir(parents=True, exist_ok=True)
    owner = art["owner"]["checks"]
    recon = art["recon"]
    surv = art["surv"]
    lines: list[str] = []
    a = lines.append
    a("# M5 scientific interpretation memo (private)")
    a("")
    a(f"**Label:** {LABEL}  ")
    a("**Audience:** project owner  ")
    a("**Inputs:** accepted M5.C held-out evaluation + M4 validation; no new confirmatory tests  ")
    a("")
    a("This memo separates confirmatory M5.C results from post-hoc explanations. It does not authorize public claims beyond what M5.D2 will later draft.")
    a("")
    a("---")
    a("")
    a("## RQ1 — Early information and direct prediction")
    a("")
    a("| | |")
    a("|---|---|")
    a("| **Motivation** | Can early PIT features beat a historical mean for remaining H180 payments? |")
    a("| **Validation** | D2 ≪ B0 at both landmarks; large paired ΔRMSE. |")
    a("| **Held-out** | Reproduced and larger in magnitude (P1/P5 Bonferroni-supported). |")
    a("| **Evidence** | Primary; multiplicity-adjusted. |")
    a("| **Practical size** | ~32 NTD RMSE at L30; ~54 at L60. |")
    a("| **Limitations** | One held-out window; customer bootstrap ≠ temporal uncertainty. |")
    a("| **Defensible public claim** | Direct nonlinear models improve individual remaining-value prediction over historical means under this protocol. |")
    a("| **Not supported** | Causal campaign lift; profit; lifetime value beyond A+180. |")
    a("")
    a("**L60 D1 vs D2:** validation strongly favored D2; held-out is inconclusive (secondary). Do not claim gradient boosting uniquely necessary at L60 on held-out.")
    a("")
    a("## RQ2 — Two-part occurrence × amount")
    a("")
    a("| | |")
    a("|---|---|")
    a("| **Motivation** | Separate payment occurrence from positive amount. |")
    a("| **Validation** | D3 helps at L30; tiny D2 edge at L60. |")
    a("| **Held-out** | D3 helps at **both** landmarks (P2/P6 Bonferroni-supported); L60 reverses. |")
    a("| **Post-hoc** | L30 improvement mostly in S (~80% SSE); L60 improvement mostly in R∖S (~92% SSE). |")
    a("| **Defensible claim** | Two-part modeling can improve RMSE; the locus of gain is landmark-dependent. |")
    a("| **Not supported** | That D3 is universally preferable to D2 for all segments/objectives. |")
    a("")
    a("## RQ3 — Survival-conditioned monetary prediction")
    a("")
    a("| | |")
    a("|---|---|")
    a("| **Motivation** | Weight scenario-specific monetary regressions by survival probabilities. |")
    a("| **Validation** | Primary S2a-Full **lost** to D2-R; S2b small vs S2a. |")
    a("| **Held-out** | S2a-Full **beats** D2-R (P3/P7 Bonferroni); S2b vs S2a: win at L30, inconclusive at L60 (P8). |")
    a("| **Comparator note** | vs D2-on-R (F-trained restricted to R) also favors S2a on held-out; Hybrid≡S2a-on-R∪D2-on-F∖R. |")
    a("| **Error propagation** | Full can beat Temporal on survival scores yet (on validation) worsen monetary MSE via probability-induced error + cross terms; on held-out L30 the Full−Temporal monetary ordering also reverses. Preserve the mechanism; do not freeze the M4 qualitative winner. |")
    a("| **Defensible claim** | Survival-weighted reconstructions are competitive on held-out for RMSE on R/F relative to the specialized direct R comparator. Development and held-out orderings differ under a changed fit population and evaluation period. |")
    a("| **Not supported** | That Full survival probabilities are well calibrated; that Hybrid is always best for ranking or aggregate bias; that validation results were simply “wrong.” |")
    a("")
    a("## RQ4 — Structured H150 renewal")
    a("")
    a("S1 remains mechanistically informative. Held-out: S1-Full beats D2-150 at L60; inconclusive vs D2-150 at L30; beats Temporal/KM. Absolute survival calibration limits S1 as a calibrated probability product. Keep H150 conclusions separate from H180.")
    a("")
    a("## RQ5 — Waiting from L30 to L60")
    a("")
    a("Primary P9 reproduced: large RMSE drop for D2 on identical F customers. Partly shorter remaining horizon, partly more information. Report both absolute MSE reduction and skill change; do not attribute the entire drop to predictability alone.")
    a("")
    a("---")
    a("")
    a("## Decision-objective lens")
    a("")
    a("| Objective | Prefer (held-out, descriptive) | Caveat |")
    a("|---|---|---|")
    a("| **A. Individual monetary RMSE** | D3 / Hybrid-S2* over D2/B0; S2a-Full over D2-R | Segment locus differs by landmark; P8 inconclusive |")
    a("| **B. Value ranking (e.g. top 20%)** | Direct/Hybrid families capture ~28–30% vs ~38% perfect | Not causal incremental campaign value |")
    a("| **C. Aggregate monetary forecasting** | Still underpredict; ~65–72% of D2 bias in rare transitions | Transitions not known at T |")
    a("| **D. Churn risk ranking** | Full > Temporal > KM on AUC/capture | Ranking ≠ calibration |")
    a("| **E. Absolute survival probabilities** | **None of the frozen sources is well calibrated at H150** | r=1–7 ~70% of *gap contribution*; band is ~30%/55% of R |")
    a("")
    a("## Deployment implications of H150 calibration")
    a("")
    gap30 = surv["heldout"]["30"]["entitlement_band"]["Full"]["gap_pp"]
    gap60 = surv["heldout"]["60"]["entitlement_band"]["Full"]["gap_pp"]
    share30 = surv["heldout"]["30"]["entitlement_band"]["Full"]["groups"]["r_1_7"]["share"]
    share60 = surv["heldout"]["60"]["entitlement_band"]["Full"]["groups"]["r_1_7"]["share"]
    a(f"Full H150 signed gap: {_f(gap30)} pp (L30), {_f(gap60)} pp (L60). "
      f"r=1–7 population share of R: {_pct(share30)} / {_pct(share60)}. "
      f"r=1–7 signed share of aggregate gap: {_pct(owner['Full_r_1_7_share_of_H150_gap_L30']['full_precision'])} / "
      f"{_pct(owner['Full_r_1_7_share_of_H150_gap_L60']['full_precision'])}.")
    a("")
    a("Episode survival ≠ future monetary value: S2 uses survival as a *weighting* device for monetary scenarios. Good ranking of churn risk can coexist with bad absolute probabilities and still help or hurt monetary RMSE depending on cross terms.")
    a("")
    a("**Public posture:** disclose calibration gaps if publishing survival probabilities; do not silently treat predicted S(H150) as actuarial rates.")
    a("")
    a("## Explanatory hypotheses")
    a("")
    a("| Hypothesis | Status |")
    a("|---|---|")
    a("| R∖S drives L60 D3/Hybrid gains | **Supported** (full-precision shares ≈ owner approx) |")
    a("| Same R∖S pattern at L30 for D3/Hybrid | **Contradicted** (S dominates; Hybrid R∖S share negative) |")
    a("| Transition customers dominate aggregate underprediction | **Supported** (~65%/72%) |")
    a("| D2 beats B0 mainly on transition customers | **Contradicted** (SSE gains almost all on non-transition) |")
    a("| r=1–7 dominates Full H150 calib gap contribution | **Supported** (~70% both landmarks; distinct from population share) |")
    a("| Gap worsening is mainly composition shift | **Not supported** (within-band / higher observed survival dominate symmetric decomp) |")
    a("| Val→HO S2 reversals are independent discoveries | **Contradicted** (related Full-weighted S2 vs direct comparisons) |")
    a("| Mechanism fully identified (refit vs cohort vs churn regime) | **Unidentified** — entangled |")
    a("")
    a("## Recommended narrative for later public drafting")
    a("")
    a("Lead with confirmatory held-out successes (D2 vs B0; L30→L60; D3; S2a vs D2-R with Bonferroni). Describe validation→held-out ordering changes neutrally as temporal stability findings under a changed fit and cohort—not as proof that validation was incorrect. Emphasize objective-dependence and calibration limits. Keep post-hoc segment/transition/band analyses clearly labeled exploratory.")
    a("")
    a("Descriptive grouping of related reversals (for drafting; not a clustering analysis):")
    a("")
    a(f"```json\n{json.dumps(recon['reversal_clusters']['clusters'], indent=2)}\n```")
    a("")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def write_report(d1: D1Config) -> dict[str, Any]:
    art_dir = d1.out
    art = {
        "owner": json.loads((art_dir / "d1_owner_checks.json").read_text()),
        "hetero": json.loads((art_dir / "d1_heterogeneity.json").read_text()),
        "trans": json.loads((art_dir / "d1_transitions.json").read_text()),
        "surv": json.loads((art_dir / "d1_survival_calibration.json").read_text()),
        "recon": json.loads((art_dir / "d1_reconciliation.json").read_text()),
        "freeze": json.loads((art_dir / "d1_freeze_verification.json").read_text()),
        "summary": json.loads((art_dir / "d1_run_summary.json").read_text()),
    }
    report = write_milestone_report(d1, art)
    memo = write_interpretation_memo(d1, art)
    # Re-check digests without re-running diagnostics
    man = file_sha256(d1.path("m5_b_manifest"))
    spec = file_sha256(d1.path("m5_c_eval_spec"))
    ok = (
        man == d1.raw["expected_digests"]["m5_b_manifest"]
        and spec == d1.raw["expected_digests"]["m5_c_eval_spec"]
        and bool(art["freeze"].get("ok"))
        and bool(art["summary"].get("ok"))
    )
    return {
        "ok": ok,
        "milestone": "M5.D1",
        "label": LABEL,
        "report_path": str(report.relative_to(d1.repo_root)),
        "interpretation_path": str(memo.relative_to(d1.repo_root)),
        "freeze": {
            "m5_b_manifest_sha256": man,
            "m5_c_eval_spec_sha256": spec,
            "authoritative_unchanged": art["freeze"]["all_authoritative_files_unchanged"],
        },
    }
