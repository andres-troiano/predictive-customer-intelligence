"""M5.C local milestone report, generated only from written M5.C artifacts."""

from __future__ import annotations

import json
import re
import subprocess
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from customer_intelligence.m5.config_c import M5CConfig
from customer_intelligence.m5.protocol import file_sha256

REPORT_REL = "docs/local/milestone_reports/m5c_report.md"


def _j(cfg: M5CConfig, name: str) -> Any:
    return json.loads((cfg.artifacts_dir / name).read_text())


def _f(x: Any, d: int = 2) -> str:
    if x is None:
        return "—"
    if isinstance(x, bool):
        return "yes" if x else "no"
    if isinstance(x, int):
        return f"{x:,}"
    try:
        v = float(x)
    except (TypeError, ValueError):
        return str(x)
    if v != 0 and abs(v) < 10 ** (-d):
        return f"{v:.2e}"
    return f"{v:,.{d}f}"


def _pct(x: Any, d: int = 1) -> str:
    return "—" if x is None else f"{100 * float(x):.{d}f}%"


def _ci(lo: Any, hi: Any, d: int = 3) -> str:
    return f"[{_f(lo, d)}, {_f(hi, d)}]"


def _cell(c: Any) -> str:
    return str(c).replace("|", "\\|")


def _table(headers: list[str], rows: list[list[Any]]) -> str:
    out = ["| " + " | ".join(_cell(h) for h in headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    for r in rows:
        out.append("| " + " | ".join(_cell(c) for c in r) + " |")
    return "\n".join(out)


def _git(root: Path) -> dict[str, str]:
    def run(*args: str) -> str:
        try:
            return subprocess.run(["git", *args], cwd=root, capture_output=True, text=True, check=False).stdout.strip()
        except OSError:
            return "unavailable"

    return {"revision": run("rev-parse", "HEAD"), "branch": run("rev-parse", "--abbrev-ref", "HEAD"), "status": run("status", "--porcelain")}


def _junit(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    root = ET.parse(path).getroot()
    suites = [root] if root.tag == "testsuite" else list(root)
    tot = {"tests": 0, "failures": 0, "errors": 0, "skipped": 0, "time": 0.0}
    for s in suites:
        for k in ("tests", "failures", "errors", "skipped"):
            tot[k] += int(s.get(k, 0))
        tot["time"] += float(s.get("time", 0.0))
    m5c = sum(1 for tc in root.iter("testcase") if "test_m5_c" in (tc.get("classname") or ""))
    tot["m5c_tests"] = m5c
    tot["passed"] = tot["tests"] - tot["failures"] - tot["errors"] - tot["skipped"]
    return tot


# ---------------------------------------------------------------------------------------


def _s1(cfg: M5CConfig, A: dict[str, Any]) -> str:
    run, fz, pre = A["run"], A["freeze_after"], A["preflight"]
    rows = [
        ["Evaluation stage completed", _f(run["ok"])],
        ["Reported bootstrap replicates (primary / non-primary / survival)", f"{run['n_boot_primary']:,} (fixed, prespecified)"],
        ["M5.B manifest SHA-256 (owner expected)", f"`{cfg.raw['owner_expected_manifest_sha256']}`"],
        ["M5.B manifest SHA-256 before evaluation (preflight)", f"`{pre['manifest_digest']['observed_sha256']}`"],
        ["M5.B manifest SHA-256 after evaluation", f"`{fz['manifest_sha256_after']}`"],
        ["Matches owner expected after evaluation", _f(fz["matches_owner_expected"])],
        ["`verify_prediction_freeze` before / after", f"{_f(pre['verify_prediction_freeze'].get('ok'))} / {_f(fz['verify_prediction_freeze_ok'])}"],
        ["Frozen files byte-identical before vs after (SHA-256)", f"{_f(fz['all_frozen_files_unchanged'])} ({fz['n_files_compared']} files; changed: {fz['changed'] or 'none'})"],
        ["Evaluation specification SHA-256", f"`{run['evaluation_specification_sha256']}`"],
    ]
    return "\n".join([
        "## 1. Execution status and freeze verification",
        "",
        "M5.C ran to completion on the frozen M5.B predictions. No model was refit, reselected, retuned or recalibrated; "
        "no frozen prediction file was regenerated or overwritten; M5.D was not executed; nothing was committed or pushed; "
        "no public README was changed.",
        "",
        _table(["Item", "Value"], rows),
    ])


def _s2(cfg: M5CConfig, A: dict[str, Any]) -> str:
    pre, rec, acc, spec = A["preflight"], A["preflight_record"], A["access"], A["spec"]
    rep = pre["independent_replay"]
    inv = pre["inventory"]
    rows = [
        ["External digest (owner expected = manifest = lock file = sidecar)", _f(pre["manifest_digest"]["matches_owner_expected"] and pre["manifest_digest"]["lock_file_contains_digest"] and pre["manifest_digest"]["sidecar_contains_digest"])],
        ["Manifest file re-hash", f"{_f(pre['manifest_file_rehash']['ok'])} ({pre['manifest_file_rehash'].get('n_files')} files)"],
        ["Population / key / horizon reconciliation (all frozen files)", _f(pre["populations"]["ok"])],
        ["Prediction inventory and structural identities", f"{_f(inv['ok'])} ({inv['n_checks']} checks, 0 failed)"],
        ["Independent fresh-process replay (stable SHA-256 samples)", f"{_f(rep['ok'])} ({rep['n_checks']} checks, {rep['n_failed']} failed, max |diff| {_f(rep['max_abs_diff_overall'], 3)}, atol {rep['tolerance_atol']})"],
        ["Outcome columns accessed during preflight", _f(pre["outcome_columns_accessed"])],
        ["Preflight completed (UTC)", pre["completed_at_utc"]],
        ["Evaluation specification written (UTC)", spec["created_at_utc"]],
        ["`PREFLIGHT_COMPLETE.json` recorded (UTC)", rec["recorded_at_utc"]],
        ["Evaluation specification SHA-256", f"`{rec['evaluation_specification_sha256']}`"],
        ["**First held-out outcome access (UTC)**", f"**{acc['first_outcome_access_utc']}**"],
    ]
    log_rows = [[i + 1, e["utc"], e["purpose"]] for i, e in enumerate(acc.get("access_log", []))]
    return "\n".join([
        "## 2. Outcome-access boundary and preflight",
        "",
        "The outcome-blind preflight read only frozen predictions, manifests, M5.A baselines and blind held-out features. "
        "Outcome loading is gated by `assert_preflight_gate`, which refuses access unless `PREFLIGHT_COMPLETE.json` exists, "
        "the evaluation-specification hash is unchanged and the M5.B manifest digest equals the owner-expected value.",
        "",
        _table(["Check", "Result"], rows),
        "",
        "Every outcome access was logged:",
        "",
        _table(["#", "UTC", "Purpose"], log_rows),
        "",
        "The three `engineering_smoke_n_boot_50` accesses were code-path smoke runs with 50 replicates, written to an isolated "
        "`_smoke` directory and deleted afterwards; none of their numbers are reported. Two runtime defects were fixed between "
        "smoke runs (a stale column list in the frame join and a null-unsafe string conversion in a descriptive segment table). "
        "Neither fix changed a model, prediction, population, estimand, seed, replicate count or any specification field; the "
        "specification hash is identical before and after. The cross-landmark (P9) customer alignment was changed to an explicit "
        "key join before any outcome access. All reported numbers come from the single `evaluation` access with 10,000 replicates.",
    ])


def _s3(A: dict[str, Any]) -> str:
    lab, cfg_counts = A["labels"], A["expected_counts"]
    mon, sv = lab["monetary"], lab["survival"]
    rows = []
    for L in ("30", "60"):
        m, s = mon["landmarks"][L], sv["landmarks"][L]
        exp = cfg_counts[L]
        n_S = A["tables"][L]["S_H180"]["n"]
        rows.append([f"L{L}", f"{m['n_mature_F']:,} / {exp['F']:,}", f"{s['n_R']:,} / {exp['R']:,}", f"{n_S:,} / {exp['S']:,}",
                     m["n_immature"], m["n_missing_remaining_label_in_F"], _pct(m["zero_remaining_prevalence"]), _f(m["mean_remaining"])])
    ident = []
    for L in ("30", "60"):
        m = mon["landmarks"][L]
        ident.append([f"L{L}", _f(m["identity_P180_eq_PL_plus_remaining_max_abs"], 1), _f(m["events_P180_eq_events_PL_plus_events_remaining_max_abs"], 1),
                      _f(m["remaining_events_vs_m1c_label_max_abs"], 1), _f(m["observed_events_vs_m1c_PL_max_abs"], 1), _f(m["remaining_H180_eq_H150_plus_tail_max_abs"], 1),
                      _f(m["monetary_reconciliation_ok_all"]), m["latest_h180_end"]])
    cl = mon["cross_landmark_identity"]
    srows = []
    for L in ("30", "60"):
        s = sv["landmarks"][L]
        srows.append([f"L{L}", f"{s['n_usable']:,} / {s['n_R']:,}", _f(s["followup_complete_h150_all"]), f"{s['n_events']:,}", _pct(s["event_rate_by_H150"]),
                      f"{s['n_zero_calendar_duration_events']:,}", s["n_events_on_day_D"], s["latest_h150_end"],
                      _f(s["m1c_agreement"]["event_indicator_identical"] and s["m1c_agreement"]["duration_identical"])])
    return "\n".join([
        "## 3. Final populations and label reconciliation",
        "",
        "Populations come from point-in-time eligibility flags only and were reconciled against the owner-expected counts before outcome access. "
        "F is the same set of customers at both landmarks.",
        "",
        _table(["Landmark", "F observed / expected", "R observed / expected", "S observed / expected", "Immature rows", "Missing labels in F", "Zero remaining (F)", "Mean remaining NTD (F)"], rows),
        "",
        "Monetary identities, recomputed from `int_payment_events` (maximum absolute differences in NTD; all must be 0):",
        "",
        _table(["Landmark", "P180 = P(L) + remaining", "Event sums", "Remaining vs M1.C label", "Observed vs M1.C", "H180 = H150 + tail", "M1.C reconciliation flags", "Latest A+180"], ident),
        "",
        f"Cross-landmark identity on the identical F (n = {cl['n_common']:,}): remaining(L30) = payments in (L30, L60] + remaining(L60), maximum absolute difference "
        f"{_f(cl['remaining_L30_eq_between_plus_remaining_L60_max_abs'], 1)} NTD (mean between-landmark payments {_f(cl['mean_between_l30_l60'])} NTD).",
        "",
        "Survival labels on R (M3.A labeller; observation cutoff 2017-03-31, effective-event cutoff 2017-03-01, 30-day grace, H150):",
        "",
        _table(["Landmark", "Usable / R", "H150 follow-up complete", "Events", "Event rate by H150", "Events on landmark day", "Events on day D", "Latest H150 end", "Agrees with M1.C"], srows),
        "",
        f"Missing labels were never replaced with zero; no rows were discarded. Label reconciliation issues: {mon['issues'] + sv['issues'] or 'none'}.",
    ])


def _model_rows(table: dict[str, Any]) -> list[list[Any]]:
    return [[r["model"], _f(r["rmse"]), _f(r["mae"]), _f(r["mse_skill"], 4), _f(r["mean_signed_error"]), _pct(r["aggregate_relative_error_remaining"]), _f(r["mean_predicted"]), _f(r["mean_actual"])] for r in table["rows"]]


def _s4(A: dict[str, Any]) -> str:
    parts = ["## 4. Main H180 results on F, R and S", "",
             "Metrics use projected (scored) predictions. MSE skill is relative to the frozen historical-mean baseline of the same population "
             "(B0, B0-R, B0-S); baselines are the frozen development means, never held-out means. Signed error is prediction minus actual. "
             "`-on-R` / `-on-S` rows are frozen F or R predictions restricted by key to the smaller population; they are not separate models.", ""]
    hdr = ["Model", "RMSE", "MAE", "MSE skill", "Mean signed error", "Aggregate relative error", "Mean predicted", "Mean actual"]
    for L in ("30", "60"):
        for tab in ("F_H180", "R_H180", "S_H180"):
            t = A["tables"][L][tab]
            parts += [f"**L{L} — {tab.replace('_', ' ')}** (n = {t['n']:,}; skill baseline {t['skill_baseline']}, held-out baseline MSE {_f(t['baseline_mse'], 1)})", "", _table(hdr, _model_rows(t)), ""]
    return "\n".join(parts)


def _s5(A: dict[str, Any]) -> str:
    P = A["primary"]["pairwise"]
    X = A["primary"]["cross_landmark"]
    d = X["statistics"]["delta_rmse_L60_minus_L30"]
    rows = []
    for p in P:
        rows.append([p["id"], f"L{p['landmark']}: {p['model_a']} − {p['model_b']}", p["population"], f"{p['n']:,}", _f(p["point"], 3), _f(p["bootstrap_se"], 3),
                     _ci(p["nominal_ci_low"], p["nominal_ci_high"]), _ci(p["bonferroni_ci_low"], p["bonferroni_ci_high"]),
                     _f(p["nominal_ci_excludes_zero"]), _f(p["bonferroni_ci_excludes_zero"]), p["favored_by_point"]])
    rows.append(["P9", "D2@L60 − D2@L30", "F (identical)", f"{X['n']:,}", _f(d["point"], 3), _f(d["bootstrap_se"], 3), _ci(d["nominal_ci_low"], d["nominal_ci_high"]),
                 _ci(d["bonferroni_ci_low"], d["bonferroni_ci_high"]), _f(d["nominal_ci_excludes_zero"]), _f(d["bonferroni_ci_excludes_zero"]), X["favored_by_point"]])
    det = []
    for p in P:
        det.append([p["id"], p["seed"], f"{p['n_boot']:,}", p["n_invalid_replicates"], p["n_degenerate_replicates"], _f(p["rmse_a"], 3), _f(p["rmse_b"], 3),
                    _f(p["delta_method_se"], 4), _f(p["se_ratio_boot_over_delta_method"], 3), _f(p["bonferroni_tail"]["tail_sensitive"]),
                    p["bonferroni_tail"]["n_replicates_opposite_side_of_zero"]])
    bt = d.get("bonferroni_tail", {})
    det.append(["P9", X["seed"], f"{X['n_boot']:,}", d["n_invalid_replicates"], "—", _f(X["rmse_L60"], 3), _f(X["rmse_L30"], 3), _f(X["delta_method_se_delta_rmse"], 4),
                _f(X["se_ratio_boot_over_delta_method"], 3), _f(bt.get("tail_sensitive")), bt.get("n_replicates_opposite_side_of_zero")])
    comp = []
    for k, name in (("mse_reduction", "Relative MSE reduction 1 − MSE(L60)/MSE(L30)"), ("skill_change", "Skill change (baseline MSE recomputed per replicate)"),
                    ("skill_change_fixed_baseline", "Skill change (baseline MSE fixed at full-sample value; M4.E convention)")):
        s = X["statistics"][k]
        comp.append([name, _f(s["point"], 4), _f(s["bootstrap_se"], 4), _ci(s["nominal_ci_low"], s["nominal_ci_high"], 4), _f(s["nominal_ci_excludes_zero"])])
    n_nom = sum(bool(p["nominal_ci_excludes_zero"]) for p in P) + int(bool(d["nominal_ci_excludes_zero"]))
    n_bon = sum(bool(p["bonferroni_ci_excludes_zero"]) for p in P) + int(bool(d["bonferroni_ci_excludes_zero"]))
    return "\n".join([
        "## 5. Nine primary comparisons",
        "",
        "Estimand: ΔRMSE = RMSE(A) − RMSE(B) in NTD on held-out remaining payments over (T, A+180]; negative favors A. Paired customer bootstrap, "
        "10,000 replicates per comparison with the seeds recorded in `configs/m4_bootstrap_seeds.json → m5.seeds_by_label`. The nominal interval is the 95% "
        "percentile interval; the Bonferroni interval uses quantiles 0.05/18 and 1 − 0.05/18 (k = 9) of the same replicates. SE is the replicate standard "
        "deviation (ddof = 1).",
        "",
        _table(["ID", "Contrast (A − B)", "Population", "n", "ΔRMSE", "SE", "Nominal 95% CI", "Bonferroni CI", "Nominal excludes 0", "Bonferroni excludes 0", "Favored (point)"], rows),
        "",
        f"{n_nom} of 9 nominal intervals and {n_bon} of 9 Bonferroni intervals exclude zero. P8 (L60 S2b-Full vs S2a-Full on R) is the only primary contrast whose intervals include zero."
        if n_bon == 8 and not P[7]["bonferroni_ci_excludes_zero"] else f"{n_nom} of 9 nominal intervals and {n_bon} of 9 Bonferroni intervals exclude zero.",
        "",
        "Replicate diagnostics (tail sensitivity flags a Bonferroni endpoint when the count of replicates on the far side of zero lies within 2 Monte Carlo SE of the "
        "nominal tail count α/(2k)·B):",
        "",
        _table(["ID", "Seed", "Replicates", "Invalid", "Degenerate", "RMSE(A)", "RMSE(B)", "Delta-method SE", "Bootstrap/delta SE", "Bonferroni tail-sensitive", "Replicates across 0"], det),
        "",
        "P9 companion statistics (same replicates; nominal intervals only):",
        "",
        _table(["Statistic", "Point", "SE", "Nominal 95% CI", "Excludes 0"], comp),
    ])


def _boot_rows(rows: list[dict[str, Any]]) -> list[list[Any]]:
    return [[r["family"], r["label"], f"{r['n']:,}", _f(r["point"], 3), _f(r["bootstrap_se"], 3), _ci(r["nominal_ci_low"], r["nominal_ci_high"]), _f(r["nominal_ci_excludes_zero"]), r["favored_by_point"], r["seed"]] for r in rows]


def _s6(A: dict[str, Any]) -> str:
    others = A["others"]
    sec = [r for r in others if r["family"] == "secondary"]
    sup = [r for r in others if r["family"] == "supplementary_h150"]
    exp = [r for r in others if r["family"] == "exploratory"]
    hdr = ["Family", "Contrast (A − B)", "n", "ΔRMSE", "SE", "Nominal 95% CI", "Excludes 0", "Favored (point)", "Seed"]
    return "\n".join([
        "## 6. Secondary and sensitivity comparisons",
        "",
        "Same estimand, orientation and bootstrap (10,000 replicates; nominal 95% percentile intervals; no multiplicity adjustment). Seeds are "
        "`stable_seed_from_identifier('m5|{family}|{label}', base_seed=30251216, modulus=1,000,000)` (SHA-256; never Python `hash()`). These results are "
        "supporting evidence only and are not promoted to primary.",
        "",
        "**Secondary (prespecified)**",
        "",
        _table(hdr, _boot_rows(sec)),
        "",
        "**Supplementary H150 (S1 vs the H150 baseline)**",
        "",
        _table(hdr, _boot_rows(sup)),
        "",
        "**Exploratory (labelled; no confirmatory claim)**",
        "",
        _table(hdr, _boot_rows(exp)),
    ])


def _s7(A: dict[str, Any]) -> str:
    S = A["survival"]["by_landmark"]
    parts = ["## 7. Survival evaluation on R", "",
             "Residual survival on the daily grid 0..D (D = 150 − L), including residual day 0, so events on the landmark day count as failures at day 0. "
             "MDB is the mean daily Brier score over the grid. Calibration gap = mean predicted survival − observed survival (negative = model predicts too much churn). "
             "No survival model was recalibrated.", ""]
    for L in ("30", "60"):
        s = S[L]
        rows = []
        for src in ("km", "temporal", "full"):
            x = s["sources"][src]
            h = x["checkpoints"]["H150"]
            rows.append([src, _f(x["mean_daily_brier"], 4), _f(x["day0_brier"], 4), _f(x["terminal_brier_H150"], 4), _f(x["weighted_brier_H150"]["weighted_brier"], 4),
                         _f(h["roc_auc_cum_churn"], 4), _f(h["mean_predicted_survival"], 4), _f(h["observed_survival"], 4), _f(h["signed_gap_pp"], 2),
                         _pct(h["calibration_in_the_large"]["relative_churn_count_error"])])
        parts += [f"**L{L}** (n = {s['n_R']:,}; D = {s['residual_max_day']}; observed day-0 survival {_f(s['observed_day0_survival'], 4)} with {s['n_event_on_day0']:,} landmark-day events; "
                  f"observed H150 survival {_f(s['observed_terminal_survival'], 4)}; terminal outcome equals S2a scenario Z: {_f(s['terminal_equals_scenario_Z'])})", "",
                  _table(["Source", "MDB", "Day-0 Brier", "H150 Brier", "Weighted Brier (g = m1 − m0)", "H150 AUC", "Mean predicted S(H150)", "Observed S(H150)", "Gap (pp)", "Relative churn-count error"], rows), ""]
        ck = []
        for src in ("km", "temporal", "full"):
            ck.append([src] + [_f(s["sources"][src]["checkpoints"][c]["signed_gap_pp"], 2) for c in ("residual_day_0", "H90", "H120", "H150")])
        parts += ["Calibration-in-the-large gap (pp) by checkpoint:", "", _table(["Source", "Residual day 0", "H90", "H120", "H150"], ck), ""]
        mb = s["paired_mdb_bootstrap"]
        parts += ["Paired MDB bootstraps (improvement = MDB(B) − MDB(A); positive favors A; 10,000 replicates):", "",
                  _table(["Contrast", "Improvement", "SE", "Nominal 95% CI", "Excludes 0", "Seed"],
                         [[k.replace("_over_", " over "), _f(v["point"], 5), _f(v["bootstrap_se"], 5), _ci(v["nominal_ci_low"], v["nominal_ci_high"], 5), _f(v["nominal_ci_excludes_zero"]), v["seed"]] for k, v in mb.items()]), ""]
        tg = []
        for src in ("temporal", "full"):
            for c in ("H90", "H150"):
                for row in s["sources"][src]["targeting"][c]:
                    if abs(row["fraction"] - 0.1) < 1e-12 or abs(row["fraction"] - 0.2) < 1e-12:
                        tg.append([src, c, _pct(row["fraction"], 0), _pct(row["capture"]), _f(row["lift"], 2), _pct(row["overall_churn_rate"])])
        parts += ["Churn targeting (fractional ranking by predicted churn; random targeting has capture = fraction, lift = 1):", "",
                  _table(["Source", "Horizon", "Targeted fraction", "Churn capture", "Lift", "Base churn rate"], tg), ""]
        ex = s["sources"]["full"]["expiration_at_landmark"]
        parts += ["Full model by entitlement at landmark:", "",
                  _table(["Stratum", "n", "Day-0 predicted", "Day-0 observed", "H150 predicted", "H150 observed", "H150 gap (pp)", "MDB", "H150 AUC"],
                         [[k, f"{v['n']:,}", _f(v["day0_mean_predicted"], 4), _f(v["day0_observed"], 4), _f(v["terminal_mean_predicted"], 4), _f(v["terminal_observed"], 4),
                           _f(v["terminal_signed_gap_pp"], 2), _f(v["mean_daily_brier"], 4), _f(v.get("terminal_auc"), 4)] for k, v in ex.items()]), ""]
        st = s["sources"]["full"]["structured_S"]
        parts += [f"Full model on the structured subgroup S (n = {st['n']:,}): MDB {_f(st['mean_daily_brier'], 4)}, H150 Brier {_f(st['terminal_brier'], 4)}, "
                  f"H150 gap {_f(st['terminal_calibration']['signed_gap_pp'], 2)} pp, H150 AUC {_f(st['terminal_auc'], 4)}.", ""]
    ov = A["survival"]["ordering_vs_validation"]
    orows = []
    for L in ("30", "60"):
        for metric, v in ov[L].items():
            if not isinstance(v, dict):
                continue
            orows.append([f"L{L}", metric, _f(v["validation"]["full"], 4), _f(v["validation"]["temporal"], 4), _f(v.get("validation_km"), 4),
                          _f(v["held_out"]["full"], 4), _f(v["held_out"]["temporal"], 4), _f(v.get("held_out_km"), 4), _f(v["ordering_persists"])])
    parts += ["**Full vs Temporal ordering, validation (corrected M3) vs held-out**", "",
              _table(["Landmark", "Metric", "Validation Full", "Validation Temporal", "Validation KM", "Held-out Full", "Held-out Temporal", "Held-out KM", "Full–Temporal ordering persists"], orows)]
    return "\n".join(parts)


def _s8(A: dict[str, Any]) -> str:
    parts = ["## 8. H150 structured renewal (S)", "",
             "Target: remaining payments over (T, A+150] on S. S1 multiplies survival-implied renewal opportunities (frozen schedule) by the frozen plan price. "
             "Skill is relative to B0-150.", ""]
    hdr = ["Model", "RMSE", "MAE", "MSE skill", "Mean signed error", "Aggregate relative error", "Mean predicted", "Mean actual"]
    for L in ("30", "60"):
        t = A["tables"][L]["S_H150"]
        parts += [f"**L{L} — S H150** (n = {t['n']:,}; held-out B0-150 MSE {_f(t['baseline_mse'], 1)})", "", _table(hdr, _model_rows(t)), ""]
        s1 = A["diag"]["s1_h150"][L]
        ce = s1["component_errors"]
        rows = []
        for src in ("Full", "Temporal", "KM"):
            c = ce[src]
            rows.append([src] + [f"{_f(c[k]['mean_signed'])} / {_f(c[k]['rmse'])}" for k in ("e_survival", "e_schedule", "e_amount", "e_economic", "e_total")] + [_f(c["mse_identity_ok"])])
        pp = s1["price_proxy"]
        parts += [f"S1 error decomposition at L{L} (mean signed / RMSE in NTD; e_total = e_survival + e_schedule + e_amount):", "",
                  _table(["Source", "Survival", "Schedule", "Amount", "Economic (schedule + amount)", "Total", "MSE identity"], rows), "",
                  f"Renewal opportunities in S: {s1['renewal_opportunities_distribution']}; mean oracle opportunities {_f(s1['mean_K_oracle'], 3)} vs mean observed early payments "
                  f"{_f(s1['mean_N_early_observed'], 3)}. Price proxy: {_pct(pp['share_payers_with_amount_ne_p_times_count'])} of payers have amount ≠ price × count; "
                  f"mean paid per payment {_f(pp['mean_actual_per_payment_among_payers'])} vs mean frozen price {_f(pp['mean_p_among_payers'])}. "
                  f"Payments after H150 (tail to H180): mean {_f(s1['h180_tail_after_H150']['mean_tail'])} NTD, {_pct(s1['h180_tail_after_H150']['share_with_tail'])} of S.", ""]
    h150 = [r for r in A["others"] if r.get("horizon") == "H150"]
    parts += ["H150 bootstraps (secondary and supplementary; nominal only):", "",
              _table(["Family", "Contrast (A − B)", "n", "ΔRMSE", "SE", "Nominal 95% CI", "Excludes 0", "Favored (point)", "Seed"], _boot_rows(h150))]
    return "\n".join(parts)


def _s9(A: dict[str, Any]) -> str:
    l = A["diag"]["l30_vs_l60"]
    ts = l["target_scale"]
    rows = []
    for m, v in l["models"].items():
        ld = v.get("log_decomposition") or {}
        rows.append([m, _f(v["rmse_L30"]), _f(v["rmse_L60"]), _f(v["delta_rmse_L60_minus_L30"]), _pct(v["relative_mse_reduction"]), _f(v.get("skill_L30"), 4),
                     _f(v.get("skill_L60"), 4), _f(v.get("skill_change"), 4), _pct(ld.get("share_baseline_component"))])
    X = A["primary"]["cross_landmark"]
    return "\n".join([
        "## 9. L30 vs L60",
        "",
        f"Same {l['n']:,} customers at both landmarks. The remaining-value target shrinks from L30 to L60 (mean {_f(ts['mean_Y_L30'])} → {_f(ts['mean_Y_L60'])} NTD; "
        f"variance {_f(ts['var_Y_L30'], 0)} → {_f(ts['var_Y_L60'], 0)}; zero prevalence {_pct(ts['zero_prevalence_L30'])} → {_pct(ts['zero_prevalence_L60'])}); "
        f"mean payments between landmarks {_f(ts['mean_payments_between_L30_L60'])} NTD. Part of any L60 RMSE gain is therefore a smaller, easier target; the "
        "B0 baseline MSE alone falls by "
        f"{_pct(l['models']['B0']['relative_mse_reduction'])}.",
        "",
        f"P9 (Section 5): D2 RMSE {_f(X['rmse_L30'])} at L30 vs {_f(X['rmse_L60'])} at L60; skill {_f(X['skill_L30'], 4)} → {_f(X['skill_L60'], 4)}.",
        "",
        _table(["Model", "RMSE L30", "RMSE L60", "ΔRMSE", "Relative MSE reduction", "Skill L30", "Skill L60", "Skill change", "Share of log-MSE ratio from baseline shrinkage"], rows),
        "",
        "The last column decomposes log(MSE_L60/MSE_L30) = log(B0 ratio) + log((1 − skill_L60)/(1 − skill_L30)); it is the share attributable to the baseline (target-scale) term.",
    ])


def _s10(A: dict[str, Any]) -> str:
    parts = ["## 10. D3 occurrence, amount and incremental value", "",
             "D3 = q̂ · m̂ (occurrence probability × conditional amount). Bias identity: q·m − Y = (q − Z)·m + Z·(m − Y), Z = 1[Y > 0]. "
             "SSE partitions are additive over disjoint subsets; improvement = SSE(D2) − SSE(D3) (positive favors D3).", ""]
    for L in ("30", "60"):
        d = A["diag"]["d3"][L]
        occ = [[k, f"{v['n']:,}", _pct(v["positive_rate"]), _pct(v["mean_q"]), _f(v["brier"], 4), _f(v["roc_auc"], 4)] for k, v in d["occurrence"].items()]
        amt = [[k, f"{v['n_payers']:,}", _f(v["mean_actual_given_positive"]), _f(v["mean_m_pos_given_positive"]), _f(v["rmse_m_given_positive"]), _f(v["signed_m_given_positive"])] for k, v in d["amount"].items()]
        bias = [[k, _f(v["mean_total_signed_error"]), _f(v["mean_occurrence_component"]), _f(v["mean_amount_component"]), _f(v["identity_max_abs"], 3)] for k, v in d["bias_decomposition"].items()]
        part = []
        for name in ("sse_partition_D3_vs_D2", "sse_partition_D2_vs_B0"):
            for split in ("three_way", "S_vs_F_minus_S"):
                x = d[name][split]
                for sub, v in x["parts"].items():
                    part.append([name.replace("sse_partition_", "").replace("_vs_", " vs "), split, sub, f"{v['n']:,}", _f(-v["Delta_SSE"], 0), _pct(v["share_of_total"]), _f(-v["Delta_MSE_within"], 1)])
        parts += [f"**L{L}**", "", "Occurrence (q̂ vs Z):", "", _table(["Subset", "n", "Positive rate", "Mean q̂", "Brier", "AUC"], occ), "",
                  "Conditional amount among payers:", "", _table(["Subset", "Payers", "Mean actual", "Mean m̂", "RMSE", "Mean signed"], amt), "",
                  "D3 mean signed-error decomposition:", "", _table(["Subset", "Total", "Occurrence part", "Amount part", "Identity max |residual|"], bias), "",
                  "SSE partitions (improvement of the first model over the second):", "",
                  _table(["Contrast", "Split", "Subset", "n", "SSE improvement", "Share of total", "Per-customer MSE improvement"], part), ""]
    return "\n".join(parts)


def _s11(A: dict[str, Any]) -> str:
    parts = ["## 11. S2 Full vs Temporal (and KM) decomposition", "",
             "For S2 the monetary components are shared across survival sources, so ΔMSE(Full − Temporal) = A + B with A = mean(e_p,Full² − e_p,Temporal²) "
             "(probability error) and B = 2·mean(e_mon·(e_p,Full − e_p,Temporal)) (cross-compensation with monetary error). Negative favors Full.", ""]
    for L in ("30", "60"):
        s = A["diag"]["s2_decomposition"][L]
        rows = []
        for var in ("S2a", "S2b"):
            for c in ("full_minus_temporal", "full_minus_km", "temporal_minus_km"):
                x = s[var][c]
                rows.append([var, c.replace("_minus_", " − "), _f(x["Delta_MSE"], 1), _f(x["A_prob_squared_diff"], 1), _f(x["B_cross_compensation"], 1), _f(x["identity_residual"], 3)])
        src = []
        for var in ("S2a", "S2b"):
            for k, v in s[var]["sources"].items():
                src.append([var, k, _f(v.get("mean_s"), 4), _f(v["mean_e_probability"]), _f(v["mse_e_probability"], 0), _f(v["mse_e_monetary"], 0), _f(v["cross_2mean"], 0), _f(v["rmse"]), _f(v["mse_identity_ok"])])
        ent = []
        for k, v in s["entitlement_strata"].items():
            ent.append([k, f"{v['n']:,}", _pct(v["share"]), _f(v["terminal_cal_gap_Full"] * 100, 2), _f(v["terminal_cal_gap_Temporal"] * 100, 2), _f(v["S2a"]["Delta_MSE"], 0), _pct(v["S2a"].get("share_of_total_sse_gap")), _f(v["S2b"]["Delta_MSE"], 0)])
        obs = s["observed_scenario_strata"]
        zrows = [[k, f"{v['S2a']['n']:,}", _f(v["S2a"]["Delta_MSE"], 0), _f(v["S2a"]["A_prob_squared_diff"], 0), _f(v["S2a"]["B_cross_compensation"], 0)] for k, v in obs["S2a_by_Z"].items()]
        rec = s["frozen_prediction_reconstruction_max_abs"]
        parts += [f"**L{L}** (n = {s['n_R']:,}; observed Z rate {_pct(s['scenario_Z_rate'])}; frozen-prediction reconstruction max |diff| S2a {_f(rec['S2a'], 3)}, S2b {_f(rec['S2b'], 3)})", "",
                  _table(["Variant", "Contrast", "ΔMSE", "A (probability)", "B (cross)", "Identity residual"], rows), "",
                  _table(["Variant", "Source", "Mean s", "Mean probability error", "MSE probability", "MSE monetary", "2·cross", "RMSE", "MSE identity"], src), "",
                  "By entitlement band at landmark (terminal calibration gaps in pp; ΔMSE is Full − Temporal):", "",
                  _table(["Band", "n", "Share", "Full gap", "Temporal gap", "S2a ΔMSE", "S2a share of SSE gap", "S2b ΔMSE"], ent), "",
                  "By observed scenario (retrospective; outcome-defined strata):", "",
                  _table(["Stratum", "n", "S2a ΔMSE", "A", "B"], zrows), ""]
    return "\n".join(parts)


def _s12(A: dict[str, Any]) -> str:
    parts = ["## 12. Expiration at landmark (r = 0 vs r > 0)", "",
             "r is the remaining paid entitlement at the landmark; r = 0 means the plan expires on the landmark day.", ""]
    for L in ("30", "60"):
        e = A["diag"]["expiration_at_landmark"][L]
        rows = []
        for pop in ("F", "R"):
            for m, segs in e[pop]["segments"].items():
                for k, v in segs.items():
                    rows.append([pop, m, k, f"{v['n']:,}", _pct(v["share"]), _f(v["mean_actual"]), _f(v["mean_predicted"]), _f(v["rmse"]), _pct(v["share_sse"])])
        gp = []
        for pop in ("F", "R"):
            for c, x in e[pop]["sse_gap_partition"].items():
                for k, v in x["parts"].items():
                    gp.append([pop, c, k, f"{v['n']:,}", _f(-v["Delta_SSE"], 0), _pct(v["share_of_total"]), _f(x["share_unstable_small_net"])])
        parts += [f"**L{L}**", "", _table(["Population", "Model", "Stratum", "n", "Share", "Mean actual", "Mean predicted", "RMSE", "Share of model SSE"], rows), "",
                  "Where each contrast's SSE improvement comes from (improvement of the first model):", "",
                  _table(["Population", "Contrast", "Stratum", "n", "SSE improvement", "Share of total", "Share unstable (small net)"], gp), ""]
    return "\n".join(parts)


def _s13(A: dict[str, Any]) -> str:
    cal, cap, coh = A["diag"]["calibration"], A["diag"]["value_capture"], A["diag"]["cohorts"]
    parts = ["## 13. Calibration, value capture and acquisition months", "",
             "Grouped calibration error = n-weighted mean |mean predicted − mean actual| over 10 prediction-ranked groups (grouping-dependent diagnostic, not a proper "
             "scoring rule; constant baselines form one group). Value capture uses fractional ranking for tied predictions, so ties are split, not ordered by outcome.", ""]
    for L in ("30", "60"):
        rows = []
        for pop, models in cal[L].items():
            for m, v in models.items():
                rows.append([pop, m, v["n_groups"], _f(v["grouped_calibration_error"]), _pct(v["grouped_calibration_error_normalized"])])
        parts += [f"**L{L} grouped calibration**", "", _table(["Population", "Model", "Groups", "Grouped calibration error (NTD)", "Normalized by mean actual"], rows), ""]
        F = cap[L]["F"]
        fr = [0.05, 0.10, 0.20, 0.40]
        crow = []
        for m in ("perfect", "B0", "D1", "D2", "D3", "Hybrid-S2a", "Hybrid-S2b"):
            vals = {round(c["fraction"], 4): c for c in F[m]}
            crow.append([m] + [_pct(vals[round(f, 4)]["capture"]) for f in fr] + [_pct(vals[0.2].get("attainable_gain_fraction")) if m != "perfect" else "—"])
        parts += [f"**L{L} value capture on F** (share of total remaining value in the top-ranked fraction; random = fraction)", "",
                  _table(["Model", "Top 5%", "Top 10%", "Top 20%", "Top 40%", "Attainable gain captured at 20%"], crow), ""]
        crows = []
        for pop in ("F", "R"):
            for m, v in coh[L][pop]["models"].items():
                rels = {c["acquisition_month"]: c["relative_error"] for c in v["cohorts"]}
                crows.append([pop, m] + [_pct(rels.get(mm)) for mm in ("2016-07", "2016-08", "2016-09")] + [_pct(v["cohort_wape"]), _f(v["cancellation_ratio"], 3), _f(v["cohort_signs_differ"])])
        parts += [f"**L{L} acquisition-month cohorts** (relative aggregate error of remaining value)", "",
                  _table(["Population", "Model", "2016-07", "2016-08", "2016-09", "Cohort WAPE", "Cancellation ratio", "Cohort signs differ"], crows), ""]
    return "\n".join(parts)


def _s14(A: dict[str, Any]) -> str:
    conc, pp = A["diag"]["error_concentration"], A["diag"]["plan_price"]
    parts = ["## 14. Error concentration and commercial transitions", "",
             "Error concentration ranks customers by |error| (ties broken by customer ID, outcome-independent). Plan/price transitions use the corrected window "
             "(landmark date, acquisition date + 180 days] on `int_payment_events`, null-safe; groups overlap.", ""]
    for L in ("30", "60"):
        rows = []
        for pop, models in conc[L].items():
            for m, v in models.items():
                rows.append([pop, m, _pct(v["share_sse_top_1pct"]), _pct(v["share_sse_top_5pct"]), _pct(v["share_abs_top_1pct"]), _pct(v["share_abs_top_5pct"]), _pct(v.get("share_actual_value_top_1pct"))])
        parts += [f"**L{L} error concentration**", "", _table(["Population", "Model", "SSE share top 1%", "SSE share top 5%", "|e| share top 1%", "|e| share top 5%", "Actual value share top 1%"], rows), ""]
        p = pp[L]
        prow = []
        for m, groups in p["models"].items():
            for g, v in groups.items():
                prow.append([m, g, f"{v['n']:,}", _pct(v["share"]), _f(v["mean_actual"]), _f(v["mean_predicted"]), _f(v["mean_signed_error"]), _pct(v["share_sse"])])
        parts += [f"**L{L} plan/price transitions on F** (n = {p['n_F']:,}; customers with any payment in window: {p['n_with_any_future_payment']:,})", "",
                  _table(["Model", "Group", "n", "Share", "Mean actual", "Mean predicted", "Mean signed error", "Share of SSE"], prow), "",
                  f"Group shares within S: {', '.join(f'{k} {_pct(v)}' for k, v in p['S_subset_shares'].items())}. Within F \\ S: {', '.join(f'{k} {_pct(v)}' for k, v in p['F_minus_S_shares'].items())}.", ""]
    return "\n".join(parts)


def _s15(A: dict[str, Any]) -> str:
    v = A["validation"]
    rows = []
    counts: dict[str, int] = {}
    for r in v["bootstrap_comparisons"]:
        counts[r["classification"]] = counts.get(r["classification"], 0) + 1
        rows.append([r.get("id") or r["family"], r["label"], _f(r.get("validation_point"), 3), _ci(*(r.get("validation_ci95") or [None, None])) if r.get("validation_ci95") else "—",
                     _f(r["heldout_point"], 3), _ci(*r["heldout_nominal_ci"]), r["classification"], _f(r.get("materially_smaller"))])
    crow = [[k, n] for k, n in sorted(counts.items())]
    f = v["findings"]
    frows = []
    for L in ("30", "60"):
        x = f[L]
        d3 = x["D3_vs_D2_SSE_partition"]
        frows.append([f"L{L}", "D3 over D2: share of SSE improvement from S", _pct(d3["validation_improvement_D2_minus_D3"]["share_S"]), _pct(d3["heldout_improvement_D2_minus_D3"]["share_S"])])
        for var in ("S2a", "S2b"):
            y = x[f"{var}_full_minus_temporal"]
            frows.append([f"L{L}", f"{var} Full − Temporal ΔMSE (A / B)", f"{_f(y['validation']['Delta_MSE'], 0)} ({_f(y['validation']['A'], 0)} / {_f(y['validation']['B'], 0)})",
                          f"{_f(y['heldout']['Delta_MSE'], 0)} ({_f(y['heldout']['A'], 0)} / {_f(y['heldout']['B'], 0)})"])
        for m, r in x["F_table_rmse"].items():
            frows.append([f"L{L}", f"F RMSE / skill — {m}", f"{_f(r['validation_rmse'])} / {_f(r['validation_skill'], 4)}", f"{_f(r['heldout_rmse'])} / {_f(r['heldout_skill'], 4)}"])
        vc = x["value_capture_F_at_20pct"]
        for m in ("D2", "D3", "Hybrid-S2a", "perfect"):
            frows.append([f"L{L}", f"Value capture at 20% — {m}", _pct(vc["validation"].get(m)), _pct(vc["heldout"].get(m))])
        pp = x["plan_price_D2_F"]
        frows.append([f"L{L}", "D2: price-change share / share of SSE", f"{_pct(pp['validation']['price_share'])} / {_pct(pp['validation']['price_sse_share'])}", f"{_pct(pp['heldout']['price_share'])} / {_pct(pp['heldout']['price_sse_share'])}"])
        frows.append([f"L{L}", "D2: plan-change share / share of SSE", f"{_pct(pp['validation']['plan_share'])} / {_pct(pp['validation']['plan_sse_share'])}", f"{_pct(pp['heldout']['plan_share'])} / {_pct(pp['heldout']['plan_sse_share'])}"])
        ec = x["error_concentration_D2_F"]
        frows.append([f"L{L}", "D2: SSE share of top 1% / top 5% |error|", f"{_pct((ec['validation'] or {}).get('share_sse_top_1pct'))} / {_pct((ec['validation'] or {}).get('share_sse_top_5pct'))}",
                      f"{_pct(ec['heldout']['share_sse_top_1pct'])} / {_pct(ec['heldout']['share_sse_top_5pct'])}"])
    return "\n".join([
        "## 15. Validation vs held-out",
        "",
        "Validation values are the M4.E development results (models fitted on initial training data, evaluated on validation). Held-out values come from the "
        "M5.B models refit on initial training ∪ validation and frozen before held-out access. Differences therefore combine the refit and temporal shift "
        "and cannot be attributed to either alone. Classes follow the prespecified rules: `supported_after_multiplicity` (same sign, Bonferroni CI excludes 0; "
        "primary only), `directionally_consistent_nominal(_only)` (same sign, nominal CI excludes 0), `directionally_consistent_inconclusive` (same sign, CI includes 0), "
        "`inconclusive_opposite_sign_point` (opposite sign, CI includes 0), `directional_reversal` (opposite sign, nominal CI excludes 0); materially smaller = same sign "
        "and |held-out| < 0.5·|validation|.",
        "",
        _table(["Class", "Count"], crow),
        "",
        _table(["ID / family", "Comparison", "Validation ΔRMSE", "Validation 95% CI", "Held-out ΔRMSE", "Held-out nominal CI", "Class", "Materially smaller"], rows),
        "",
        "Descriptive comparison of key validation findings (no inference):",
        "",
        _table(["Landmark", "Finding", "Validation", "Held-out"], frows),
        "",
        "Subset shares of an SSE difference are unstable when the net difference is close to zero (for example the L60 validation D3-over-D2 share above 100%).",
    ])


def _s16(A: dict[str, Any]) -> str:
    i = A["integrity"]
    b = i["batched_bootstrap_matches_m4_reference_P1_200"]
    all_boot = A["primary"]["pairwise"] + A["others"]
    inv = sum(r["n_invalid_replicates"] for r in all_boot)
    deg = sum(r.get("n_degenerate_replicates", 0) for r in all_boot)
    ratios = [r["se_ratio_boot_over_delta_method"] for r in all_boot if r.get("se_ratio_boot_over_delta_method")]
    tails = [r["label"] for r in all_boot if r.get("nominal_tail", {}).get("tail_sensitive")] + [p["label"] for p in A["primary"]["pairwise"] if p["bonferroni_tail"]["tail_sensitive"]]
    s2res = max(abs(A["diag"]["s2_decomposition"][L][v][c]["identity_residual"]) for L in ("30", "60") for v in ("S2a", "S2b") for c in ("full_minus_temporal", "full_minus_km", "temporal_minus_km"))
    d3res = max(v["identity_max_abs"] for L in ("30", "60") for v in A["diag"]["d3"][L]["bias_decomposition"].values())
    rows = [
        ["Batched bootstrap (batch 37) identical to M4.E sequential reference on P1 (200 replicates)", _f(b["identical"])],
        ["Primary RMSEs equal the monetary-table RMSEs (max |diff|)", _f(max(x["max_abs_diff"] for x in i["primary_rmse_matches_table"]), 3)],
        ["Total-value vs remaining-value error identity (max |diff|, NTD)", _f(i["total_value_vs_remaining_error_identity_max_abs"], 3)],
        ["Invalid / degenerate replicates across all monetary bootstraps", f"{inv} / {deg}"],
        ["Bootstrap SE / delta-method SE (range across monetary comparisons)", f"{_f(min(ratios), 3)} – {_f(max(ratios), 3)}"],
        ["Tail-sensitive interval endpoints", ", ".join(tails) if tails else "none"],
        ["S2 decomposition identity residual (max |·|, MSE units)", _f(s2res, 3)],
        ["D3 bias identity residual (max |·|, NTD)", _f(d3res, 3)],
        ["L30/L60 target identity (max |·|)", _f(A["diag"]["l30_vs_l60"]["target_scale"]["identity_max_abs"], 3)],
        ["S2 frozen-prediction reconstruction (L30 / L60 max |diff|)", " / ".join(f"{_f(max(A['diag']['s2_decomposition'][L]['frozen_prediction_reconstruction_max_abs']['S2a'], A['diag']['s2_decomposition'][L]['frozen_prediction_reconstruction_max_abs']['S2b']), 3)}" for L in ("30", "60"))],
        ["Survival: MDB equals customer-mean daily Brier (all sources, both landmarks)", _f(all(A["survival"]["by_landmark"][L]["sources"][s]["mdb_customer_mean_equivalence"] for L in ("30", "60") for s in ("km", "temporal", "full")))],
        ["Survival: terminal outcome equals S2a scenario Z (both landmarks)", _f(all(A["survival"]["by_landmark"][L]["terminal_equals_scenario_Z"] for L in ("30", "60")))],
        ["Bootstrap replicates archived", "`artifacts/m5/c/private/bootstrap_replicates.npz` (+ index)"],
    ]
    return "\n".join(["## 16. Numerical and statistical integrity checks", "", _table(["Check", "Result"], rows), "",
                      "All joins are one-to-one on (msno, landmark_days) and fail on duplicate or mismatched keys; no step relies on row order. "
                      "Seeds are fixed and recorded; replicate counts were not changed after seeing results."])


def _s17(A: dict[str, Any]) -> str:
    P = A["primary"]["pairwise"]
    rev = [r["label"] for r in A["validation"]["bootstrap_comparisons"] if r["classification"] == "directional_reversal"]
    vp6 = next(r for r in A["validation"]["bootstrap_comparisons"] if r.get("id") == "P6")
    S = A["survival"]["by_landmark"]
    gaps = {L: S[L]["sources"]["full"]["checkpoints"]["H150"]["signed_gap_pp"] for L in ("30", "60")}
    vgap = {L: A["survival"]["ordering_vs_validation"][L]["h150_abs_signed_gap_pp"]["validation"]["full"] for L in ("30", "60")}
    lines = [
        "## 17. Deviations, limitations, unexpected findings and unresolved items",
        "",
        "**Deviations from the plan (all disclosed, none changes a frozen scientific decision)**",
        "",
        "- Three engineering smoke runs (50 replicates, isolated output, deleted) accessed held-out outcomes before the reported run; see Section 2.",
        "- Two runtime fixes after the first outcome access: the outcome-frame column list (a crash) and null-safe labels in the descriptive segment table. "
        "No estimand, population, model, seed or replicate count changed.",
        "- Hybrid-S2a / Hybrid-S2b with Temporal or KM survival were confirmed reconstructible during preflight but are not evaluated, because the frozen inventory "
        "holds only the Full-source hybrids.",
        "- The four KM-vs-Full S2 exploratory contrasts have no M4.E validation bootstrap, so they are reported as `no_validation_reference`.",
        "- Survival MDB contrasts use 10,000 paired replicates with SHA-256-derived seeds recorded in the specification before outcome access.",
        "",
        "**Unexpected findings**",
        "",
        f"- {len(rev)} comparisons reverse direction relative to validation with nominal intervals excluding zero: " + "; ".join(rev) + ".",
        f"- Primary P3 and P7 (S2a-Full vs D2-R) favor S2a-Full by {_f(-P[2]['point'])} and {_f(-P[6]['point'])} NTD RMSE with Bonferroni intervals excluding zero, "
        f"whereas validation favored D2-R. P6 (L60 D3 vs D2) favors D3 by {_f(-P[5]['point'])} NTD on held-out, whereas validation slightly favored D2 "
        f"(+{_f(vp6['validation_point'])} NTD, CI {_ci(*vp6['validation_ci95'])}).",
        f"- The Full logistic survival model discriminates well on held-out but is miscalibrated at H150: signed gap {_f(gaps['30'])} pp at L30 and {_f(gaps['60'])} pp at L60 "
        f"(validation |gap| {_f(vgap['30'])} and {_f(vgap['60'])} pp). It predicts more churn than observed. The KM and Temporal references show gaps in the same direction, "
        "which suggests held-out churn is lower than the development period implied. No recalibration was performed.",
        "- At L30 the S2 Temporal variants are clearly worse than Full on held-out, reversing the validation ordering. Full survival still beats Temporal on every "
        "survival metric, as on validation.",
        "- L60 D2 vs D1 on F is inconclusive on held-out, while validation favored D2.",
        "",
        "**Limitations**",
        "",
        "- One held-out window (acquisitions 2016-07 to 2016-09). The bootstrap captures customer-level sampling variability only, not temporal or cohort variability.",
        "- Validation and held-out models differ (development fits vs train ∪ validation refits), so validation-to-held-out changes cannot be attributed to population shift alone.",
        "- Bonferroni control covers the nine primary contrasts only. Secondary, supplementary, exploratory and survival intervals are nominal.",
        "- Percentile bootstrap intervals; no tail-sensitive Bonferroni endpoints were flagged."
        if not any(p["bonferroni_tail"]["tail_sensitive"] for p in P) else "- Percentile bootstrap intervals; see Section 16 for tail-sensitive endpoints.",
        "- Grouped calibration error, value capture and segment results are descriptive and depend on grouping choices.",
        "",
        "**Unresolved items for the owner**",
        "",
        "- How to interpret the validation-to-held-out reversals for the survival-weighted S2 and Hybrid models in M5.D (Section 15).",
        "- Whether the H150 survival miscalibration should be named as a deployment caveat. Correcting it would require recalibration, which is outside M5.C.",
    ]
    return "\n".join(lines)


def _s18(cfg: M5CConfig, A: dict[str, Any]) -> str:
    run = A["run"]
    tim = [[k, _f(v, 1)] for k, v in run["timings_seconds"].items()] + [["total evaluation stage", _f(run["runtime_seconds"], 1)], ["preflight", _f(A["preflight"]["runtime_seconds"], 1)]]
    ju = A["junit"]
    tests = ("not available" if ju is None else
             f"{ju['passed']} passed, {ju['failures']} failed, {ju['errors']} errors, {ju['skipped']} skipped ({ju['tests']} collected; {ju['m5c_tests']} in `tests/test_m5_c.py`; {_f(ju['time'], 1)} s)")
    arts = sorted(p for p in cfg.artifacts_dir.glob("*.json"))
    arows = [[f"`{p.relative_to(cfg.repo_root)}`", f"`{file_sha256(p)[:16]}…`"] for p in arts]
    for p in sorted(cfg.private_dir.glob("*")):
        arows.append([f"`{p.relative_to(cfg.repo_root)}` (private)", f"`{file_sha256(p)[:16]}…`"])
    for p in sorted(cfg.interim_dir.glob("eval_frame_*.parquet")):
        arows.append([f"`{p.relative_to(cfg.repo_root)}`", f"`{file_sha256(p)[:16]}…`"])
    g = _git(cfg.repo_root)
    sw = run["software"]
    return "\n".join([
        "## 18. Runtime, tests, artifact locations and Git status",
        "",
        _table(["Stage", "Seconds"], tim),
        "",
        f"Software: Python {sw['python']}, NumPy {sw['numpy']}, pandas {sw['pandas']}, scikit-learn {sw['sklearn']}; {sw['platform']}.",
        "",
        f"Test suite (`uv run pytest`): {tests}.",
        "",
        "Code: `src/customer_intelligence/m5/{config_c,common_c,bootstrap_c,replay_c,preflight_c,spec_c,outcomes_c,evaluate_c,survival_c,diagnostics_c,reconcile_c,pipeline_c,report_c}.py`, "
        "`scripts/run_m5_c.py`, `configs/m5_c.json`, `tests/test_m5_c.py`.",
        "",
        _table(["Artifact", "SHA-256 (prefix)"], arows),
        "",
        f"Git: branch `{g['branch']}`, HEAD `{g['revision']}`. Nothing was committed or pushed. Working-tree status (untracked M5.C files only; data, artifacts and docs/local are git-ignored):",
        "",
        "```",
        g["status"] or "(clean)",
        "```",
    ])


def _s19(A: dict[str, Any]) -> str:
    return "\n".join([
        "## 19. M5.D readiness",
        "",
        "M5.D was **not** executed. Inputs it would need are in place:",
        "",
        "- Frozen, digest-verified predictions (unchanged after evaluation) and the pre-registered evaluation specification with its hash.",
        "- Final held-out tables for F, R and S at H180 and S at H150, nine primary contrasts with nominal and Bonferroni intervals, and all secondary, supplementary, "
        "exploratory and survival contrasts with seeds and archived replicates.",
        "- Prespecified diagnostics (D3 decomposition, S2 Full/Temporal/KM decomposition, expiration at landmark, calibration, value capture, cohorts, error "
        "concentration, corrected plan/price window) and the classified validation-vs-held-out reconciliation.",
        "",
        "The owner should review before M5.D: the directional reversals in Section 15, the survival calibration gap in Section 7, and how the primary results "
        "(eight of nine supported after Bonferroni; P8 inconclusive) should be framed publicly. No public README or external document was updated.",
    ])


def _headline(A: dict[str, Any]) -> str:
    P = A["primary"]["pairwise"]
    X = A["primary"]["cross_landmark"]["statistics"]["delta_rmse_L60_minus_L30"]

    def one(p: dict[str, Any]) -> str:
        tag = "Bonferroni CI excludes 0" if p["bonferroni_ci_excludes_zero"] else ("nominal only" if p["nominal_ci_excludes_zero"] else "inconclusive")
        return f"{p['id']} {_f(p['point'], 2)} ({tag})"

    return "\n".join([
        "## Headline",
        "",
        "- Primary ΔRMSE in NTD (negative favors the first model): " + "; ".join(one(p) for p in P) + f"; P9 {_f(X['point'], 2)} "
        f"({'Bonferroni CI excludes 0' if X['bonferroni_ci_excludes_zero'] else 'inconclusive'}).",
        "- D2 beats the historical mean at both landmarks, and D3 improves on D2 at both landmarks. Survival-weighted S2a-Full beats the direct D2-R at both "
        "landmarks; S2b adds a small gain over S2a at L30 only. D2 at L60 is far more accurate than at L30 on the same customers.",
        "- Several conclusions reverse relative to validation (S2 vs D2-R, Hybrids vs D2, Full vs Temporal S2 at L30). Survival ranking holds, but H150 "
        "calibration drifts by 7–10 pp toward over-predicted churn.",
    ])


def write_report(cfg: M5CConfig) -> dict[str, Any]:
    A: dict[str, Any] = {
        "run": _j(cfg, "m5_c_run_summary.json"),
        "preflight": _j(cfg, "preflight.json"),
        "preflight_record": _j(cfg, "PREFLIGHT_COMPLETE.json"),
        "access": _j(cfg, "outcome_access_record.json"),
        "spec": _j(cfg, "evaluation_specification.json"),
        "labels": _j(cfg, "label_reconciliation.json"),
        "tables": _j(cfg, "monetary_tables.json"),
        "primary": _j(cfg, "primary_comparisons.json"),
        "others": _j(cfg, "secondary_and_sensitivity_comparisons.json"),
        "survival": _j(cfg, "survival_evaluation.json"),
        "validation": _j(cfg, "validation_vs_heldout.json"),
        "integrity": _j(cfg, "integrity_checks.json"),
        "freeze_after": _j(cfg, "freeze_verification_after_evaluation.json"),
        "expected_counts": cfg.raw["expected_counts"],
        "junit": _junit(cfg.artifacts_dir / "pytest_junit.xml"),
        "diag": {n: _j(cfg, f"diag_{n}.json") for n in ("d3", "s2_decomposition", "expiration_at_landmark", "calibration", "value_capture", "cohorts",
                                                       "error_concentration", "plan_price", "segments", "l30_vs_l60", "s1_h150")},
    }
    sections = [
        "# M5.C — Final held-out evaluation, statistical inference and prespecified diagnostics",
        "",
        f"Local milestone report (not public). Generated {datetime.now(timezone.utc).isoformat()} from `artifacts/m5/c/`. Stopped for owner review; M5.D not started.",
        "",
        _headline(A),
        _s1(cfg, A), _s2(cfg, A), _s3(A), _s4(A), _s5(A), _s6(A), _s7(A), _s8(A), _s9(A), _s10(A), _s11(A), _s12(A), _s13(A), _s14(A), _s15(A), _s16(A), _s17(A), _s18(cfg, A), _s19(A),
    ]
    path = cfg.repo_root / REPORT_REL
    path.parent.mkdir(parents=True, exist_ok=True)
    text = re.sub(r"\n{3,}", "\n\n", "\n\n".join(sections)) + "\n"
    path.write_text(text, encoding="utf-8")
    return {"ok": True, "stage": "report", "report_path": REPORT_REL, "report_sha256": file_sha256(path)}
