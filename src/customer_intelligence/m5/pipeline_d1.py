"""M5.D1 orchestration: POST HOC / EXPLORATORY diagnostics on accepted M5.C frames.

Reads frozen predictions, M5.C evaluation frames and existing M4 validation predictions only.
Never refits, recalibrates, bootstraps or writes outside ``artifacts/m5/d1``.
"""

from __future__ import annotations

import json
import platform
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from customer_intelligence.m0.config import find_repo_root
from customer_intelligence.m5 import calibration_d1 as cal
from customer_intelligence.m5 import heterogeneity_d1 as het
from customer_intelligence.m5 import transitions_d1 as tr
from customer_intelligence.m5.common_c import write_json
from customer_intelligence.m5.config_c import M5CConfig, load_m5_c_config
from customer_intelligence.m5.freeze_b import verify_prediction_freeze
from customer_intelligence.m5.outcomes_c import assert_preflight_gate, plan_price_flags
from customer_intelligence.m5.preflight_b import _git_state
from customer_intelligence.m5.preflight_c import file_hash_snapshot
from customer_intelligence.m5.protocol import file_sha256

LANDMARKS = (30, 60)

# Validation-to-held-out reversals grouped by shared prediction components (not independent findings).
REVERSAL_CLUSTERS = [
    ("Temporal-vs", "C2_temporal_weighted_S2_sensitivity"),
    ("S1-Full vs S1-Temporal", "C3_S1_survival_source_H150"),
    ("S1-Full vs B0-150", "C4_S1_vs_H150_baseline"),
    ("D2-R vs D2-on-R", "C5_R_trained_vs_F_trained_direct_comparator"),
    ("D3 vs D2", "C6_D3_vs_D2"),
    ("vs D2-R", "C1_full_weighted_S2_vs_direct_comparator"),
    ("Hybrid-S2", "C1_full_weighted_S2_vs_direct_comparator"),
]


@dataclass(frozen=True)
class D1Config:
    repo_root: Path
    raw: dict[str, Any]

    def path(self, key: str) -> Path:
        return self.repo_root / self.raw["paths"][key]

    @property
    def out(self) -> Path:
        return self.path("artifacts_dir")

    @property
    def tol(self) -> dict[str, float]:
        return {k: float(v) for k, v in self.raw["tolerances"].items()}


def load_d1_config(repo_root: Path | None = None, config_path: Path | None = None) -> D1Config:
    root = repo_root or find_repo_root(Path.cwd())
    return D1Config(repo_root=root, raw=json.loads((config_path or root / "configs/m5_d1.json").read_text()))


def _rmse(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.sqrt(np.mean((p - y) ** 2)))


def snapshot(d1: D1Config, cfg_c: M5CConfig) -> dict[str, str]:
    """SHA-256 of every frozen M5.B file, every M5.C artifact/frame and the read-only M3/M4 inputs."""
    repo = d1.repo_root
    snap = dict(file_hash_snapshot(cfg_c))
    paths = [p for p in sorted(d1.path("m5_c_artifacts").rglob("*")) if p.is_file()]
    paths += [p for p in sorted(d1.path("m5_c_frames_dir").glob("*.parquet"))]
    paths += [repo / "configs/m5_c.json", d1.path("m3a_survival_customers"), d1.path("m3_corrected_primary"), d1.path("m4e_expire_detail"), d1.path("m4f_plan_price")]
    paths += [d1.path("m3_corrected_interim") / f"val_predictions_summary_L{L}_{s}.parquet" for L in LANDMARKS for s in ("full", "temporal")]
    paths += [d1.path("m3a_artifacts") / f"km_daily_L{L}.json" for L in LANDMARKS]
    paths += [repo / v.format(L=L) for v in d1.raw["validation_predictions"].values() for L in LANDMARKS]
    for p in paths:
        snap[str(p.relative_to(repo))] = file_sha256(p)
    return snap


def verify_state(d1: D1Config, cfg_c: M5CConfig) -> dict[str, Any]:
    exp = d1.raw["expected_digests"]
    man = file_sha256(d1.path("m5_b_manifest"))
    spec = file_sha256(d1.path("m5_c_eval_spec"))
    fz = verify_prediction_freeze(d1.repo_root)
    return {
        "checked_at_utc": datetime.now(timezone.utc).isoformat(),
        "m5_b_manifest_sha256": man,
        "m5_b_manifest_matches_expected": man == exp["m5_b_manifest"],
        "m5_c_eval_spec_sha256": spec,
        "m5_c_eval_spec_matches_expected": spec == exp["m5_c_eval_spec"],
        "verify_prediction_freeze_ok": bool(fz.get("ok")),
        "verify_prediction_freeze_issues": fz.get("issues", []),
    }


def load_frames(d1: D1Config) -> dict[int, dict[str, pd.DataFrame]]:
    out: dict[int, dict[str, pd.DataFrame]] = {}
    for L in LANDMARKS:
        out[L] = {}
        for pop in ("F", "R", "S"):
            X = pd.read_parquet(d1.path("m5_c_frames_dir") / f"eval_frame_L{L}_{pop}.parquet")
            X["msno"] = X["msno"].astype(str)
            if X["msno"].duplicated().any():
                raise RuntimeError(f"duplicate keys in L{L} {pop} frame")
            out[L][pop] = X
    return out


def reconcile_contrasts(contrasts: dict[str, Any], table: dict[str, Any], comps: list[dict[str, Any]], L: int, pop: str, d3_three_way: dict[str, Any] | None) -> dict[str, Any]:
    rows = {r["model"]: r for r in table["rows"]}
    n = table["n"]
    out: dict[str, Any] = {}
    for label, c in contrasts.items():
        a, b = label.split(" vs ")
        expected = n * (rows[a]["mse"] - rows[b]["mse"])
        got = c["Delta_SSE_A_minus_B_total"]
        cell = {"vs_monetary_tables_abs_diff": abs(got - expected), "vs_monetary_tables_rel_diff": abs(got - expected) / abs(expected) if expected else None,
                "additivity_residual": c["additivity_residual"], "matched_m5c_comparisons": []}
        for comp in comps:
            if int(comp["landmark"]) != L or comp["population"] != pop or comp.get("horizon", "H180") != "H180":
                continue
            sign = 1 if (comp["model_a"], comp["model_b"]) == (a, b) else (-1 if (comp["model_a"], comp["model_b"]) == (b, a) else 0)
            if sign:
                e = sign * n * (comp["mse_a"] - comp["mse_b"])
                cell["matched_m5c_comparisons"].append({"id_or_label": comp.get("id", comp["label"]), "abs_diff": abs(got - e), "rel_diff": abs(got - e) / abs(e) if e else None,
                                                        "m5c_delta_rmse_point_A_minus_B": sign * comp["point"]})
        out[label] = cell
    if d3_three_way is not None and "D3 vs D2" in contrasts:
        parts = contrasts["D3 vs D2"]["parts"]
        out["D3 vs D2"]["vs_diag_d3_three_way_max_abs_diff"] = max(abs(parts[k]["Delta_SSE_A_minus_B"] - d3_three_way["parts"][k]["Delta_SSE"]) for k in parts)
    return out


def heterogeneity_block(frames: dict[int, dict[str, pd.DataFrame]], d1: D1Config, tables: dict[str, Any], comps: list[dict[str, Any]], diag_d3: dict[str, Any] | None,
                        any_change: dict[int, np.ndarray] | None, *, validation: bool) -> dict[str, Any]:
    cfg = d1.raw
    tol = d1.tol
    out: dict[str, Any] = {"label": het.LABEL, "sse_convention": het.SSE_CONVENTION, "landmarks": {}}
    for L in LANDMARKS:
        F, R = frames[L]["F"], frames[L]["R"]
        cell: dict[str, Any] = {
            "segment_tables": {"F": het.model_segment_tables(F, "F", cfg["models"]["F"]), "R": het.model_segment_tables(R, "R", cfg["models"]["R"])},
            "contrasts": {"F": het.contrasts_by_segment(F, "F", cfg["contrasts"]["F"]), "R": het.contrasts_by_segment(R, "R", cfg["contrasts"]["R"])},
        }
        y = F["y"].to_numpy(float)
        cell["overlap_D3_vs_HybridS2a_relative_to_D2"] = het.improvement_overlap(
            y, F["pred::D2"].to_numpy(float), F["pred::D3"].to_numpy(float), F["pred::Hybrid-S2a"].to_numpy(float), het.segment_masks(F, "F"),
            tie_atol=tol["tie_atol_squared_error"], names=("D3", "Hybrid-S2a"))
        if not validation:
            cell["reconciliation"] = {
                "F": reconcile_contrasts(cell["contrasts"]["F"], tables[str(L)]["F_H180"], comps, L, "F", diag_d3[str(L)]["sse_partition_D3_vs_D2"]["three_way"]),
                "R": reconcile_contrasts(cell["contrasts"]["R"], tables[str(L)]["R_H180"], comps, L, "R", None),
                "segment_table_totals_vs_monetary_tables_max_abs": {
                    pop: max(abs(cell["segment_tables"][pop][m]["total"][k] - {r["model"]: r for r in tables[str(L)][f"{pop}_H180"]["rows"]}[m][k2])
                             for m in cfg["models"][pop] for k, k2 in (("rmse", "rmse"), ("mae", "mae"), ("mean_signed_error", "mean_signed_error")))
                    for pop in ("F", "R")
                },
            }
            cell["hybrid_structure"] = het.hybrid_structure(F, R)
            cell["profile"] = het.segment_profile(F, any_change[L] if any_change else None)
            cell["R_minus_S_by_plan_duration_class"] = het.within_r_minus_s_by_plan_class(F, [["D3", "D2"], ["Hybrid-S2a", "D2"]])
        else:
            cell["reconciliation"] = {}
            for pop in ("F", "R"):
                X = frames[L][pop]
                yy = X["y"].to_numpy(float)
                cell["reconciliation"][pop] = {}
                for label, c in cell["contrasts"][pop].items():
                    a, b = label.split(" vs ")
                    d = _rmse(yy, X[f"pred::{a}"].to_numpy(float)) - _rmse(yy, X[f"pred::{b}"].to_numpy(float))
                    match = [{"label": v["label"], "abs_diff": abs(d - s * v["validation_point"])} for v in comps
                             for s, lab in ((1, f"L{L}: {a} vs {b} on {pop}"), (-1, f"L{L}: {b} vs {a} on {pop}")) if v["label"] == lab and v.get("validation_point") is not None]
                    cell["reconciliation"][pop][label] = {"delta_rmse_point_A_minus_B": d, "matched_m4_validation_points": match, "additivity_residual": c["additivity_residual"]}
        out["landmarks"][str(L)] = cell
    return out


def owner_checks(hetero: dict[str, Any], trans: dict[str, Any], surv: dict[str, Any], approx: dict[str, float]) -> dict[str, Any]:
    def h(L: int, pair: str) -> dict[str, Any]:
        return hetero["landmarks"][str(L)]["contrasts"]["F"][pair]["parts"]["R_minus_S"]

    rows = {
        "L60_R_minus_S_share_of_F": h(60, "D3 vs D2")["share_of_population"],
        "L60_R_minus_S_share_of_D3_vs_D2_improvement": h(60, "D3 vs D2")["signed_share_of_total_improvement"],
        "L60_R_minus_S_share_of_HybridS2a_vs_D2_improvement": h(60, "Hybrid-S2a vs D2")["signed_share_of_total_improvement"],
        "L30_D2_any_transition_share_of_aggregate_signed_error": trans["landmarks"]["30"]["exclusive"]["D2"]["groups"]["any_plan_or_price_change"]["signed_share_of_aggregate_bias"],
        "L60_D2_any_transition_share_of_aggregate_signed_error": trans["landmarks"]["60"]["exclusive"]["D2"]["groups"]["any_plan_or_price_change"]["signed_share_of_aggregate_bias"],
        "Full_r_1_7_share_of_H150_gap_L30": surv["heldout"]["30"]["entitlement_band"]["Full"]["groups"]["r_1_7"]["signed_share_of_gap"],
        "Full_r_1_7_share_of_H150_gap_L60": surv["heldout"]["60"]["entitlement_band"]["Full"]["groups"]["r_1_7"]["signed_share_of_gap"],
    }
    return {
        "label": het.LABEL,
        "checks": {k: {"owner_approximation": approx[k], "full_precision": v, "abs_diff": abs(v - approx[k]), "consistent_at_reported_rounding": abs(v - approx[k]) < 0.01} for k, v in rows.items()},
        "context": {
            "L30_R_minus_S_share_of_F": h(30, "D3 vs D2")["share_of_population"],
            "L30_R_minus_S_share_of_D3_vs_D2_improvement": h(30, "D3 vs D2")["signed_share_of_total_improvement"],
            "L30_R_minus_S_share_of_HybridS2a_vs_D2_improvement": h(30, "Hybrid-S2a vs D2")["signed_share_of_total_improvement"],
            "L60_R_minus_S_share_of_HybridS2b_vs_D2_improvement": h(60, "Hybrid-S2b vs D2")["signed_share_of_total_improvement"],
        },
    }


def survival_block(d1: D1Config, frames: dict[int, dict[str, pd.DataFrame]], vframes: dict[int, dict[str, pd.DataFrame]], flags: dict[int, pd.DataFrame],
                   vflags: dict[int, pd.DataFrame], surv_eval: dict[str, Any], diag_s2: dict[str, Any]) -> dict[str, Any]:
    cfg = d1.raw
    srcs = list(cfg["survival_sources"])
    bands = list(cfg["entitlement_bands"])
    ur = d1.tol["unstable_share_ratio"]
    m3 = {L: {r["model"]: r for r in rows} for L, rows in json.loads(d1.path("m3_corrected_primary").read_text()).items()}
    m3_key = {"Full": "logistic_full", "Temporal": "logistic_temporal", "KM": "km"}
    m4e = json.loads(d1.path("m4e_expire_detail").read_text())
    out: dict[str, Any] = {"label": het.LABEL, "gap_convention": "mean(p - Z) in percentage points; negative = more predicted churn than observed", "heldout": {}, "validation": {},
                           "change_validation_to_heldout": {}, "checks": {}}
    for L in LANDMARKS:
        R = frames[L]["R"]
        p, chk = cal.heldout_survival(R, d1.path("m5_b_survival_dir"), L, srcs)
        z = R["scenario_Z"].to_numpy(float)
        r = pd.to_numeric(R["remaining_entitlement_days"], errors="coerce").to_numpy(float)
        months = R["acq_month"].to_numpy()
        rf = R[["msno"]].merge(flags[L][["msno", "plan_chg", "price_chg"]], on="msno", how="left", validate="one_to_one")
        anyc = (rf["plan_chg"].astype(bool) | rf["price_chg"].astype(bool)).to_numpy()
        groupings = {
            "entitlement_band": cal.band_masks(r, bands),
            "acquisition_month": {m: months == m for m in cfg["acquisition_months_heldout"]},
            "structured_segment": het.segment_masks(R, "R"),
            "subsequent_commercial_transition": {"any_plan_or_price_change": anyc, "no_plan_or_price_change": ~anyc},
        }
        out["heldout"][str(L)] = cal.decompositions(p, z, groupings, unstable_ratio=ur)
        ref = surv_eval[str(L)]["sources"]
        chk["aggregate_gap_vs_m5c_survival_evaluation_abs_diff_pp"] = {s: abs(out["heldout"][str(L)]["entitlement_band"][s]["gap_pp"] - ref[s.lower()]["checkpoints"]["H150"]["signed_gap_pp"]) for s in srcs}
        hb = out["heldout"][str(L)]["entitlement_band"]
        st = diag_s2[str(L)]["entitlement_strata"]
        chk["band_vs_m5c_s2_entitlement_strata"] = {
            b: {"n_match": hb["Full"]["groups"][b]["n"] == st[b]["n"],
                "Full_gap_abs_diff_pp": abs(hb["Full"]["groups"][b]["signed_gap_pp"] - 100 * st[b]["terminal_cal_gap_Full"]),
                "Temporal_gap_abs_diff_pp": abs(hb["Temporal"]["groups"][b]["signed_gap_pp"] - 100 * st[b]["terminal_cal_gap_Temporal"])}
            for b in bands if b in st
        }

        x, vchk = cal.validation_survival(vframes[L]["R"], d1.path("m3a_survival_customers"), d1.path("m3_corrected_interim"), d1.path("m3a_artifacts"), L)
        vp = {s: x[f"p::{s}"].to_numpy(float) for s in srcs}
        vz = x["Z"].to_numpy(float)
        vr = pd.to_numeric(x["remaining_entitlement_days"], errors="coerce").to_numpy(float)
        vm = x["acq_month"].to_numpy()
        vf = x[["msno"]].merge(vflags[L][["msno", "plan_chg", "price_chg"]], on="msno", how="left", validate="one_to_one")
        vany = (vf["plan_chg"].astype(bool) | vf["price_chg"].astype(bool)).to_numpy()
        vgroups = {
            "entitlement_band": cal.band_masks(vr, bands),
            "acquisition_month": {m: vm == m for m in sorted(set(vm))},
            "structured_segment": het.segment_masks(x, "R"),
            "subsequent_commercial_transition": {"any_plan_or_price_change": vany, "no_plan_or_price_change": ~vany},
        }
        out["validation"][str(L)] = cal.decompositions(vp, vz, vgroups, unstable_ratio=ur)
        vb = out["validation"][str(L)]["entitlement_band"]
        vchk["aggregate_gap_vs_m3_corrected_primary_abs_diff_pp"] = {s: abs(vb[s]["gap_pp"] - m3[str(L)][m3_key[s]]["h150_signed_gap_pp"]) for s in srcs}
        vchk["band_vs_m4e_expire_detail"] = {
            b: {"n_match": vb["Full"]["groups"][b]["n"] == m4e[str(L)]["strata"][b]["n"],
                "Full_gap_abs_diff_pp": abs(vb["Full"]["groups"][b]["signed_gap_pp"] - 100 * m4e[str(L)]["strata"][b]["terminal_cal_gap_Full"]),
                "Temporal_gap_abs_diff_pp": abs(vb["Temporal"]["groups"][b]["signed_gap_pp"] - 100 * m4e[str(L)]["strata"][b]["terminal_cal_gap_Temporal"])}
            for b in bands if b in m4e[str(L)]["strata"]
        }
        out["checks"][str(L)] = {"heldout": chk, "validation": vchk}
        out["change_validation_to_heldout"][str(L)] = {
            grp: {s: {ref_: cal.change_decomposition(out["validation"][str(L)][grp][s], out["heldout"][str(L)][grp][s], reference=ref_) for ref_ in cal.REFERENCES} for s in srcs}
            for grp in ("entitlement_band", "structured_segment")
        }
    return out


def _cluster(label: str) -> str:
    for pat, name in REVERSAL_CLUSTERS:
        if pat in label:
            return name
    return "C0_unclustered"


def reconciliation_block(frames: dict[int, dict[str, pd.DataFrame]], vframes: dict[int, dict[str, pd.DataFrame]], vh: dict[str, Any], primary: list[dict[str, Any]],
                         secondary: list[dict[str, Any]], hetero: dict[str, Any], vhetero: dict[str, Any], trans: dict[str, Any], vtrans: dict[str, Any],
                         surv: dict[str, Any]) -> dict[str, Any]:
    vh_by = {c["label"]: c for c in vh["bootstrap_comparisons"]}
    m5c_by = {c["label"]: c for c in primary + secondary}
    out: dict[str, Any] = {"label": het.LABEL, "note": "No formal test of validation-vs-held-out effect-size differences; new contrasts are descriptive points only.",
                           "named_comparisons": {}, "comparator_ladder_R": {}, "reversal_clusters": {}, "loss_differential_correlations": {}, "changes": {}}
    for L in LANDMARKS:
        F, R = frames[L]["F"], frames[L]["R"]
        vF, vR = vframes[L]["F"], vframes[L]["R"]

        def pt(X: pd.DataFrame, a: str, b: str) -> float:
            y = X["y"].to_numpy(float)
            return _rmse(y, X[f"pred::{a}"].to_numpy(float)) - _rmse(y, X[f"pred::{b}"].to_numpy(float))

        def registered(label: str) -> dict[str, Any]:
            v, h = vh_by.get(label, {}), m5c_by.get(label, {})
            return {"family": h.get("family"), "validation_point": v.get("validation_point"), "validation_ci95": v.get("validation_ci95"),
                    "heldout_point": h.get("point"), "heldout_nominal_ci": [h.get("nominal_ci_low"), h.get("nominal_ci_high")],
                    "heldout_bonferroni_ci": [h.get("bonferroni_ci_low"), h.get("bonferroni_ci_high")] if h.get("bonferroni_ci_low") is not None else None,
                    "classification": v.get("classification")}

        hf = hetero["landmarks"][str(L)]["contrasts"]
        named = {
            "S2a-Full vs D2-R on R": registered(f"L{L}: S2a-Full vs D2-R on R"),
            "S2a-Full vs D2-on-R on R (descriptive)": {"validation_point": pt(vR, "S2a-Full", "D2-on-R"), "heldout_point": pt(R, "S2a-Full", "D2-on-R"),
                                                        "heldout_sse_improvement": hf["R"]["S2a-Full vs D2-on-R"]["sse_improvement_total"],
                                                        "equals_HybridS2a_vs_D2_sse_on_F_abs_diff": abs(hf["R"]["S2a-Full vs D2-on-R"]["Delta_SSE_A_minus_B_total"] - hf["F"]["Hybrid-S2a vs D2"]["Delta_SSE_A_minus_B_total"])},
            "Hybrid-S2a vs D2 on F": registered(f"L{L}: Hybrid-S2a vs D2 on F"),
            "Hybrid-S2a vs D3 on F (descriptive)": {"validation_point": pt(vF, "Hybrid-S2a", "D3"), "heldout_point": pt(F, "Hybrid-S2a", "D3")},
            "D2 vs D1 on F": registered(f"L{L}: D2 vs D1 on F"),
            "D2-R vs D2-on-R on R": registered(f"L{L}: D2-R vs D2-on-R on R"),
            "D3 vs D2 on F": registered(f"L{L}: D3 vs D2 on F"),
        }
        out["named_comparisons"][str(L)] = named
        ladder = {}
        for m in ("B0-R", "D2-R", "D2-on-R", "D3-on-R", "S2a-Full", "S2b-Full"):
            ladder[m] = {"validation_rmse": _rmse(vR["y"].to_numpy(float), vR[f"pred::{m}"].to_numpy(float)), "heldout_rmse": _rmse(R["y"].to_numpy(float), R[f"pred::{m}"].to_numpy(float))}
        for k in ("validation_rmse", "heldout_rmse"):
            for i, m in enumerate(sorted(ladder, key=lambda q: ladder[q][k])):
                ladder[m][k.replace("rmse", "rank")] = i + 1
        out["comparator_ladder_R"][str(L)] = ladder
        y = R["y"].to_numpy(float)
        sq = {m: (R[f"pred::{m}"].to_numpy(float) - y) ** 2 for m in ("D2-R", "D2-on-R", "S2a-Full", "S2b-Full", "S2a-Temporal", "S2b-Temporal")}
        diffs = {"S2a-Full vs D2-R": sq["S2a-Full"] - sq["D2-R"], "S2b-Full vs D2-R": sq["S2b-Full"] - sq["D2-R"],
                 "Hybrid-S2a vs D2 (R part)": sq["S2a-Full"] - sq["D2-on-R"], "Hybrid-S2b vs D2 (R part)": sq["S2b-Full"] - sq["D2-on-R"],
                 "D2-R vs D2-on-R": sq["D2-R"] - sq["D2-on-R"], "S2a-Temporal vs S2a-Full": sq["S2a-Temporal"] - sq["S2a-Full"],
                 "S2a-Temporal vs D2-R": sq["S2a-Temporal"] - sq["D2-R"]}
        names = list(diffs)
        mat = np.corrcoef(np.vstack([diffs[k] for k in names]))
        out["loss_differential_correlations"][str(L)] = {"population": "R (held-out)", "statistic": "Pearson correlation of per-customer squared-error differences (A minus B)",
                                                         "matrix": {a: {b: float(mat[i, j]) for j, b in enumerate(names)} for i, a in enumerate(names)}}

        def comp_share(blk: dict[str, Any]) -> dict[str, Any]:
            t = blk["segment_tables"]["F"]["D2"]
            return {s: {"share": t[s]["share"], "mean_actual": t[s]["mean_actual"], "zero_actual_prevalence": t[s]["zero_actual_prevalence"]} for s in ("S", "R_minus_S", "F_minus_R")}

        vt, ht = vhetero["landmarks"][str(L)]["segment_tables"]["F"]["D2"]["total"], hetero["landmarks"][str(L)]["segment_tables"]["F"]["D2"]["total"]
        sb = surv["validation"][str(L)]["entitlement_band"]["Full"], surv["heldout"][str(L)]["entitlement_band"]["Full"]
        out["changes"][str(L)] = {
            "composition_F_segments": {"validation": comp_share(vhetero["landmarks"][str(L)]), "heldout": comp_share(hetero["landmarks"][str(L)])},
            "target_F": {"validation": {k: vt[k] for k in ("n", "mean_actual", "zero_actual_prevalence")} | {"var_actual": float(np.var(vF["y"].to_numpy(float)))},
                         "heldout": {k: ht[k] for k in ("n", "mean_actual", "zero_actual_prevalence")} | {"var_actual": float(np.var(F["y"].to_numpy(float)))}},
            "observed_churn_R_by_H150": {"validation": 1 - sb[0]["observed_survival"], "heldout": 1 - sb[1]["observed_survival"]},
            "entitlement_band_shares_R": {b: {"validation": sb[0]["groups"][b]["share"], "heldout": sb[1]["groups"][b]["share"]} for b in sb[1]["groups"]},
            "full_H150_gap_pp": {"validation": sb[0]["gap_pp"], "heldout": sb[1]["gap_pp"]},
            "any_transition_share_F": {"validation": vtrans["landmarks"][str(L)]["exclusive"]["D2"]["groups"]["any_plan_or_price_change"]["share"],
                                       "heldout": trans["landmarks"][str(L)]["exclusive"]["D2"]["groups"]["any_plan_or_price_change"]["share"]},
            "D2_any_transition_signed_share": {"validation": vtrans["landmarks"][str(L)]["exclusive"]["D2"]["groups"]["any_plan_or_price_change"]["signed_share_of_aggregate_bias"],
                                               "heldout": trans["landmarks"][str(L)]["exclusive"]["D2"]["groups"]["any_plan_or_price_change"]["signed_share_of_aggregate_bias"]},
            "mean_signed_error": {m: {"validation": vhetero["landmarks"][str(L)]["segment_tables"][pop][m]["total"]["mean_signed_error"],
                                      "heldout": hetero["landmarks"][str(L)]["segment_tables"][pop][m]["total"]["mean_signed_error"]}
                                  for pop, ms in (("F", ("B0", "D2", "D3", "Hybrid-S2a")), ("R", ("D2-R", "D2-on-R", "S2a-Full"))) for m in ms},
            "error_concentration_D2_F": vh["findings"][str(L)]["error_concentration_D2_F"],
            "S2a_full_minus_temporal_A_B": vh["findings"][str(L)]["S2a_full_minus_temporal"],
            "S2b_full_minus_temporal_A_B": vh["findings"][str(L)]["S2b_full_minus_temporal"],
        }
    rev = [c for c in vh["bootstrap_comparisons"] if c["classification"] == "directional_reversal"]
    clusters: dict[str, list[str]] = {}
    for c in rev:
        clusters.setdefault(_cluster(c["label"]), []).append(c["label"])
    out["reversal_clusters"] = {"n_reversals": len(rev), "n_clusters": len(clusters), "clusters": clusters,
                                "rule": "reversals sharing the same survival-weighted or comparator prediction components are one finding, not independent discoveries"}
    return out


def run_m5_d1(d1: D1Config) -> dict[str, Any]:
    t0 = time.perf_counter()
    cfg_c = load_m5_c_config(repo_root=d1.repo_root)
    out_dir = d1.out
    out_dir.mkdir(parents=True, exist_ok=True)
    timings: dict[str, float] = {}

    print("m5.d1: verifying freeze/spec and snapshotting authoritative files", flush=True)
    before = verify_state(d1, cfg_c)
    if not (before["m5_b_manifest_matches_expected"] and before["m5_c_eval_spec_matches_expected"] and before["verify_prediction_freeze_ok"]):
        write_json(out_dir / "d1_freeze_verification.json", {"before": before, "ok": False})
        raise RuntimeError(f"M5.D1 refused: freeze/spec verification failed {before}")
    gate = assert_preflight_gate(cfg_c)
    snap_before = snapshot(d1, cfg_c)
    access = {"label": het.LABEL, "purpose": "M5.D1 post hoc / exploratory diagnostics on accepted M5.C frames",
              "accessed_at_utc": datetime.now(timezone.utc).isoformat(), "m5c_preflight_recorded_at_utc": gate["recorded_at_utc"],
              "sources": ["data/interim/m5/c/eval_frame_L{30,60}_{F,R,S}.parquet (held-out outcomes already evaluated in M5.C)",
                          "main_intermediate.int_payment_events via m5.outcomes_c.plan_price_flags (held-out and validation transition flags)",
                          "existing M4 validation predictions and M3.A development survival labels"],
              "m5c_outcome_access_record_modified": False}
    write_json(out_dir / "d1_outcome_access_record.json", access)

    t = time.perf_counter()
    frames = load_frames(d1)
    art_c = d1.path("m5_c_artifacts")
    tables = json.loads((art_c / "monetary_tables.json").read_text())
    pc = json.loads((art_c / "primary_comparisons.json").read_text())
    primary = pc["pairwise"]
    secondary = json.loads((art_c / "secondary_and_sensitivity_comparisons.json").read_text())
    diag_d3 = json.loads((art_c / "diag_d3.json").read_text())
    diag_pp = json.loads((art_c / "diag_plan_price.json").read_text())
    surv_eval = json.loads((art_c / "survival_evaluation.json").read_text())["by_landmark"]
    vh = json.loads((art_c / "validation_vs_heldout.json").read_text())
    timings["load"] = time.perf_counter() - t

    print("m5.d1: commercial-transition flags (corrected window)", flush=True)
    t = time.perf_counter()
    flags = {L: plan_price_flags(cfg_c, frames[L]["F"], L) for L in LANDMARKS}
    Ff = {L: tr.attach_flags(frames[L]["F"], flags[L]) for L in LANDMARKS}
    vframes = {L: dict(zip(("F", "R"), het.load_validation_frames(d1.repo_root, d1.raw["validation_predictions"], L))) for L in LANDMARKS}
    vrows = tr.validation_landmark_rows(cfg_c, d1.raw["paths"]["m1c_landmarks_glob"], {L: vframes[L]["F"]["msno"].tolist() for L in LANDMARKS})
    vflags = tr.validation_flags(cfg_c, vrows)
    vFf = {L: tr.attach_flags(vframes[L]["F"], vflags[L]) for L in LANDMARKS}
    timings["transition_flags"] = time.perf_counter() - t

    print("m5.d1: monetary heterogeneity", flush=True)
    t = time.perf_counter()
    any_change = {L: (Ff[L]["plan_chg"] | Ff[L]["price_chg"]).to_numpy() for L in LANDMARKS}
    hetero = heterogeneity_block(frames, d1, tables, primary + secondary, diag_d3, any_change, validation=False)
    vhetero = heterogeneity_block(vframes, d1, tables, vh["bootstrap_comparisons"], None, None, validation=True)
    timings["heterogeneity"] = time.perf_counter() - t

    print("m5.d1: transitions and aggregate bias", flush=True)
    t = time.perf_counter()
    ur = d1.tol["unstable_share_ratio"]
    trans = {"label": het.LABEL, "landmarks": {str(L): tr.transitions_analysis(Ff[L], d1.raw["transition_models"], d1.raw["transition_contrasts"], unstable_ratio=ur) for L in LANDMARKS}}
    vtrans = {"label": het.LABEL, "landmarks": {str(L): tr.transitions_analysis(vFf[L], d1.raw["transition_models"], d1.raw["transition_contrasts"], unstable_ratio=ur) for L in LANDMARKS}}
    m4f = json.loads(d1.path("m4f_plan_price").read_text())["old_vs_new"]
    for L in LANDMARKS:
        cell = trans["landmarks"][str(L)]
        ref = diag_pp[str(L)]["models"]["D2"]
        cell["reproduces_m5c_diag_plan_price"] = {
            g: {"n_match": cell[k]["D2"]["groups"][g]["n"] == ref[g]["n"], "mean_signed_error_abs_diff": abs(cell[k]["D2"]["groups"][g]["mean_signed_error"] - ref[g]["mean_signed_error"])}
            for k, gs in (("exclusive", ("any_plan_or_price_change", "no_plan_or_price_change")), ("overlapping", ("subsequent_plan_change", "subsequent_price_change", "transition_to_longer_plan")))
            for g in gs
        }
        vcell = vtrans["landmarks"][str(L)]
        corr = m4f[str(L)]["corrected"]
        vo = vcell["overlapping"]["D2"]["groups"]
        vcell["reproduces_m4f_corrected_counts"] = {
            "price_n": [vo["subsequent_price_change"]["n"], corr["price_n"]], "plan_n": [vo["subsequent_plan_change"]["n"], corr["plan_n"]],
            "longer_n": [vo["transition_to_longer_plan"]["n"], corr["longer_n"]],
            "all_match": vo["subsequent_price_change"]["n"] == corr["price_n"] and vo["subsequent_plan_change"]["n"] == corr["plan_n"] and vo["transition_to_longer_plan"]["n"] == corr["longer_n"],
        }
    timings["transitions"] = time.perf_counter() - t

    print("m5.d1: survival calibration decomposition", flush=True)
    t = time.perf_counter()
    surv = survival_block(d1, frames, vframes, flags, vflags, surv_eval, json.loads((art_c / "diag_s2_decomposition.json").read_text()))
    timings["survival"] = time.perf_counter() - t

    checks = owner_checks(hetero, trans, surv, d1.raw["owner_approximations"])
    recon = reconciliation_block(frames, vframes, vh, primary, secondary, hetero, vhetero, trans, vtrans, surv)

    shas = {
        "d1_heterogeneity.json": write_json(out_dir / "d1_heterogeneity.json", {"heldout": hetero, "validation": vhetero}),
        "d1_transitions.json": write_json(out_dir / "d1_transitions.json", {"heldout": trans, "validation": vtrans}),
        "d1_survival_calibration.json": write_json(out_dir / "d1_survival_calibration.json", surv),
        "d1_reconciliation.json": write_json(out_dir / "d1_reconciliation.json", recon),
        "d1_owner_checks.json": write_json(out_dir / "d1_owner_checks.json", checks),
    }

    print("m5.d1: re-verifying freeze/spec and authoritative file hashes", flush=True)
    after = verify_state(d1, cfg_c)
    snap_after = snapshot(d1, cfg_c)
    changed = sorted(k for k in set(snap_before) | set(snap_after) if snap_before.get(k) != snap_after.get(k))
    fz = {
        "label": het.LABEL, "before": before, "after": after, "n_files_snapshotted": len(snap_after),
        "all_authoritative_files_unchanged": not changed, "changed": changed, "snapshot_after": snap_after,
        "ok": bool(not changed and after["m5_b_manifest_matches_expected"] and after["m5_c_eval_spec_matches_expected"] and after["verify_prediction_freeze_ok"]),
    }
    shas["d1_freeze_verification.json"] = write_json(out_dir / "d1_freeze_verification.json", fz)
    summary = {
        "ok": fz["ok"], "milestone": "M5.D1", "label": het.LABEL, "artifacts_sha256": shas,
        "freeze": {k: fz[k] for k in ("all_authoritative_files_unchanged", "n_files_snapshotted", "changed")} | {"before": before, "after": after},
        "timings_seconds": timings, "runtime_seconds": time.perf_counter() - t0,
        "software": {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__, "platform": platform.platform()},
        "git": _git_state(d1.repo_root), "completed_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    write_json(out_dir / "d1_run_summary.json", summary)
    print(f"m5.d1: done in {summary['runtime_seconds']:.1f}s; authoritative files unchanged={fz['all_authoritative_files_unchanged']}", flush=True)
    return summary
