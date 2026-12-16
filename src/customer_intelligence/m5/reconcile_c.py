"""Validation (M4.E) vs held-out (M5.C) reconciliation under prespecified rules."""

from __future__ import annotations

import json
from typing import Any

from customer_intelligence.m5.config_c import M5CConfig


def classify(val_point: float, ho: dict[str, Any], *, ratio: float, has_bonferroni: bool) -> dict[str, Any]:
    hp = ho["point"]
    same = (val_point > 0 and hp > 0) or (val_point < 0 and hp < 0)
    nom_ex = bool(ho["nominal_ci_excludes_zero"])
    bon_ex = bool(ho.get("bonferroni_ci_excludes_zero")) if has_bonferroni else None
    if same and has_bonferroni and bon_ex:
        cls = "supported_after_multiplicity"
    elif same and nom_ex:
        cls = "directionally_consistent_nominal_only" if has_bonferroni else "directionally_consistent_nominal"
    elif same:
        cls = "directionally_consistent_inconclusive"
    elif nom_ex:
        cls = "directional_reversal"
    else:
        cls = "inconclusive_opposite_sign_point"
    smaller = bool(same and abs(hp) < ratio * abs(val_point))
    return {
        "classification": cls,
        "direction_agrees": bool(same),
        "materially_smaller": smaller,
        "magnitude_ratio_heldout_over_validation": hp / val_point if val_point else None,
        "magnitude_change": hp - val_point,
    }


def _load(cfg: M5CConfig, rel: str) -> Any:
    return json.loads((cfg.repo_root / rel).read_text())


def reconcile_bootstraps(cfg: M5CConfig, primary: list[dict[str, Any]], cross: dict[str, Any], others: list[dict[str, Any]]) -> list[dict[str, Any]]:
    ratio = float(cfg.raw["validation_reconciliation"]["materially_smaller_ratio"])
    val: dict[str, dict[str, Any]] = {}
    for rel in ("artifacts/m4/e/bootstrap_primary.json", "artifacts/m4/e/bootstrap_secondary.json", "artifacts/m4/e/bootstrap_exploratory.json", "artifacts/m4/e/targeted_review/h150_secondary_bootstrap.json"):
        for row in _load(cfg, rel):
            val.setdefault(row["label"], row)
    cl = _load(cfg, "artifacts/m4/e/cross_landmark_d2.json")
    rows = []
    for p in primary:
        v = val[p["label"]]
        rows.append({
            "id": p["id"], "label": p["label"], "family": "primary",
            "validation_point": v["delta_rmse_point"], "validation_ci95": [v["ci95_low"], v["ci95_high"]], "validation_n": v["n"], "validation_n_boot": v["n_boot"],
            "heldout_point": p["point"], "heldout_nominal_ci": [p["nominal_ci_low"], p["nominal_ci_high"]],
            "heldout_bonferroni_ci": [p["bonferroni_ci_low"], p["bonferroni_ci_high"]], "heldout_n": p["n"],
            **classify(v["delta_rmse_point"], p, ratio=ratio, has_bonferroni=True),
        })
    d = cross["statistics"]["delta_rmse_L60_minus_L30"]
    rows.append({
        "id": "P9", "label": cross["label"], "family": "primary",
        "validation_point": cl["delta_rmse_L60_minus_L30"]["point"], "validation_ci95": [cl["delta_rmse_L60_minus_L30"]["ci95_low"], cl["delta_rmse_L60_minus_L30"]["ci95_high"]],
        "validation_n": cl["n"], "validation_n_boot": cl["n_boot"],
        "heldout_point": d["point"], "heldout_nominal_ci": [d["nominal_ci_low"], d["nominal_ci_high"]],
        "heldout_bonferroni_ci": [d["bonferroni_ci_low"], d["bonferroni_ci_high"]], "heldout_n": cross["n"],
        **classify(cl["delta_rmse_L60_minus_L30"]["point"], d, ratio=ratio, has_bonferroni=True),
    })
    for k in ("mse_reduction", "skill_change"):
        s = cross["statistics"][k]
        rows.append({
            "id": f"P9.{k}", "label": f"{cross['label']} — {k}", "family": "primary_companion",
            "validation_point": cl[k]["point"], "validation_ci95": [cl[k]["ci95_low"], cl[k]["ci95_high"]],
            "heldout_point": s["point"], "heldout_nominal_ci": [s["nominal_ci_low"], s["nominal_ci_high"]],
            **classify(cl[k]["point"], s, ratio=ratio, has_bonferroni=False),
        })
    for o in others:
        lbl = o.get("m4e_label")
        if not lbl or lbl not in val:
            rows.append({"label": o["label"], "family": o["family"], "validation_point": None, "heldout_point": o["point"],
                         "heldout_nominal_ci": [o["nominal_ci_low"], o["nominal_ci_high"]], "classification": "no_validation_reference"})
            continue
        v = val[lbl]
        vlo = v.get("ci95_low", v.get("bootstrap_ci95_low"))
        vhi = v.get("ci95_high", v.get("bootstrap_ci95_high"))
        rows.append({
            "label": o["label"], "family": o["family"], "validation_label": lbl,
            "validation_point": v["delta_rmse_point"], "validation_ci95": [vlo, vhi], "validation_n": v.get("n"),
            "heldout_point": o["point"], "heldout_nominal_ci": [o["nominal_ci_low"], o["nominal_ci_high"]], "heldout_n": o["n"],
            **classify(v["delta_rmse_point"], o, ratio=ratio, has_bonferroni=False),
        })
    return rows


def reconcile_findings(cfg: M5CConfig, *, tables: dict[str, Any], d3: dict[str, Any], s2: dict[str, Any], capture: dict[str, Any], plan: dict[str, Any], conc: dict[str, Any]) -> dict[str, Any]:
    """Descriptive comparison of key validation findings (no inference)."""
    out: dict[str, Any] = {}
    c2 = _load(cfg, "artifacts/m4/d1/c2_interpretation_corrections.json")
    ftv = _load(cfg, "artifacts/m4/e/targeted_review/full_vs_temporal_complete.json")
    vc = _load(cfg, "artifacts/m4/e/targeted_review/value_capture_complete.json")
    pp = _load(cfg, "artifacts/m4/f/error_concentration_plan_price_corrected.json")
    ec = _load(cfg, "artifacts/m4/e/error_concentration.json")
    for L in ("30", "60"):
        cell: dict[str, Any] = {}
        v = c2[L]["comparisons"]["D2_vs_D3"]
        h = d3[L]["sse_partition_D3_vs_D2"]["S_vs_F_minus_S"]
        cell["D3_vs_D2_SSE_partition"] = {
            "validation_improvement_D2_minus_D3": {"S": v["S"]["Delta_SSE"], "F_minus_S": v["F_minus_S"]["Delta_SSE"], "total": v["Delta_SSE_F"], "share_S": v["share_S"]},
            "heldout_improvement_D2_minus_D3": {"S": -h["parts"]["S"]["Delta_SSE"], "F_minus_S": -h["parts"]["F_minus_S"]["Delta_SSE"], "total": -h["Delta_SSE_total"], "share_S": h["parts"]["S"]["share_of_total"]},
        }
        for var in ("S2a", "S2b"):
            vv = ftv[L][var]["full_minus_temporal"]
            hh = s2[L][var]["full_minus_temporal"]
            cell[f"{var}_full_minus_temporal"] = {
                "validation": {"Delta_MSE": vv.get("mse_diff"), "A": vv.get("prob_squared_term", vv.get("A_prob_squared_diff")), "B": vv.get("cross_compensation_term", vv.get("B_cross_compensation"))},
                "heldout": {"Delta_MSE": hh["Delta_MSE"], "A": hh["A_prob_squared_diff"], "B": hh["B_cross_compensation"]},
                "sign_agrees": (vv.get("mse_diff") > 0) == (hh["Delta_MSE"] > 0),
            }
        cap_h = {m: next(c for c in capture[L]["F"][m] if abs(c["fraction"] - 0.2) < 1e-12)["capture"] for m in ("B0", "D1", "D2", "D3", "Hybrid-S2a", "Hybrid-S2b")}
        cap_h["perfect"] = next(c for c in capture[L]["F"]["perfect"] if abs(c["fraction"] - 0.2) < 1e-12)["capture"]
        cap_v = {m: vc[L]["F"][m]["capture"] for m in ("B0", "D1", "D2", "D3", "Hybrid-S2a", "Hybrid-S2b", "perfect") if m in vc[L]["F"]}
        cell["value_capture_F_at_20pct"] = {"validation": cap_v, "heldout": cap_h}
        corr = pp["old_vs_new"][L]["corrected"]
        hp = plan[L]["models"]["D2"]
        cell["plan_price_D2_F"] = {
            "validation": {"price_share": corr["price_share"], "price_sse_share": corr["price_sse"], "plan_share": corr["plan_share"], "plan_sse_share": corr["plan_sse"], "longer_share": corr["longer_share"], "longer_sse_share": corr["longer_sse"]},
            "heldout": {"price_share": hp["subsequent_price_change"]["share"], "price_sse_share": hp["subsequent_price_change"]["share_sse"],
                        "plan_share": hp["subsequent_plan_change"]["share"], "plan_sse_share": hp["subsequent_plan_change"]["share_sse"],
                        "longer_share": hp["transition_to_longer_plan"]["share"], "longer_sse_share": hp["transition_to_longer_plan"]["share_sse"]},
        }
        cell["error_concentration_D2_F"] = {"validation": ec[L].get("D2"), "heldout": conc[L]["F"]["D2"]}
        val_tab = {row["model_id"]: row for row in _load(cfg, "artifacts/m4/e/table_F_H180.json") if row["landmark_days"] == int(L)}
        cell["F_table_rmse"] = {
            m: {"validation_rmse": val_tab[m]["rmse"] if m in val_tab else None,
                "heldout_rmse": next(r["rmse"] for r in tables[L]["F_H180"]["rows"] if r["model"] == m),
                "validation_skill": val_tab[m].get("mse_skill") if m in val_tab else None,
                "heldout_skill": next(r["mse_skill"] for r in tables[L]["F_H180"]["rows"] if r["model"] == m)}
            for m in ("B0", "D1", "D2", "D3", "Hybrid-S2a", "Hybrid-S2b")
        }
        out[L] = cell
    return out
