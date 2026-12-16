"""M5.D1 POST HOC / EXPLORATORY: H150 terminal survival calibration-gap decomposition.

Gap convention (M5.C): mean(p - Z), p = predicted S(H150), Z = 1[survived beyond H150];
negative = model predicts more churn than observed. No model is recalibrated.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from customer_intelligence.m4.renewal import residual_max_day
from customer_intelligence.m4.scenarios import assign_binary_Z
from customer_intelligence.m4.survival_join import load_km_survival
from customer_intelligence.m5.diagnostics_c import _bands
from customer_intelligence.m5.heterogeneity_d1 import LABEL, check_partition

REFERENCES = ("symmetric", "validation_reference", "heldout_reference")


def band_masks(r: np.ndarray, bands: list[str]) -> dict[str, np.ndarray]:
    lab = _bands(np.asarray(r, float))
    unknown = sorted(set(lab) - set(bands))
    if unknown:
        raise RuntimeError(f"rows outside the mutually exclusive entitlement bands: {unknown}")
    out = {b: lab == b for b in bands}
    check_partition(out, len(r))
    return out


def gap_decomposition(p: np.ndarray, z: np.ndarray, groups: dict[str, np.ndarray], *, unstable_ratio: float = 0.1) -> dict[str, Any]:
    """mean(p - Z) = sum_g n_g/n * mean(p - Z | g) over a disjoint exhaustive partition."""
    check_partition(groups, len(p))
    n = len(p)
    total = float(np.mean(p - z))
    rows = {}
    for g, m in groups.items():
        k = int(m.sum())
        if not k:
            rows[g] = {"n": 0, "share": 0.0, "contribution_pp": 0.0, "signed_share_of_gap": 0.0}
            continue
        gap = float(np.mean(p[m] - z[m]))
        contrib = k / n * gap
        rows[g] = {
            "n": k,
            "share": k / n,
            "mean_predicted_survival": float(p[m].mean()),
            "observed_survival": float(z[m].mean()),
            "observed_churn_rate": float(1 - z[m].mean()),
            "signed_gap_pp": gap * 100,
            "contribution_pp": contrib * 100,
            "signed_share_of_gap": contrib / total if total else None,
        }
    parts = [r["contribution_pp"] for r in rows.values()]
    abs_parts = sum(abs(v) for v in parts)
    return {
        "n": n,
        "mean_predicted_survival": float(p.mean()),
        "observed_survival": float(z.mean()),
        "gap_pp": total * 100,
        "groups": rows,
        "additivity_residual_pp": sum(parts) - total * 100,
        "signed_shares_stable": bool(abs(total * 100) >= unstable_ratio * abs_parts and all(np.sign(v) == np.sign(total) for v in parts if v != 0)),
    }


def change_decomposition(val: dict[str, Any], ho: dict[str, Any], *, reference: str = "symmetric") -> dict[str, Any]:
    """Descriptive two-factor split of gap_HO - gap_VAL into composition and within-group parts.

    symmetric (Das Gupta midpoint): comp_g = dw_g * mean(gap_g); within_g = dgap_g * mean(w_g).
    validation_reference: comp_g = dw_g * gap_VAL,g; within_g = w_HO,g * dgap_g.
    heldout_reference:    comp_g = dw_g * gap_HO,g;  within_g = w_VAL,g * dgap_g.
    Within is further split exactly into predicted-survival and observed-survival changes.
    """
    if reference not in REFERENCES:
        raise ValueError(reference)
    if list(val["groups"]) != list(ho["groups"]):
        raise RuntimeError("group sets differ between validation and held-out")
    rows = {}
    for g in val["groups"]:
        v, h = val["groups"][g], ho["groups"][g]
        wv, wh = v["share"], h["share"]
        gv, gh = v.get("signed_gap_pp", 0.0), h.get("signed_gap_pp", 0.0)
        pv, ph = v.get("mean_predicted_survival", 0.0) * 100, h.get("mean_predicted_survival", 0.0) * 100
        zv, zh = v.get("observed_survival", 0.0) * 100, h.get("observed_survival", 0.0) * 100
        if reference == "symmetric":
            comp, wt = (wh - wv) * (gv + gh) / 2, (wv + wh) / 2
        elif reference == "validation_reference":
            comp, wt = (wh - wv) * gv, wh
        else:
            comp, wt = (wh - wv) * gh, wv
        rows[g] = {
            "share_validation": wv, "share_heldout": wh,
            "gap_pp_validation": gv, "gap_pp_heldout": gh,
            "composition_pp": comp,
            "within_pp": wt * (gh - gv),
            "within_predicted_change_pp": wt * (ph - pv),
            "within_observed_change_pp": -wt * (zh - zv),
        }
    tot = ho["gap_pp"] - val["gap_pp"]
    comp = sum(r["composition_pp"] for r in rows.values())
    within = sum(r["within_pp"] for r in rows.values())
    return {
        "reference": reference,
        "gap_pp_validation": val["gap_pp"], "gap_pp_heldout": ho["gap_pp"], "change_pp": tot,
        "composition_pp": comp, "within_pp": within,
        "within_predicted_change_pp": sum(r["within_predicted_change_pp"] for r in rows.values()),
        "within_observed_change_pp": sum(r["within_observed_change_pp"] for r in rows.values()),
        "additivity_residual_pp": comp + within - tot,
        "groups": rows,
    }


def heldout_survival(R: pd.DataFrame, surv_dir: Path, L: int, sources: list[str]) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Frozen S(H150) from the M5.C R frame, re-checked against the frozen M5.B arrays (read-only)."""
    D = residual_max_day(L)
    keys = pd.read_parquet(surv_dir / f"R_keys_L{L}.parquet")
    if not np.array_equal(keys["msno"].astype(str).to_numpy(), R["msno"].astype(str).to_numpy()):
        raise RuntimeError(f"L{L}: R frame not aligned with frozen survival keys")
    p = {src: R[f"s2a::sD::{src}"].to_numpy(float) for src in sources}
    frozen = {
        "Full": np.asarray(np.load(surv_dir / f"survival_L{L}_full.npy", mmap_mode="r")[:, D], float),
        "Temporal": np.asarray(np.load(surv_dir / f"survival_L{L}_temporal.npy", mmap_mode="r")[:, D], float),
        "KM": np.full(len(R), float(np.load(surv_dir / f"km_curve_L{L}.npy")[D])),
    }
    checks = {src: float(np.max(np.abs(p[src] - frozen[src]))) for src in sources}
    return p, {"residual_max_day": D, "max_abs_diff_vs_frozen_arrays": checks}


def validation_survival(Rval: pd.DataFrame, survival_customers: Path, m3_interim: Path, m3a_artifacts: Path, L: int) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Validation R with existing development-fit S(H150) and M3.A labels.

    Full and Temporal S(H150) are the corrected-M3 validation ``S_terminal`` values; KM is the
    training KM curve at D. Full is cross-checked against the M4 S2a-Full validation ``sD_hat``.
    """
    D = residual_max_day(L)
    sc = pd.read_parquet(survival_customers, columns=["msno", "landmark_days", "temporal_partition", "survival_risk_set_eligible", "remaining_entitlement_days",
                                                      "acquisition_date", "outcome_usable", "event_indicator", "residual_duration_days", "followup_complete_h150"])
    sc["msno"] = sc["msno"].astype(str)
    sc = sc.loc[(sc["temporal_partition"] == "validation") & (sc["landmark_days"] == L) & sc["survival_risk_set_eligible"].astype(bool)]
    if set(sc["msno"]) != set(Rval["msno"]) or sc["msno"].duplicated().any():
        raise RuntimeError(f"validation L{L}: survival customers do not match validation R")
    if not (sc["outcome_usable"].astype(bool).all() and sc["followup_complete_h150"].astype(bool).all()):
        raise RuntimeError(f"validation L{L}: unusable survival labels")
    x = Rval.merge(sc, on="msno", how="left", validate="one_to_one")
    x["Z"] = [assign_binary_Z(e, u, D) for e, u in zip(x["event_indicator"], x["residual_duration_days"])]
    x["acq_month"] = pd.to_datetime(x["acquisition_date"]).dt.strftime("%Y-%m")
    checks: dict[str, Any] = {}
    for spec, src in (("full", "Full"), ("temporal", "Temporal")):
        s = pd.read_parquet(m3_interim / f"val_predictions_summary_L{L}_{spec}.parquet", columns=["msno", "landmark_days", "S_terminal"])
        s["msno"] = s["msno"].astype(str)
        if set(s["msno"]) != set(x["msno"]) or not (s["landmark_days"] == L).all():
            raise RuntimeError(f"validation L{L}: corrected-M3 {spec} keys do not match R")
        j = x[["msno"]].merge(s[["msno", "S_terminal"]], on="msno", how="left", validate="one_to_one")
        x[f"p::{src}"] = j["S_terminal"].to_numpy(float)
    checks["Full_S_terminal_vs_m4_S2a_Full_sD_hat_max_abs"] = float(np.max(np.abs(x["p::Full"] - x["sD::Full"])))
    x["p::KM"] = float(load_km_survival(m3a_artifacts, L)[D])
    checks["KM_S_D"] = float(x["p::KM"].iloc[0])
    return x, checks


def decompositions(p: dict[str, np.ndarray], z: np.ndarray, groupings: dict[str, dict[str, np.ndarray]], *, unstable_ratio: float) -> dict[str, Any]:
    return {"label": LABEL, **{g: {src: gap_decomposition(p[src], z, parts, unstable_ratio=unstable_ratio) for src in p} for g, parts in groupings.items()}}
