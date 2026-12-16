"""M5.D1 POST HOC / EXPLORATORY: segment heterogeneity of monetary improvements.

SSE convention: Delta_SSE = SSE(A) - SSE(B) (M5.C ``_partition_delta``; negative favors A).
The reported "SSE improvement of A over B" is -Delta_SSE = SSE(B) - SSE(A) (positive favors A).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from customer_intelligence.m5.diagnostics_c import _bands, _partition_delta, _seg

LABEL = "POST HOC / EXPLORATORY"
SSE_CONVENTION = "Delta_SSE = SSE(A) - SSE(B), negative favors A; sse_improvement = -Delta_SSE = SSE(B) - SSE(A), positive favors A"


def check_partition(parts: dict[str, np.ndarray], n: int) -> None:
    stack = np.vstack([np.asarray(m, bool) for m in parts.values()]).astype(int)
    if stack.shape[1] != n or not (stack.sum(axis=0) == 1).all():
        raise RuntimeError(f"groups {list(parts)} are not a disjoint exhaustive partition")


def segment_masks(X: pd.DataFrame, pop: str) -> dict[str, np.ndarray]:
    """Disjoint S / R_minus_S / F_minus_R (F) or S / R_minus_S (R) from point-in-time flags."""
    in_r = X["in_R"].astype(bool).to_numpy()
    in_s = X["in_S"].astype(bool).to_numpy()
    if (in_s & ~in_r).any():
        raise RuntimeError("S not nested in R")
    if pop == "F":
        parts = {"S": in_s, "R_minus_S": in_r & ~in_s, "F_minus_R": ~in_r}
    elif pop == "R":
        if not in_r.all():
            raise RuntimeError("R frame contains non-R rows")
        parts = {"S": in_s, "R_minus_S": ~in_s}
    else:
        raise ValueError(pop)
    check_partition(parts, len(X))
    return parts


def seg_row(y: np.ndarray, p: np.ndarray, mask: np.ndarray, total_sse: float) -> dict[str, Any]:
    out = _seg(y, p, mask, total_sse)
    if mask.any():
        e = p[mask] - y[mask]
        out["zero_actual_prevalence"] = float(np.mean(y[mask] == 0))
        out["signed_error_sum"] = float(e.sum())
        out["abs_error_sum"] = float(np.abs(e).sum())
    return out


def model_segment_tables(X: pd.DataFrame, pop: str, models: list[str]) -> dict[str, Any]:
    y = X["y"].to_numpy(float)
    parts = segment_masks(X, pop)
    every = np.ones(len(X), bool)
    out: dict[str, Any] = {}
    for m in models:
        p = X[f"pred::{m}"].to_numpy(float)
        tot = float(np.sum((p - y) ** 2))
        out[m] = {"total": seg_row(y, p, every, tot), **{k: seg_row(y, p, mk, tot) for k, mk in parts.items()}}
    return out


def sse_contrast(y: np.ndarray, a: np.ndarray, b: np.ndarray, parts: dict[str, np.ndarray]) -> dict[str, Any]:
    base = _partition_delta(y, a, b, parts)
    imp_total = -base["Delta_SSE_total"]
    n = len(y)
    signs = {np.sign(v["Delta_SSE"]) for v in base["parts"].values() if v["Delta_SSE"] != 0}
    rows = {}
    for k, v in base["parts"].items():
        imp = -v["Delta_SSE"]
        rows[k] = {
            "n": v["n"],
            "share_of_population": v["n"] / n,
            "Delta_SSE_A_minus_B": v["Delta_SSE"],
            "sse_improvement": imp,
            "mean_sq_error_improvement_per_customer": imp / v["n"] if v["n"] else None,
            "signed_share_of_total_improvement": imp / imp_total if imp_total else None,
        }
    return {
        "convention": SSE_CONVENTION,
        "n": n,
        "Delta_SSE_A_minus_B_total": base["Delta_SSE_total"],
        "sse_improvement_total": imp_total,
        "mean_sq_error_improvement_per_customer_total": imp_total / n,
        "parts": rows,
        "additivity_residual": base["additivity_residual"],
        "signed_shares_interpretable": not base["share_unstable_small_net"],
        "parts_have_opposite_signs": len(signs) > 1,
    }


def contrasts_by_segment(X: pd.DataFrame, pop: str, pairs: list[list[str]]) -> dict[str, Any]:
    y = X["y"].to_numpy(float)
    parts = segment_masks(X, pop)
    return {f"{a} vs {b}": sse_contrast(y, X[f"pred::{a}"].to_numpy(float), X[f"pred::{b}"].to_numpy(float), parts) for a, b in pairs}


def _corr(u: np.ndarray, v: np.ndarray) -> dict[str, Any]:
    if len(u) < 3 or np.std(u) == 0 or np.std(v) == 0:
        return {"pearson": None, "spearman": None, "n": int(len(u))}
    return {
        "pearson": float(np.corrcoef(u, v)[0, 1]),
        "spearman": float(pd.Series(u).rank().corr(pd.Series(v).rank())),
        "n": int(len(u)),
    }


def improvement_overlap(
    y: np.ndarray, base: np.ndarray, a: np.ndarray, b: np.ndarray, parts: dict[str, np.ndarray], *, tie_atol: float, names: tuple[str, str]
) -> dict[str, Any]:
    """Do challengers A and B improve on the common base for the same customers? Descriptive only."""
    na, nb = names
    adj_a, adj_b = a - base, b - base
    ia = (base - y) ** 2 - (a - y) ** 2
    ib = (base - y) ** 2 - (b - y) ** 2

    def cls(i: np.ndarray) -> np.ndarray:
        return np.where(i > tie_atol, "helped", np.where(i < -tie_atol, "hurt", "tie"))

    ca, cb = cls(ia), cls(ib)
    tot_a, tot_b = float(ia.sum()), float(ib.sum())

    def cell(mask: np.ndarray) -> dict[str, Any]:
        return {
            "n": int(mask.sum()),
            "share": float(mask.mean()),
            f"sse_improvement_{na}": float(ia[mask].sum()),
            f"sse_improvement_{nb}": float(ib[mask].sum()),
            f"share_of_total_improvement_{na}": float(ia[mask].sum() / tot_a) if tot_a else None,
            f"share_of_total_improvement_{nb}": float(ib[mask].sum() / tot_b) if tot_b else None,
        }

    def summary(mask: np.ndarray) -> dict[str, Any]:
        ha, hb = (ca == "helped") & mask, (cb == "helped") & mask
        groups = {
            "helped_by_both": ha & hb,
            f"helped_only_by_{na}": ha & ~hb,
            f"helped_only_by_{nb}": hb & ~ha,
            "helped_by_neither": mask & ~ha & ~hb,
        }
        sub = {k: v[mask] for k, v in groups.items()}
        check_partition(sub, int(mask.sum()))
        return {k: {**cell(v), "share_within": float(v.sum() / mask.sum())} for k, v in groups.items()}

    every = np.ones(len(y), bool)
    cross = {f"{na}_{u}__{nb}_{v}": cell((ca == u) & (cb == v)) for u in ("helped", "tie", "hurt") for v in ("helped", "tie", "hurt")}
    scopes = {"F": every, **parts}
    return {
        "label": LABEL,
        "base": "D2",
        "tie_rule": f"individual squared-error improvement |dSE| <= {tie_atol} NTD^2 is a tie",
        "n_exact_equal_predictions": {na: int(np.sum(adj_a == 0)), nb: int(np.sum(adj_b == 0))},
        "corr_prediction_adjustment_vs_base": {k: _corr(adj_a[m], adj_b[m]) for k, m in scopes.items()},
        "corr_individual_sq_error_improvement": {k: _corr(ia[m], ib[m]) for k, m in scopes.items()},
        "cross_classification_F": cross,
        "summary_by_scope": {k: summary(m) for k, m in scopes.items()},
        "totals": {f"sse_improvement_{na}": tot_a, f"sse_improvement_{nb}": tot_b},
        "cross_additivity_residual": {
            na: float(sum(c[f"sse_improvement_{na}"] for c in cross.values()) - tot_a),
            nb: float(sum(c[f"sse_improvement_{nb}"] for c in cross.values()) - tot_b),
        },
    }


def plan_duration_class(plan_days: pd.Series, ambiguous: pd.Series) -> np.ndarray:
    d = pd.to_numeric(plan_days, errors="coerce").to_numpy(float)
    amb = ambiguous.fillna(True).astype(bool).to_numpy() | ~np.isfinite(d)
    out = np.select(
        [amb, d < 30, d == 30, d <= 120, d <= 240],
        ["ambiguous_or_missing", "lt_30", "eq_30", "31_120", "121_240"],
        default="gt_240",
    )
    return out.astype(object)


def _dist(values: np.ndarray) -> dict[str, Any]:
    s = pd.Series(values).astype(str).value_counts()
    return {str(k): {"n": int(v), "share": float(v / len(values))} for k, v in s.items()}


def _quant(x: pd.Series) -> dict[str, Any]:
    v = pd.to_numeric(x, errors="coerce").dropna().to_numpy(float)
    if not len(v):
        return {"n_nonmissing": 0}
    q = np.quantile(v, [0.1, 0.25, 0.5, 0.75, 0.9])
    return {"n_nonmissing": int(len(v)), "mean": float(v.mean()), "p10": float(q[0]), "p25": float(q[1]), "median": float(q[2]), "p75": float(q[3]), "p90": float(q[4])}


def segment_profile(F: pd.DataFrame, any_transition: np.ndarray | None = None) -> dict[str, Any]:
    """Point-in-time commercial profile per segment; outcome summaries are labelled retrospective."""
    parts = segment_masks(F, "F")
    pdc = plan_duration_class(F["observable_plan_days"], F["observable_plan_ambiguous"])
    r = pd.to_numeric(F["remaining_entitlement_days"], errors="coerce").to_numpy(float)
    bands = _bands(r)
    y = F["y"].to_numpy(float)
    out: dict[str, Any] = {}
    for name, m in parts.items():
        X = F.loc[m]
        days = pd.to_numeric(X["observable_plan_days"], errors="coerce")
        top = days.value_counts(dropna=False).head(8)
        cell = {
            "n": int(m.sum()),
            "point_in_time": {
                "plan_duration_class": _dist(pdc[m]),
                "top_observable_plan_days": {("missing" if pd.isna(k) else str(int(k))): int(v) for k, v in top.items()},
                "observable_plan_ambiguous_share": float(X["observable_plan_ambiguous"].fillna(True).astype(bool).mean()),
                "observable_is_auto_renew": _dist(X["observable_is_auto_renew"].map(lambda v: "missing" if pd.isna(v) else str(int(v))).to_numpy()),
                "observable_plan_list_price": _quant(X["observable_plan_list_price"]),
                "had_observable_plan_change_share": float(pd.to_numeric(X["had_observable_plan_change"], errors="coerce").fillna(0).astype(bool).mean()),
                "observed_payments_ntd": _quant(X["observed_payments_ntd"]),
                "n_observed_payment_events": _quant(X["n_observed_payment_events_h180"]),
                "last_eligible_payment_amount_ntd": _quant(X["last_eligible_payment_amount_ntd"]),
                "remaining_entitlement_band": _dist(bands[m]),
                "remaining_entitlement_days": _quant(X["remaining_entitlement_days"]),
                "landmark_lifecycle_state": _dist(X["landmark_lifecycle_state"].astype(str).to_numpy()),
            },
            "retrospective_outcomes": {
                "mean_actual": float(y[m].mean()),
                "zero_actual_prevalence": float(np.mean(y[m] == 0)),
                "mean_actual_given_positive": float(y[m][y[m] > 0].mean()) if (y[m] > 0).any() else None,
                "share_of_total_actual": float(y[m].sum() / y.sum()),
                "any_subsequent_plan_or_price_change_share": float(any_transition[m].mean()) if any_transition is not None else None,
            },
        }
        out[name] = cell
    rs = parts["R_minus_S"]
    reasons = np.where(pdc == "ambiguous_or_missing", "ambiguous_or_missing_plan", "unambiguous_plan_days_" + pdc.astype(str))
    out["R_minus_S"]["exclusion_from_S_reason"] = _dist(reasons[rs])
    out["R_minus_S"]["exclusion_consistency"] = {
        "n_R_minus_S_with_unambiguous_plan_days_eq_30": int(np.sum(rs & (pdc == "eq_30"))),
        "n_S_not_unambiguous_plan_days_eq_30": int(np.sum(parts["S"] & (pdc != "eq_30"))),
        "S_definition": "S = R and unambiguous observable_plan_days == 30 (structured_comparator_eligible)",
    }
    return out


def within_r_minus_s_by_plan_class(F: pd.DataFrame, pairs: list[list[str]]) -> dict[str, Any]:
    """Single breakdown of R_minus_S by the S-defining plan field (not a subgroup search)."""
    parts = segment_masks(F, "F")
    rs = parts["R_minus_S"]
    X = F.loc[rs]
    y = X["y"].to_numpy(float)
    pdc = plan_duration_class(X["observable_plan_days"], X["observable_plan_ambiguous"])
    groups = {c: pdc == c for c in sorted(set(pdc))}
    check_partition(groups, len(X))
    out = {"label": LABEL, "population": "R_minus_S", "grouping": "plan_duration_class", "contrasts": {}}
    for a, b in pairs:
        out["contrasts"][f"{a} vs {b}"] = sse_contrast(y, X[f"pred::{a}"].to_numpy(float), X[f"pred::{b}"].to_numpy(float), groups)
    out["group_outcomes"] = {
        c: {"n": int(m.sum()), "mean_actual": float(y[m].mean()), "zero_actual_prevalence": float(np.mean(y[m] == 0)),
            "mean_pred_D2": float(X["pred::D2"].to_numpy(float)[m].mean()), "mean_pred_D3": float(X["pred::D3"].to_numpy(float)[m].mean()),
            "mean_pred_Hybrid-S2a": float(X["pred::Hybrid-S2a"].to_numpy(float)[m].mean())}
        for c, m in groups.items()
    }
    return out


def hybrid_structure(F: pd.DataFrame, R: pd.DataFrame) -> dict[str, Any]:
    """Hybrid-S2x routes R through S2x-Full and F_minus_R through D2 (checked on frozen values)."""
    f = F.set_index("msno")
    r = R.set_index("msno")
    off = ~f["in_R"].astype(bool)
    out = {}
    for h, s in (("Hybrid-S2a", "S2a-Full"), ("Hybrid-S2b", "S2b-Full")):
        out[h] = {
            f"max_abs_diff_vs_{s}_on_R": float(np.max(np.abs(f.loc[r.index, f"pred::{h}"].to_numpy(float) - r[f"pred::{s}"].to_numpy(float)))),
            "max_abs_diff_vs_D2_on_F_minus_R": float(np.max(np.abs((f[f"pred::{h}"] - f["pred::D2"])[off].to_numpy(float)))),
        }
    out["D2_on_R_equals_F_D2_restricted"] = float(np.max(np.abs(f.loc[r.index, "pred::D2"].to_numpy(float) - r["pred::D2-on-R"].to_numpy(float))))
    return out


def load_validation_frames(repo: Path, paths: dict[str, str], L: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Existing M4 development-fit validation predictions joined by key (no new predictions)."""

    def rd(model: str) -> pd.DataFrame:
        d = pd.read_parquet(repo / paths[model].format(L=L))
        d["msno"] = d["msno"].astype(str)
        if d["msno"].duplicated().any() or not (d["landmark_days"] == L).all():
            raise RuntimeError(f"validation {model} L{L}: bad keys")
        return d.set_index("msno")

    base = rd("D2")
    F = pd.DataFrame({"msno": base.index, "y": base["y_remaining"].to_numpy(float),
                      "in_R": base["in_R"].astype(bool).to_numpy(), "in_S": base["in_S"].astype(bool).to_numpy(),
                      "acquisition_month": base["acquisition_month"].astype(str).to_numpy()})
    for m in ("B0", "D1", "D2", "D3", "Hybrid-S2a", "Hybrid-S2b"):
        d = rd(m)
        if set(d.index) != set(base.index):
            raise RuntimeError(f"validation {m} L{L}: key set differs from D2")
        d = d.loc[base.index]
        if not np.array_equal(d["y_remaining"].to_numpy(float), F["y"].to_numpy()):
            raise RuntimeError(f"validation {m} L{L}: label mismatch")
        F[f"pred::{m}"] = d["prediction_scored"].to_numpy(float)
    r_ids = base.index[base["in_R"].astype(bool)]
    R = F.loc[F["in_R"]].set_index("msno").loc[r_ids].reset_index()
    R["pred::D2-on-R"] = R["pred::D2"]
    R["pred::D3-on-R"] = R["pred::D3"]
    for m in ("B0-R", "D2-R", "S2a-Full", "S2a-Temporal", "S2a-KM", "S2b-Full"):
        d = rd(m)
        if set(d.index) != set(r_ids):
            raise RuntimeError(f"validation {m} L{L}: key set differs from R")
        d = d.loc[r_ids]
        if not np.array_equal(d["y_remaining"].to_numpy(float), R["y"].to_numpy()):
            raise RuntimeError(f"validation {m} L{L}: label mismatch")
        R[f"pred::{m}"] = d["prediction_scored"].to_numpy(float)
        if m == "S2a-Full":
            R["sD::Full"] = d["sD_hat"].to_numpy(float)
    return F, R
