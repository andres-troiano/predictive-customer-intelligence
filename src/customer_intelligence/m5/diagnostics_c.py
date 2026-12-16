"""Prespecified M5.C scientific diagnostics on held-out frozen predictions."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

from customer_intelligence.m4.calibration_e import monetary_equal_mass_calibration
from customer_intelligence.m4.ranking_e import perfect_ranking_capture, random_ranking_capture, value_capture_at_fraction
from customer_intelligence.m4.renewal import compute_oracles, residual_max_day, three_component_errors
from customer_intelligence.m4.review_e import attainable_ranking_gain, entitlement_band
from customer_intelligence.m4.s2_decomp import s2a_probability_decomposition, s2b_probability_decomposition, weighted_brier
from customer_intelligence.m4.twopart import equal_mass_calibration


def _seg(y: np.ndarray, p: np.ndarray, mask: np.ndarray, total_sse: float) -> dict[str, Any]:
    if not mask.any():
        return {"n": 0}
    e = p[mask] - y[mask]
    sse = float(np.sum(e**2))
    return {
        "n": int(mask.sum()),
        "share": float(mask.mean()),
        "mean_actual": float(np.mean(y[mask])),
        "mean_predicted": float(np.mean(p[mask])),
        "rmse": float(np.sqrt(np.mean(e**2))),
        "mae": float(np.mean(np.abs(e))),
        "mean_signed_error": float(np.mean(e)),
        "aggregate_relative_error": float(np.sum(e) / np.sum(y[mask])) if np.sum(y[mask]) != 0 else None,
        "sse": sse,
        "share_sse": sse / total_sse if total_sse > 0 else None,
    }


def _partition_delta(y: np.ndarray, a: np.ndarray, b: np.ndarray, parts: dict[str, np.ndarray]) -> dict[str, Any]:
    """Delta_SSE = SSE(A) - SSE(B) by disjoint partition; negative favors A."""
    da = (a - y) ** 2
    db = (b - y) ** 2
    total = float(np.sum(da) - np.sum(db))
    out: dict[str, Any] = {"Delta_SSE_total": total, "parts": {}}
    s = 0.0
    abs_sum = 0.0
    for name, m in parts.items():
        d = float(np.sum(da[m]) - np.sum(db[m]))
        s += d
        abs_sum += abs(d)
        out["parts"][name] = {"n": int(m.sum()), "Delta_SSE": d, "share_of_total": d / total if total != 0 else None, "Delta_MSE_within": d / m.sum() if m.any() else None}
    out["additivity_residual"] = s - total
    out["share_unstable_small_net"] = bool(abs(total) < 0.1 * abs_sum) if abs_sum > 0 else False
    return out


def d3_diagnostics(frames: dict[int, dict[str, pd.DataFrame]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for L, fr in frames.items():
        F = fr["F"]
        y = F["y"].to_numpy(float)
        z = (y > 0).astype(float)
        q = F["d3::q_hat"].to_numpy(float)
        m = F["d3::m_pos"].to_numpy(float)
        d2 = F["pred::D2"].to_numpy(float)
        d3 = F["pred::D3"].to_numpy(float)
        b0 = F["pred::B0"].to_numpy(float)
        in_r = F["in_R"].astype(bool).to_numpy()
        in_s = F["in_S"].astype(bool).to_numpy()
        pops = {"F": np.ones(len(F), bool), "R": in_r, "S": in_s, "F_minus_S": ~in_s, "R_minus_S": in_r & ~in_s, "F_minus_R": ~in_r}
        occ, amt, bias = {}, {}, {}
        for name, mask in pops.items():
            qq, zz = q[mask], z[mask]
            occ[name] = {
                "n": int(mask.sum()),
                "positive_rate": float(zz.mean()),
                "mean_q": float(qq.mean()),
                "mean_prob_gap": float(qq.mean() - zz.mean()),
                "brier": float(brier_score_loss(zz, qq)),
                "roc_auc": float(roc_auc_score(zz, qq)) if len(np.unique(zz)) == 2 else None,
                "log_loss": float(log_loss(zz, np.clip(qq, 1e-15, 1 - 1e-15), labels=[0, 1])),
            }
            pay = mask & (y > 0)
            amt[name] = {
                "n_payers": int(pay.sum()),
                "mean_actual_given_positive": float(y[pay].mean()) if pay.any() else None,
                "mean_m_pos_given_positive": float(m[pay].mean()) if pay.any() else None,
                "rmse_m_given_positive": float(np.sqrt(np.mean((m[pay] - y[pay]) ** 2))) if pay.any() else None,
                "mae_m_given_positive": float(np.mean(np.abs(m[pay] - y[pay]))) if pay.any() else None,
                "signed_m_given_positive": float(np.mean(m[pay] - y[pay])) if pay.any() else None,
                "mean_m_pos_given_zero": float(m[mask & (y == 0)].mean()) if (mask & (y == 0)).any() else None,
            }
            occ_c = (q[mask] - z[mask]) * m[mask]
            amt_c = z[mask] * (m[mask] - y[mask])
            tot = d3[mask] - y[mask]
            bias[name] = {
                "mean_total_signed_error": float(tot.mean()),
                "mean_occurrence_component": float(occ_c.mean()),
                "mean_amount_component": float(amt_c.mean()),
                "identity_max_abs": float(np.max(np.abs(tot - occ_c - amt_c))),
            }
        three = {"S": in_s, "R_minus_S": in_r & ~in_s, "F_minus_R": ~in_r}
        two = {"S": in_s, "F_minus_S": ~in_s}
        out[str(L)] = {
            "occurrence": occ,
            "occurrence_calibration_F": equal_mass_calibration(z, q, n_groups=10),
            "amount": amt,
            "bias_decomposition": bias,
            "sse_partition_D3_vs_D2": {"three_way": _partition_delta(y, d3, d2, three), "S_vs_F_minus_S": _partition_delta(y, d3, d2, two)},
            "sse_partition_D2_vs_B0": {"three_way": _partition_delta(y, d2, b0, three), "S_vs_F_minus_S": _partition_delta(y, d2, b0, two)},
            "sse_partition_D3_vs_B0": {"three_way": _partition_delta(y, d3, b0, three), "S_vs_F_minus_S": _partition_delta(y, d3, b0, two)},
            "raw_negative_D3": int((F["raw::D3"] < 0).sum()),
        }
    return out


def _bands(r: np.ndarray) -> np.ndarray:
    return np.array([entitlement_band(v) for v in r])


def s2_decomposition(frames: dict[int, dict[str, pd.DataFrame]], *, atol: float) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for L, fr in frames.items():
        R = fr["R"]
        K = 5 if L == 30 else 4
        y = R["y"].to_numpy(float)
        z = R["scenario_Z"].to_numpy(float)
        k_obs = R["scenario_k"].to_numpy(int)
        m0 = R["s2a::m0"].to_numpy(float)
        m1 = R["s2a::m1"].to_numpy(float)
        g = m1 - m0
        s = {src: R[f"s2a::sD::{src}"].to_numpy(float) for src in ("Full", "Temporal", "KM")}
        m_k = np.column_stack([R[f"s2b::m_k{k}"].to_numpy(float) for k in range(1, K + 1)])
        pi = {src: np.column_stack([R[f"s2b::pi_k{k}::{src}"].to_numpy(float) for k in range(1, K + 1)]) for src in ("Full", "Temporal", "KM")}
        recon_a = max(float(np.max(np.abs(m0 + s[src] * g - R[f"pred::S2a-{src}"].to_numpy(float)))) for src in s)
        recon_b = max(float(np.max(np.abs((pi[src] * m_k).sum(axis=1) - R[f"pred::S2b-{src}"].to_numpy(float)))) for src in pi)
        dec_a = s2a_probability_decomposition(y, z, m0, m1, s)
        dec_b = s2b_probability_decomposition(y, k_obs, m_k, pi)
        e_mon_a = m0 + z * g - y
        onehot = np.zeros_like(m_k)
        onehot[np.arange(len(y)), k_obs - 1] = 1.0
        e_mon_b = m_k[np.arange(len(y)), k_obs - 1] - y

        def pair_a(src_a: str, src_b: str, mask: np.ndarray | None = None) -> dict[str, Any]:
            mm = np.ones(len(y), bool) if mask is None else mask
            ea = (s[src_a][mm] - z[mm]) * g[mm]
            eb = (s[src_b][mm] - z[mm]) * g[mm]
            mse_a = float(np.mean((m0[mm] + s[src_a][mm] * g[mm] - y[mm]) ** 2))
            mse_b = float(np.mean((m0[mm] + s[src_b][mm] * g[mm] - y[mm]) ** 2))
            A = float(np.mean(ea**2 - eb**2))
            B = float(2 * np.mean(e_mon_a[mm] * (ea - eb)))
            return {"n": int(mm.sum()), "Delta_MSE": mse_a - mse_b, "A_prob_squared_diff": A, "B_cross_compensation": B,
                    "identity_residual": (mse_a - mse_b) - (A + B), "Delta_SSE": (mse_a - mse_b) * int(mm.sum())}

        def pair_b(src_a: str, src_b: str, mask: np.ndarray | None = None) -> dict[str, Any]:
            mm = np.ones(len(y), bool) if mask is None else mask
            ea = np.sum((pi[src_a][mm] - onehot[mm]) * m_k[mm], axis=1)
            eb = np.sum((pi[src_b][mm] - onehot[mm]) * m_k[mm], axis=1)
            mse_a = float(np.mean(((pi[src_a][mm] * m_k[mm]).sum(axis=1) - y[mm]) ** 2))
            mse_b = float(np.mean(((pi[src_b][mm] * m_k[mm]).sum(axis=1) - y[mm]) ** 2))
            A = float(np.mean(ea**2 - eb**2))
            B = float(2 * np.mean(e_mon_b[mm] * (ea - eb)))
            return {"n": int(mm.sum()), "Delta_MSE": mse_a - mse_b, "A_prob_squared_diff": A, "B_cross_compensation": B,
                    "identity_residual": (mse_a - mse_b) - (A + B), "Delta_SSE": (mse_a - mse_b) * int(mm.sum())}

        r = pd.to_numeric(R["remaining_entitlement_days"], errors="coerce").to_numpy(float)
        bands = _bands(r)
        strata_masks = {b: bands == b for b in ("r_eq_0", "r_1_7", "r_8_15", "r_16_29", "r_eq_30", "r_gt_30") if (bands == b).any()}
        strata_masks["r_gt_0"] = r > 0
        tot_a = pair_a("Full", "Temporal")["Delta_SSE"]
        tot_b = pair_b("Full", "Temporal")["Delta_SSE"]
        strata = {}
        for name, mm in strata_masks.items():
            pa = pair_a("Full", "Temporal", mm)
            pb = pair_b("Full", "Temporal", mm)
            strata[name] = {
                "n": int(mm.sum()),
                "share": float(mm.mean()),
                "terminal_cal_gap_Full": float(s["Full"][mm].mean() - z[mm].mean()),
                "terminal_cal_gap_Temporal": float(s["Temporal"][mm].mean() - z[mm].mean()),
                "terminal_brier_Full": float(np.mean((s["Full"][mm] - z[mm]) ** 2)),
                "terminal_brier_Temporal": float(np.mean((s["Temporal"][mm] - z[mm]) ** 2)),
                "weighted_brier_Full": weighted_brier(s["Full"][mm], z[mm], g[mm]).get("weighted_brier"),
                "weighted_brier_Temporal": weighted_brier(s["Temporal"][mm], z[mm], g[mm]).get("weighted_brier"),
                "S2a": {**pa, "share_of_total_sse_gap": pa["Delta_SSE"] / tot_a if tot_a else None},
                "S2b": {**pb, "share_of_total_sse_gap": pb["Delta_SSE"] / tot_b if tot_b else None},
            }
        by_z = {f"Z_eq_{v}": {"S2a": pair_a("Full", "Temporal", z == v)} for v in (0, 1) if (z == v).any()}
        by_k = {f"k_eq_{k}": {"S2b": pair_b("Full", "Temporal", k_obs == k)} for k in range(1, K + 1) if (k_obs == k).any()}
        out[str(L)] = {
            "n_R": int(len(R)),
            "scenario_Z_rate": float(z.mean()),
            "scenario_k_distribution": {str(k): float(np.mean(k_obs == k)) for k in range(1, K + 1)},
            "frozen_prediction_reconstruction_max_abs": {"S2a": recon_a, "S2b": recon_b, "atol": atol, "ok": max(recon_a, recon_b) <= atol},
            "S2a": {**{k: v for k, v in dec_a.items() if k != "sources"}, "sources": dec_a["sources"],
                    "full_minus_temporal": pair_a("Full", "Temporal"), "full_minus_km": pair_a("Full", "KM"), "temporal_minus_km": pair_a("Temporal", "KM"),
                    "weighted_brier": {src: weighted_brier(s[src], z, g) for src in s}},
            "S2b": {**{k: v for k, v in dec_b.items() if k != "sources"}, "sources": dec_b["sources"],
                    "full_minus_temporal": pair_b("Full", "Temporal"), "full_minus_km": pair_b("Full", "KM"), "temporal_minus_km": pair_b("Temporal", "KM")},
            "entitlement_strata": strata,
            "r0_rgt0_additivity_residual_S2a": strata.get("r_eq_0", {}).get("S2a", {}).get("Delta_SSE", 0.0) + strata["r_gt_0"]["S2a"]["Delta_SSE"] - tot_a,
            "observed_scenario_strata": {"S2a_by_Z": by_z, "S2b_by_k": by_k},
        }
    return out


def expiration_at_landmark(frames: dict[int, dict[str, pd.DataFrame]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for L, fr in frames.items():
        cell: dict[str, Any] = {}
        for pop, models, comps in (
            ("F", ["B0", "D2", "D3", "Hybrid-S2a"], [("D3", "D2"), ("D2", "B0")]),
            ("R", ["B0-R", "D2-R", "S2a-Full", "S2a-Temporal", "S2b-Full", "S2b-Temporal"], [("S2a-Full", "D2-R"), ("S2b-Full", "S2a-Full"), ("S2a-Full", "S2a-Temporal")]),
        ):
            X = fr[pop]
            y = X["y"].to_numpy(float)
            r = pd.to_numeric(X["remaining_entitlement_days"], errors="coerce").to_numpy(float)
            masks = {"r_eq_0": r == 0, "r_gt_0": r > 0}
            if pop == "F":
                masks["r_unavailable"] = ~np.isfinite(r)
            seg = {}
            for m in models:
                p = X[f"pred::{m}"].to_numpy(float)
                tot = float(np.sum((p - y) ** 2))
                seg[m] = {k: _seg(y, p, mk, tot) for k, mk in masks.items()}
            gaps = {f"{a} vs {b}": _partition_delta(y, X[f"pred::{a}"].to_numpy(float), X[f"pred::{b}"].to_numpy(float), masks) for a, b in comps}
            cell[pop] = {"segments": seg, "sse_gap_partition": gaps}
        out[str(L)] = cell
    return out


def calibration(frames: dict[int, dict[str, pd.DataFrame]], n_groups: int) -> dict[str, Any]:
    spec = {
        "F": ("y", ["B0", "D1", "D2", "D3", "Hybrid-S2a", "Hybrid-S2b"]),
        "R": ("y", ["B0-R", "D2-R", "S2a-Full", "S2a-Temporal", "S2a-KM", "S2b-Full", "S2b-Temporal"]),
        "S_H150": ("y150", ["B0-150", "D2-150", "S1-Full", "S1-Temporal", "S1-KM"]),
    }
    out: dict[str, Any] = {}
    for L, fr in frames.items():
        cell = {}
        for key, (target, models) in spec.items():
            X = fr[key.split("_")[0]]
            y = X[target].to_numpy(float)
            cell[key] = {m: monetary_equal_mass_calibration(y, X[f"pred::{m}"].to_numpy(float), n_groups=n_groups) for m in models}
        out[str(L)] = cell
    return out


def value_capture(frames: dict[int, dict[str, pd.DataFrame]], fractions: list[float]) -> dict[str, Any]:
    spec = {
        "F": ["B0", "D1", "D2", "D3", "Hybrid-S2a", "Hybrid-S2b"],
        "R": ["B0-R", "D2-on-R", "D3-on-R", "D2-R", "S2a-Full", "S2a-Temporal", "S2b-Full", "S2b-Temporal"],
    }
    out: dict[str, Any] = {}
    for L, fr in frames.items():
        cell = {}
        for pop, models in spec.items():
            X = fr[pop]
            y = X["y"].to_numpy(float)
            ids = X["msno"].to_numpy()
            rows = {"perfect": [perfect_ranking_capture(y, f, ids=ids) for f in fractions], "random": [random_ranking_capture(f) for f in fractions]}
            for m in models:
                cap = []
                for f, perf in zip(fractions, rows["perfect"]):
                    c = value_capture_at_fraction(y, X[f"pred::{m}"].to_numpy(float), fraction=f, ids=ids)
                    c["attainable_gain_fraction"] = attainable_ranking_gain(c["capture"], perf["capture"])
                    cap.append(c)
                rows[m] = cap
            cell[pop] = rows
        out[str(L)] = cell
    return out


def cohorts(frames: dict[int, dict[str, pd.DataFrame]], months: list[str]) -> dict[str, Any]:
    spec = {
        "F": ("y", ["B0", "D1", "D2", "D3", "Hybrid-S2a", "Hybrid-S2b"]),
        "R": ("y", ["B0-R", "D2-R", "S2a-Full", "S2a-Temporal", "S2b-Full"]),
        "S_H150": ("y150", ["B0-150", "D2-150", "S1-Full", "S1-Temporal"]),
    }
    out: dict[str, Any] = {}
    for L, fr in frames.items():
        cell: dict[str, Any] = {}
        for key, (target, models) in spec.items():
            X = fr[key.split("_")[0]]
            y = X[target].to_numpy(float)
            obs = X["observed_payments_ntd"].to_numpy(float)
            mon = X["acq_month"].to_numpy()
            unexpected = sorted(set(mon) - set(months))
            res = {"unexpected_months": unexpected, "models": {}}
            for m in models:
                p = X[f"pred::{m}"].to_numpy(float)
                rows = []
                for mo in months:
                    mk = mon == mo
                    e = p[mk] - y[mk]
                    rows.append({
                        "acquisition_month": mo, "n": int(mk.sum()),
                        "total_actual": float(y[mk].sum()), "total_predicted": float(p[mk].sum()),
                        "total_actual_value": float((obs[mk] + y[mk]).sum()), "total_predicted_value": float((obs[mk] + p[mk]).sum()),
                        "signed_error": float(e.sum()), "abs_error": float(np.abs(e).sum()),
                        "relative_error": float(e.sum() / y[mk].sum()) if y[mk].sum() else None,
                        "relative_error_total_value": float(e.sum() / (obs[mk] + y[mk]).sum()) if (obs[mk] + y[mk]).sum() else None,
                        "rmse": float(np.sqrt(np.mean(e**2))) if mk.any() else None,
                        "mean_signed_error": float(np.mean(e)) if mk.any() else None,
                    })
                signed = np.array([r["signed_error"] for r in rows])
                res["models"][m] = {
                    "cohorts": rows,
                    "aggregate_signed_error": float(signed.sum()),
                    "sum_abs_cohort_signed_error": float(np.abs(signed).sum()),
                    "cohort_wape": float(np.abs(signed).sum() / y.sum()) if y.sum() else None,
                    "cancellation_ratio": float(abs(signed.sum()) / np.abs(signed).sum()) if np.abs(signed).sum() else None,
                    "cohort_signs_differ": bool(len(set(np.sign(signed[signed != 0]))) > 1),
                }
            cell[key] = res
        out[str(L)] = cell
    return out


def error_concentration(frames: dict[int, dict[str, pd.DataFrame]], fractions: list[float]) -> dict[str, Any]:
    spec = {
        "F": ("y", ["B0", "D2", "D3", "Hybrid-S2a"]),
        "R": ("y", ["D2-R", "S2a-Full", "S2a-Temporal", "S2b-Full"]),
        "S_H150": ("y150", ["D2-150", "S1-Full", "S1-Temporal"]),
    }
    out: dict[str, Any] = {}
    for L, fr in frames.items():
        cell: dict[str, Any] = {}
        for key, (target, models) in spec.items():
            X = fr[key.split("_")[0]]
            y = X[target].to_numpy(float)
            ids = X["msno"].to_numpy()
            res = {}
            for m in models:
                e = X[f"pred::{m}"].to_numpy(float) - y
                ae, sse = np.abs(e), e**2
                order = np.lexsort((ids, -ae))
                row = {}
                for f in fractions:
                    k = max(1, int(round(len(y) * f)))
                    top = order[:k]
                    tag = f"top_{int(round(f * 100))}pct"
                    row[f"share_sse_{tag}"] = float(sse[top].sum() / sse.sum())
                    row[f"share_abs_{tag}"] = float(ae[top].sum() / ae.sum())
                    row[f"n_{tag}"] = k
                    row[f"share_actual_value_{tag}"] = float(y[top].sum() / y.sum()) if y.sum() else None
                res[m] = row
            cell[key] = res
        out[str(L)] = cell
    return out


def plan_price(frames: dict[int, dict[str, pd.DataFrame]], flags: dict[int, pd.DataFrame]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for L, fr in frames.items():
        F = fr["F"].merge(flags[L], on="msno", how="left", validate="one_to_one")
        if F[["plan_chg", "price_chg", "longer_plan"]].isna().any().any():
            raise RuntimeError(f"L{L} missing plan/price flags")
        y = F["y"].to_numpy(float)
        groups = {
            "subsequent_plan_change": F["plan_chg"].astype(bool).to_numpy(),
            "subsequent_price_change": F["price_chg"].astype(bool).to_numpy(),
            "transition_to_longer_plan": F["longer_plan"].astype(bool).to_numpy(),
        }
        groups["any_plan_or_price_change"] = groups["subsequent_plan_change"] | groups["subsequent_price_change"]
        groups["no_plan_or_price_change"] = ~groups["any_plan_or_price_change"]
        cell: dict[str, Any] = {"n_F": int(len(F)), "window": "(landmark_date, acquisition_date + 180 days]", "overlapping": True, "models": {}}
        for m in ("D2", "D3", "B0"):
            p = F[f"pred::{m}"].to_numpy(float)
            tot = float(np.sum((p - y) ** 2))
            cell["models"][m] = {g: _seg(y, p, mk, tot) for g, mk in groups.items()}
        in_s = F["in_S"].astype(bool).to_numpy()
        cell["S_subset_shares"] = {g: float(mk[in_s].mean()) for g, mk in groups.items()}
        cell["F_minus_S_shares"] = {g: float(mk[~in_s].mean()) for g, mk in groups.items()}
        cell["subset_checks"] = {g: bool(mk[in_s].sum() <= mk.sum()) for g, mk in groups.items()}
        cell["n_with_any_future_payment"] = int((F["n_future_payments"] > 0).sum())
        out[str(L)] = cell
    return out


def segments(frames: dict[int, dict[str, pd.DataFrame]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for L, fr in frames.items():
        F = fr["F"]
        y = F["y"].to_numpy(float)
        p = F["pred::D2"].to_numpy(float)
        tot = float(np.sum((p - y) ** 2))
        r = pd.to_numeric(F["remaining_entitlement_days"], errors="coerce").to_numpy(float)
        bands = _bands(r)
        obs: dict[str, Any] = {"entitlement_band": {b: _seg(y, p, bands == b, tot) for b in sorted(set(bands))}}
        for col in ("landmark_lifecycle_state", "structured_comparator_eligible", "observable_is_auto_renew"):
            v = np.array(["missing" if pd.isna(x) else str(x) for x in F[col].to_numpy(object)])
            obs[col] = {lvl: _seg(y, p, v == lvl, tot) for lvl in sorted(set(v))}
        n_pay = F["n_remaining_payment_events_h180"].to_numpy(float)
        retro = {"zero_remaining": _seg(y, p, y == 0, tot), "positive_remaining": _seg(y, p, y > 0, tot)}
        for k in range(4):
            retro[f"n_pay_eq_{k}"] = _seg(y, p, n_pay == k, tot)
        retro["n_pay_ge_4"] = _seg(y, p, n_pay >= 4, tot)
        retro["extreme_top_1pct_Y"] = _seg(y, p, y >= np.quantile(y, 0.99), tot)
        retro["tail_payment_after_H150"] = _seg(y, p, F["tail_150_180"].to_numpy(float) > 0, tot)
        out[str(L)] = {"model": "D2", "population": "F", "observable": obs, "retrospective": retro}
    return out


def l30_vs_l60(frames: dict[int, dict[str, pd.DataFrame]]) -> dict[str, Any]:
    f30, f60 = frames[30]["F"], frames[60]["F"]
    if not np.array_equal(f30["msno"].to_numpy(), f60["msno"].to_numpy()):
        raise RuntimeError("F not identical across landmarks")
    y30, y60 = f30["y"].to_numpy(float), f60["y"].to_numpy(float)
    between = f30["between_l30_l60"].to_numpy(float)
    out: dict[str, Any] = {
        "n": int(len(f30)),
        "target_scale": {
            "mean_Y_L30": float(y30.mean()), "mean_Y_L60": float(y60.mean()),
            "var_Y_L30": float(y30.var()), "var_Y_L60": float(y60.var()),
            "mean_Y2_L30": float(np.mean(y30**2)), "mean_Y2_L60": float(np.mean(y60**2)),
            "zero_prevalence_L30": float(np.mean(y30 == 0)), "zero_prevalence_L60": float(np.mean(y60 == 0)),
            "mean_payments_between_L30_L60": float(between.mean()),
            "identity_max_abs": float(np.max(np.abs(y30 - between - y60))),
        },
        "remaining_horizon_days": {"L30": 150, "L60": 120, "survival_residual_window": {"L30": 120, "L60": 90}},
        "models": {},
    }
    for m in ("B0", "D1", "D2", "D3", "Hybrid-S2a"):
        p30, p60 = f30[f"pred::{m}"].to_numpy(float), f60[f"pred::{m}"].to_numpy(float)
        b30, b60 = f30["pred::B0"].to_numpy(float), f60["pred::B0"].to_numpy(float)
        mse30, mse60 = float(np.mean((p30 - y30) ** 2)), float(np.mean((p60 - y60) ** 2))
        bm30, bm60 = float(np.mean((b30 - y30) ** 2)), float(np.mean((b60 - y60) ** 2))
        sk30, sk60 = 1 - mse30 / bm30, 1 - mse60 / bm60
        log_ratio = float(np.log(mse60 / mse30))
        log_base = float(np.log(bm60 / bm30))
        log_rel = float(np.log((1 - sk60) / (1 - sk30)))
        out["models"][m] = {
            "mse_L30": mse30, "mse_L60": mse60, "rmse_L30": float(np.sqrt(mse30)), "rmse_L60": float(np.sqrt(mse60)),
            "delta_rmse_L60_minus_L30": float(np.sqrt(mse60) - np.sqrt(mse30)),
            "relative_mse_reduction": 1 - mse60 / mse30,
            "baseline_mse_L30": bm30, "baseline_mse_L60": bm60, "baseline_relative_mse_reduction": 1 - bm60 / bm30,
            "skill_L30": sk30, "skill_L60": sk60, "skill_change": sk60 - sk30,
            "log_mse_ratio": log_ratio,
            "log_decomposition": {
                "baseline_component_log_B0_ratio": log_base,
                "relative_skill_component_log_one_minus_skill_ratio": log_rel,
                "residual": log_ratio - log_base - log_rel,
                "share_baseline_component": log_base / log_ratio if log_ratio else None,
            },
        }
    return out


def s1_h150(cfg_interim_b, frames: dict[int, dict[str, pd.DataFrame]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for L, fr in frames.items():
        S = fr["S"]
        sched = pd.read_parquet(cfg_interim_b / f"s1_schedule_L{L}.parquet")
        sched["msno"] = sched["msno"].astype(str)
        labeled = S[["msno", "landmark_days", "event_indicator", "residual_duration_days", "outcome_class", "outcome_usable", "followup_complete_h150"]].copy()
        labeled["y_early"] = S["y150"].to_numpy(float)
        labeled["n_early"] = S["n150"].to_numpy(float)
        orc = compute_oracles(labeled, sched)
        orc = orc.set_index("msno").reindex(S["msno"].to_numpy()).reset_index()
        p = orc["p"].to_numpy(float)
        if not np.array_equal(p, S["s1::p"].to_numpy(float)):
            raise RuntimeError("S1 schedule price proxy misaligned")
        Kor = orc["K_oracle"].to_numpy(float)
        n_e = S["n150"].to_numpy(float)
        y_e = S["y150"].to_numpy(float)
        comps = {}
        for src in ("Full", "Temporal", "KM"):
            res = three_component_errors(S[f"s1::N_hat::{src}"].to_numpy(float), Kor, n_e, p, y_e)
            res.pop("pointwise_arrays", None)
            comps[src] = res
        r = S["s1::r"].to_numpy(float)
        n_opp = S["s1::n_opportunities"].to_numpy(float)
        y150 = S["y150"].to_numpy(float)
        tot = {m: float(np.sum((S[f"pred::{m}"].to_numpy(float) - y150) ** 2)) for m in ("D2-150", "S1-Full", "S1-Temporal", "S1-KM", "B0-150")}
        pay = n_e > 0
        out[str(L)] = {
            "n_S": int(len(S)),
            "renewal_opportunities_distribution": {str(int(k)): int(v) for k, v in pd.Series(n_opp).value_counts().sort_index().items()},
            "mean_K_oracle": float(Kor.mean()),
            "mean_N_early_observed": float(n_e.mean()),
            "component_errors": comps,
            "expire_at_landmark": {m: {"r_eq_0": _seg(y150, S[f"pred::{m}"].to_numpy(float), r == 0, tot[m]), "r_gt_0": _seg(y150, S[f"pred::{m}"].to_numpy(float), r > 0, tot[m])} for m in tot},
            "price_proxy": {
                "share_payers_with_amount_ne_p_times_count": float(np.mean(np.abs(y_e[pay] - p[pay] * n_e[pay]) > 0.5)) if pay.any() else None,
                "mean_actual_per_payment_among_payers": float(np.mean(y_e[pay] / n_e[pay])) if pay.any() else None,
                "mean_p_among_payers": float(np.mean(p[pay])) if pay.any() else None,
                "share_count_exceeds_opportunities": float(np.mean(n_e > n_opp)),
                "share_payments_without_survival_oracle_opportunity": float(np.mean(n_e > Kor)),
            },
            "h180_tail_after_H150": {"mean_tail": float(S["tail_150_180"].mean()), "share_with_tail": float((S["tail_150_180"] > 0).mean())},
        }
    return out
