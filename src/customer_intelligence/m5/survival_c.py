"""Held-out survival evaluation on R with frozen M5.B survival curves."""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from customer_intelligence.m3b.evaluate import daily_brier_scores, horizon_metrics, mean_daily_brier, outcome_matrix
from customer_intelligence.m3c.bootstrap import customer_mean_squared_error, verify_mdb_equivalence
from customer_intelligence.m3c.calibration import calibration_in_the_large, expected_calibration_error, reliability_table
from customer_intelligence.m3c.risk import capture_lift_at_fractions, random_targeting_reference
from customer_intelligence.m4.renewal import residual_max_day
from customer_intelligence.m4.s2_decomp import weighted_brier
from customer_intelligence.m5.bootstrap_c import paired_mean_difference_bootstrap
from customer_intelligence.m5.config_c import M5CConfig

SOURCES = ("km", "temporal", "full")


def load_survival(cfg: M5CConfig, landmark: int, n: int) -> dict[str, np.ndarray]:
    ib = cfg.path("m5_b_interim") / "survival"
    km = np.load(ib / f"km_curve_L{landmark}.npy").astype(float)
    out = {"km": np.tile(km, (n, 1))}
    for spec in ("temporal", "full"):
        S = np.load(ib / f"survival_L{landmark}_{spec}.npy")
        if S.shape != (n, residual_max_day(landmark) + 1):
            raise RuntimeError(f"survival shape mismatch L{landmark} {spec}")
        out[spec] = S
    return out


def _auc(risk: np.ndarray, churn: np.ndarray) -> float | None:
    if len(np.unique(churn)) < 2:
        return None
    if np.allclose(risk, risk[0]):
        return 0.5
    return float(roc_auc_score(churn, risk))


def evaluate_survival(cfg: M5CConfig, frames: dict[int, dict[str, pd.DataFrame]], seeds: dict[str, int]) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    sv = cfg.raw["survival"]
    out: dict[str, Any] = {}
    boots_all: dict[str, np.ndarray] = {}
    for L, fr in frames.items():
        R = fr["R"]
        keys = pd.read_parquet(cfg.path("m5_b_interim") / "survival" / f"R_keys_L{L}.parquet")
        if not np.array_equal(keys["msno"].astype(str).to_numpy(), R["msno"].to_numpy()):
            raise RuntimeError(f"R evaluation frame not aligned with survival keys L{L}")
        D = residual_max_day(L)
        Y = outcome_matrix(R, D)
        if Y.shape[0] != len(R):
            raise RuntimeError("outcome matrix dropped rows")
        S = load_survival(cfg, L, len(R))
        cps = {k: int(v) for k, v in sv["calibration_checkpoints"][str(L)].items()}
        z = R["scenario_Z"].to_numpy(float)
        g = R["s2a::m1"].to_numpy(float) - R["s2a::m0"].to_numpy(float)
        bounds = [d for d in sv["boundary_days"] if d <= D]
        r = pd.to_numeric(R["remaining_entitlement_days"], errors="coerce").to_numpy(float)
        cell: dict[str, Any] = {
            "n_R": int(len(R)),
            "residual_max_day": D,
            "grid_includes_day0": True,
            "observed_survival_by_day": Y.mean(axis=0).tolist(),
            "observed_day0_survival": float(Y[:, 0].mean()),
            "n_event_on_day0": int(((R["event_indicator"] == 1) & (R["residual_duration_days"] == 0)).sum()),
            "observed_terminal_survival": float(Y[:, D].mean()),
            "terminal_equals_scenario_Z": bool(np.array_equal(Y[:, D], z)),
            "sources": {},
        }
        for src in SOURCES:
            M = S[src]
            daily = daily_brier_scores(M, Y)
            row: dict[str, Any] = {
                "mean_daily_brier": mean_daily_brier(M, Y),
                "mdb_customer_mean_equivalence": verify_mdb_equivalence(M, Y),
                "terminal_brier_H150": float(daily[D]),
                "day0_brier": float(daily[0]),
                "boundary_brier": {str(d): float(daily[d]) for d in bounds},
                "weighted_brier_H150": weighted_brier(M[:, D], z, g),
                "mean_predicted_survival_by_day": M.mean(axis=0).tolist(),
                "daily_brier": daily.tolist(),
                "checkpoints": {},
            }
            for name, d in cps.items():
                hm = horizon_metrics(M, Y, residual_day=d, landmark_days=L, model_name=src)
                cil = calibration_in_the_large(M[:, d], Y[:, d])
                if src == "km":
                    rel = None
                    ece = {"ece": abs(cil["signed_gap"]), "max_abs_gap": abs(cil["signed_gap"]), "n_groups": 1}
                else:
                    rel = reliability_table(M[:, d], Y[:, d], n_bins=int(sv["n_calibration_bins"]))
                    ece = expected_calibration_error(rel)
                row["checkpoints"][name] = {"residual_day": d, **hm, "calibration_in_the_large": cil, "reliability": rel, "ece": ece}
            if src != "km":
                row["targeting"] = {
                    name: capture_lift_at_fractions(1.0 - M[:, cps[name]], 1.0 - Y[:, cps[name]], [float(x) for x in sv["targeting_fractions"]])
                    for name in ("H90", "H120", "H150")
                }
            strata = {}
            for lbl, mask in (("r_eq_0", r == 0), ("r_gt_0", r > 0)):
                if not mask.any():
                    continue
                strata[lbl] = {
                    "n": int(mask.sum()),
                    "day0_mean_predicted": float(M[mask, 0].mean()),
                    "day0_observed": float(Y[mask, 0].mean()),
                    "terminal_mean_predicted": float(M[mask, D].mean()),
                    "terminal_observed": float(Y[mask, D].mean()),
                    "terminal_signed_gap_pp": float((M[mask, D].mean() - Y[mask, D].mean()) * 100),
                    "mean_daily_brier": mean_daily_brier(M[mask], Y[mask]),
                    "terminal_brier": float(np.mean((M[mask, D] - Y[mask, D]) ** 2)),
                    "terminal_auc": _auc(1.0 - M[mask, D], 1.0 - Y[mask, D]),
                }
            row["expiration_at_landmark"] = strata
            sm = R["in_S"].astype(bool).to_numpy()
            row["structured_S"] = {
                "n": int(sm.sum()),
                "mean_daily_brier": mean_daily_brier(M[sm], Y[sm]),
                "terminal_brier": float(np.mean((M[sm, D] - Y[sm, D]) ** 2)),
                "terminal_calibration": calibration_in_the_large(M[sm, D], Y[sm, D]),
                "terminal_auc": _auc(1.0 - M[sm, D], 1.0 - Y[sm, D]),
            }
            cell["sources"][src] = row
        cell["random_targeting_reference"] = random_targeting_reference([float(x) for x in sv["targeting_fractions"]])
        losses = {k: customer_mean_squared_error(S[k], Y) for k in SOURCES}
        comps = {}
        for a, b in (("temporal", "km"), ("full", "km"), ("full", "temporal")):
            label = f"L{L}: survival MDB {a} over {b} on R"
            s, boots = paired_mean_difference_bootstrap(losses[a], losses[b], n_boot=int(cfg.raw["bootstrap"]["survival_n_replicates"]), seed=seeds[label], batch_size=int(cfg.raw["bootstrap"]["batch_size"]))
            s["definition"] = "MDB(B) - MDB(A); positive favors A"
            comps[f"{a}_over_{b}"] = s
            boots_all[label] = boots
        cell["paired_mdb_bootstrap"] = comps
        out[str(L)] = cell
    return out, boots_all


def survival_ordering_vs_validation(cfg: M5CConfig, held: dict[str, Any]) -> dict[str, Any]:
    val = json.loads((cfg.repo_root / "artifacts/m3_corrected/primary_results.json").read_text())
    key = {"km": "km", "temporal": "logistic_temporal", "full": "logistic_full"}
    out = {}
    for L in ("30", "60"):
        v = {row["model"]: row for row in val[L]}
        h = held[L]["sources"]
        D = held[L]["residual_max_day"]
        metrics = {
            "mean_daily_brier": ("lower", lambda s: v[key[s]]["mean_daily_brier"], lambda s: h[s]["mean_daily_brier"]),
            "h150_brier": ("lower", lambda s: v[key[s]]["h150_brier"], lambda s: h[s]["terminal_brier_H150"]),
            "h150_roc_auc": ("higher", lambda s: v[key[s]]["h150_roc_auc"], lambda s: h[s]["checkpoints"]["H150"]["roc_auc_cum_churn"]),
            "h150_abs_signed_gap_pp": ("lower", lambda s: abs(v[key[s]]["h150_signed_gap_pp"]), lambda s: abs(h[s]["checkpoints"]["H150"]["signed_gap_pp"])),
        }
        cell = {}
        for m, (better, fv, fh) in metrics.items():
            vals_v = {s: fv(s) for s in ("temporal", "full")}
            vals_h = {s: fh(s) for s in ("temporal", "full")}
            def winner(d):
                if better == "lower":
                    return "full" if d["full"] < d["temporal"] else "temporal"
                return "full" if d["full"] > d["temporal"] else "temporal"
            cell[m] = {
                "validation": vals_v, "held_out": vals_h,
                "validation_better": winner(vals_v), "held_out_better": winner(vals_h),
                "ordering_persists": winner(vals_v) == winner(vals_h),
                "held_out_km": fh("km"), "validation_km": fv("km"),
            }
        cell["residual_max_day"] = D
        out[L] = cell
    return out
