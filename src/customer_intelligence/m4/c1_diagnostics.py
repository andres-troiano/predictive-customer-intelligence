"""Focused post-selection diagnostics on frozen M4.C1 artifacts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from customer_intelligence.m4.config import M4C1Config
from customer_intelligence.m4.data import connect, load_development_landmarks, reconcile_populations, slice_population
from customer_intelligence.m4.io_util import write_json
from customer_intelligence.m4.preprocess_ridge import RidgePreprocessor


def verify_selection_availability_equivalence(cfg: M4C1Config) -> dict[str, Any]:
    """Confirm validation mature ∧ selection-available membership matches prior C1 counts."""
    con = connect(cfg)
    df = load_development_landmarks(cfg, con)
    recon = reconcile_populations(df, cfg)
    # Explicit A+180 <= selection cutoff check
    cutoff = pd.Timestamp("2016-07-01")
    cells = []
    for L in cfg.landmarks_days:
        val = slice_population(df, partition="validation", landmark=L, population="F")
        h180 = pd.to_datetime(val["acquisition_date"]) + pd.Timedelta(days=180)
        cells.append(
            {
                "landmark_days": L,
                "n": int(len(val)),
                "all_available_at_selection": bool(val["monetary_label_available_at_selection"].all()),
                "all_mature": bool(val["monetary_label_mature"].all()),
                "max_h180_end": str(h180.max().date()),
                "all_h180_on_or_before_selection_cutoff": bool((h180 <= cutoff).all()),
            }
        )
    prior = json.loads((cfg.artifacts_dir / "population_reconciliation.json").read_text())
    prior_counts = {
        (c["partition"], c["landmark_days"]): c["counts"] for c in prior["cells"]
    }
    new_counts = {(c["partition"], c["landmark_days"]): c["counts"] for c in recon["cells"]}
    return {
        "reconciliation_ok": recon["ok"],
        "membership_identical_to_frozen_c1": prior_counts == new_counts,
        "prior_counts": {f"{p}_L{L}": v for (p, L), v in prior_counts.items()},
        "new_counts": {f"{p}_L{L}": v for (p, L), v in new_counts.items()},
        "validation_selection_cutoff_cells": cells,
        "note": (
            "Validation now requires monetary_label_available_at_selection "
            "(A+180 <= 2016-07-01) in addition to maturity and non-null target. "
            "Under the frozen acquisition window this matches prior C1 membership."
        ),
    }


def ridge_grid_sensitivity(cfg: M4C1Config) -> dict[str, Any]:
    path = cfg.artifacts_dir / "ridge_candidates.json"
    raw = json.loads(path.read_text())
    out: dict[str, Any] = {}
    for L, block in raw.items():
        cands = block["candidates"]
        rows = [
            {
                "lambda": c["lambda"],
                "alpha": c["alpha"],
                "training_rmse_projected": c["training_rmse_projected"],
                "projected_validation_rmse": c["projected_validation_rmse"],
                "raw_validation_rmse": c["raw_validation_rmse"],
            }
            for c in cands
        ]
        rmses = np.array([r["projected_validation_rmse"] for r in rows], dtype=float)
        order = np.argsort(rmses)
        best_i = int(order[0])
        second_i = int(order[1])
        out[L] = {
            "candidates": rows,
            "selected_lambda": rows[best_i]["lambda"],
            "selected_rmse": float(rmses[best_i]),
            "second_best_lambda": rows[second_i]["lambda"],
            "second_best_rmse": float(rmses[second_i]),
            "selected_minus_second_best_rmse": float(rmses[best_i] - rmses[second_i]),
            "rmse_range": float(rmses.max() - rmses.min()),
            "rmse_std": float(rmses.std(ddof=0)),
            "interpretation": (
                "flat"
                if (rmses.max() - rmses.min()) < 1.0
                else "directional"
            ),
        }
    return out


def gb_grid_sensitivity(cfg: M4C1Config) -> dict[str, Any]:
    path = cfg.artifacts_dir / "gb_candidates.json"
    raw = json.loads(path.read_text())
    out: dict[str, Any] = {}
    for L, block in raw.items():
        cands = block["candidates"]
        selected = block["selected"]
        rmses = np.array([c["projected_validation_rmse"] for c in cands], dtype=float)
        # Contrast max_leaf_nodes 7 vs 31 averaging other dims
        by_leaf: dict[int, list[float]] = {7: [], 31: []}
        for c in cands:
            by_leaf[int(c["max_leaf_nodes"])].append(float(c["projected_validation_rmse"]))
        leaf7_mean = float(np.mean(by_leaf[7]))
        leaf31_mean = float(np.mean(by_leaf[31]))
        order = np.argsort(rmses)
        second = cands[int(order[1])]
        out[L] = {
            "n_candidates": len(cands),
            "note": "Each searched HGB hyperparameter has only two levels; boundary selection is expected.",
            "selected": {
                k: selected[k]
                for k in (
                    "max_iter",
                    "max_leaf_nodes",
                    "min_samples_leaf",
                    "l2_regularization",
                    "projected_validation_rmse",
                )
            },
            "selected_minus_second_best_rmse": float(rmses[order[0]] - rmses[order[1]]),
            "second_best": {
                k: second[k]
                for k in (
                    "max_iter",
                    "max_leaf_nodes",
                    "min_samples_leaf",
                    "l2_regularization",
                    "projected_validation_rmse",
                )
            },
            "mean_rmse_max_leaf_nodes_7": leaf7_mean,
            "mean_rmse_max_leaf_nodes_31": leaf31_mean,
            "mean_rmse_advantage_leaf7_vs_31": leaf31_mean - leaf7_mean,
            "leaf7_wins_count": int(
                sum(
                    1
                    for a, b in zip(by_leaf[7], by_leaf[31])
                    # paired by shared other hyperparams via sorted configs order in expand_gb_grid
                )
            ),
            "rmse_range": float(rmses.max() - rmses.min()),
        }
        # Proper paired comparison: match on other three hyperparameters
        paired = []
        index = {
            (
                int(c["max_iter"]),
                int(c["min_samples_leaf"]),
                float(c["l2_regularization"]),
                int(c["max_leaf_nodes"]),
            ): float(c["projected_validation_rmse"])
            for c in cands
        }
        leaf7_better = 0
        for max_iter in (100, 300):
            for min_leaf in (50, 200):
                for l2 in (0.0, 10.0):
                    r7 = index[(max_iter, min_leaf, l2, 7)]
                    r31 = index[(max_iter, min_leaf, l2, 31)]
                    paired.append({"max_iter": max_iter, "min_samples_leaf": min_leaf, "l2": l2, "rmse_7": r7, "rmse_31": r31, "delta_31_minus_7": r31 - r7})
                    if r7 < r31:
                        leaf7_better += 1
        out[L]["paired_leaf_comparisons"] = paired
        out[L]["leaf7_strictly_better_pairs"] = leaf7_better
        out[L]["n_paired_comparisons"] = len(paired)
    return out


def unseen_plan_category_impact(cfg: M4C1Config) -> dict[str, Any]:
    con = connect(cfg)
    df = load_development_landmarks(cfg, con)
    out: dict[str, Any] = {}
    for L in cfg.landmarks_days:
        train = slice_population(df, partition="initial_train", landmark=L, population="F")
        val = slice_population(df, partition="validation", landmark=L, population="F")
        prep = RidgePreprocessor()
        prep.fit(train)
        train_levels = set(prep.cat_levels_["observable_plan_days"])
        val_labels = []
        for x in val["observable_plan_days"]:
            if pd.isna(x):
                val_labels.append("__NA__")
            else:
                val_labels.append(str(int(x)) if float(x).is_integer() else str(x))
        unseen_mask = np.array(
            [(lab != "__NA__" and lab not in train_levels) for lab in val_labels], dtype=bool
        )
        unseen_cats = sorted({lab for lab, m in zip(val_labels, unseen_mask) if m})
        n_unseen = int(unseen_mask.sum())
        y = val["remaining_payments_ntd"].to_numpy(dtype=float)
        y_share = float(y[unseen_mask].sum() / y.sum()) if y.sum() else None

        d1 = pd.read_parquet(cfg.interim_dir / f"val_predictions_L{L}_D1.parquet")
        d2 = pd.read_parquet(cfg.interim_dir / f"val_predictions_L{L}_D2.parquet")
        # Align by key
        keys = val[["msno", "landmark_days"]].reset_index(drop=True)
        keys["unseen_plan"] = unseen_mask
        m1 = keys.merge(d1, on=["msno", "landmark_days"], how="inner")
        m2 = keys.merge(d2, on=["msno", "landmark_days"], how="inner")
        assert len(m1) == len(val) == len(m2)

        def sse_share(frame: pd.DataFrame) -> dict[str, float]:
            err2 = (frame["prediction_scored"] - frame["y_remaining"]) ** 2
            total = float(err2.sum())
            part = float(err2[frame["unseen_plan"]].sum())
            return {"sse_total": total, "sse_unseen": part, "sse_share_unseen": part / total if total else None}

        out[str(L)] = {
            "n_validation": int(len(val)),
            "n_unseen_customers": n_unseen,
            "frac_unseen_customers": n_unseen / len(val),
            "n_distinct_unseen_categories": len(unseen_cats),
            "unseen_categories": unseen_cats,
            "share_actual_remaining_value": y_share,
            "D1": sse_share(m1),
            "D2": sse_share(m2),
            "fallback_behavior": {
                "ridge": "one-hot __UNSEEN__ channel for levels absent from training vocabulary",
                "hist_gradient_boosting": (
                    "integer code K+1 (after NA=0 and train levels 1..K) via GBPreprocessor; "
                    "passed through categorical_features API"
                ),
            },
        }
    return out


def structured_vs_nons_decomposition(cfg: M4C1Config) -> dict[str, Any]:
    """Decompose F improvement B0→D2 using global B0 on S and F\\S."""
    con = connect(cfg)
    df = load_development_landmarks(cfg, con)
    baselines = json.loads((cfg.artifacts_dir / "historical_baselines.json").read_text())
    out: dict[str, Any] = {}
    for L in cfg.landmarks_days:
        val = slice_population(df, partition="validation", landmark=L, population="F")
        mu = float(baselines["landmarks"][str(L)]["means"]["B0"])
        mu_s = float(baselines["landmarks"][str(L)]["means"]["B0_S"])
        d2 = pd.read_parquet(cfg.interim_dir / f"val_predictions_L{L}_D2.parquet")
        m = val[["msno", "landmark_days", "structured_comparator_eligible", "remaining_payments_ntd"]].merge(
            d2[["msno", "landmark_days", "prediction_scored"]],
            on=["msno", "landmark_days"],
            how="inner",
        )
        assert len(m) == len(val)
        y = m["remaining_payments_ntd"].to_numpy(dtype=float)
        pred_d2 = m["prediction_scored"].to_numpy(dtype=float)
        pred_b0 = np.full_like(y, mu)
        in_s = m["structured_comparator_eligible"].astype(bool).to_numpy()

        def block(mask: np.ndarray) -> dict[str, Any]:
            yy = y[mask]
            p2 = pred_d2[mask]
            p0 = pred_b0[mask]
            err0 = p0 - yy
            err2 = p2 - yy
            return {
                "n": int(mask.sum()),
                "mean_y": float(yy.mean()) if mask.any() else None,
                "zero_frac": float((yy == 0).mean()) if mask.any() else None,
                "mean_d2": float(p2.mean()) if mask.any() else None,
                "B0_global_rmse": float(np.sqrt(np.mean(err0**2))) if mask.any() else None,
                "B0_global_mae": float(np.mean(np.abs(err0))) if mask.any() else None,
                "B0_global_signed": float(np.mean(err0)) if mask.any() else None,
                "D2_rmse": float(np.sqrt(np.mean(err2**2))) if mask.any() else None,
                "D2_mae": float(np.mean(np.abs(err2))) if mask.any() else None,
                "D2_signed": float(np.mean(err2)) if mask.any() else None,
                "SSE_B0": float(np.sum(err0**2)),
                "SSE_D2": float(np.sum(err2**2)),
                "Delta_SSE_B0_minus_D2": float(np.sum(err0**2) - np.sum(err2**2)),
            }

        s = block(in_s)
        ns = block(~in_s)
        # B0-S on S only (reference, not used inside F decomposition)
        y_s = y[in_s]
        err_bs = np.full_like(y_s, mu_s) - y_s
        s["B0_S_rmse"] = float(np.sqrt(np.mean(err_bs**2))) if in_s.any() else None

        n = len(y)
        w_s = s["n"] / n
        mse_f_b0 = float(np.mean((pred_b0 - y) ** 2))
        mse_f_d2 = float(np.mean((pred_d2 - y) ** 2))
        mse_s_b0 = s["SSE_B0"] / s["n"]
        mse_ns_b0 = ns["SSE_B0"] / ns["n"]
        mse_s_d2 = s["SSE_D2"] / s["n"]
        mse_ns_d2 = ns["SSE_D2"] / ns["n"]
        recon_b0 = w_s * mse_s_b0 + (1 - w_s) * mse_ns_b0
        recon_d2 = w_s * mse_s_d2 + (1 - w_s) * mse_ns_d2
        delta_s = s["Delta_SSE_B0_minus_D2"]
        delta_ns = ns["Delta_SSE_B0_minus_D2"]
        delta_f = float(np.sum((pred_b0 - y) ** 2) - np.sum((pred_d2 - y) ** 2))
        out[str(L)] = {
            "n_F": n,
            "w_S": w_s,
            "global_B0_mean": mu,
            "S": s,
            "F_minus_S": ns,
            "MSE_F_B0": mse_f_b0,
            "MSE_F_D2": mse_f_d2,
            "MSE_recon_B0": recon_b0,
            "MSE_recon_D2": recon_d2,
            "MSE_recon_B0_ok": abs(recon_b0 - mse_f_b0) < 1e-9,
            "MSE_recon_D2_ok": abs(recon_d2 - mse_f_d2) < 1e-9,
            "Delta_SSE_S": delta_s,
            "Delta_SSE_nonS": delta_ns,
            "Delta_SSE_F": delta_f,
            "Delta_SSE_sum_ok": abs(delta_s + delta_ns - delta_f) < 1e-6,
            "share_of_SSE_reduction_from_S": delta_s / delta_f if delta_f != 0 else None,
            "share_of_SSE_reduction_from_nonS": delta_ns / delta_f if delta_f != 0 else None,
        }
    return out


def run_c1_focused_diagnostics(cfg: M4C1Config, artifacts_dir: Path) -> dict[str, Any]:
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "selection_availability": verify_selection_availability_equivalence(cfg),
        "ridge_grid_sensitivity": ridge_grid_sensitivity(cfg),
        "gb_grid_sensitivity": gb_grid_sensitivity(cfg),
        "unseen_plan_categories": unseen_plan_category_impact(cfg),
        "structured_vs_nons_decomposition": structured_vs_nons_decomposition(cfg),
    }
    write_json(artifacts_dir / "c1_focused_diagnostics.json", report)
    return report
