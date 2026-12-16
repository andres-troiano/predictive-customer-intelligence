"""D3 two-part HistGradientBoosting monetary model."""

from __future__ import annotations

import time
import warnings
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

from customer_intelligence.m4.gbr import expand_gb_grid
from customer_intelligence.m4.metrics import monetary_metrics, project_nonnegative, projection_diagnostics
from customer_intelligence.m4.preprocess_gb import GBPreprocessor
from customer_intelligence.m4.selection import select_gb_index


def positive_class_proba(model: HistGradientBoostingClassifier, X: np.ndarray) -> np.ndarray:
    """Extract P(Z=1) using explicit class ordering."""
    classes = list(model.classes_)
    if 1 not in classes and True not in classes:
        raise RuntimeError(f"Positive class 1 not in classifier classes_: {classes}")
    pos = 1 if 1 in classes else True
    idx = classes.index(pos)
    proba = model.predict_proba(X)[:, idx]
    if not np.isfinite(proba).all():
        raise RuntimeError("Non-finite predicted probabilities")
    if (proba < -1e-12).any() or (proba > 1 + 1e-12).any():
        raise RuntimeError("Probabilities outside [0,1]")
    return np.clip(proba, 0.0, 1.0)


def equal_mass_calibration(
    y_true: np.ndarray,
    p_hat: np.ndarray,
    *,
    n_groups: int = 10,
) -> list[dict[str, Any]]:
    """Approx. equal-mass groups; keep identical prediction ties intact."""
    order = np.argsort(p_hat, kind="mergesort")
    y = y_true[order]
    p = p_hat[order]
    n = len(p)
    if n == 0:
        return []
    target = n / n_groups
    groups: list[dict[str, Any]] = []
    start = 0
    while start < n and len(groups) < n_groups:
        # Desired end
        end = min(n, int(round((len(groups) + 1) * target)))
        end = max(end, start + 1)
        # Extend to include full tied atom at boundary
        while end < n and p[end] == p[end - 1]:
            end += 1
        # If last groups would be empty, absorb remainder
        if len(groups) == n_groups - 1:
            end = n
        sl = slice(start, end)
        yy = y[sl]
        pp = p[sl]
        groups.append(
            {
                "group": len(groups) + 1,
                "n": int(end - start),
                "mean_predicted": float(pp.mean()),
                "observed_rate": float(yy.mean()),
                "gap": float(pp.mean() - yy.mean()),
            }
        )
        start = end
    return groups


def run_twopart_grid(
    train: pd.DataFrame,
    val: pd.DataFrame,
    *,
    grid_cfg: dict[str, list],
    learning_rate: float,
    max_bins: int,
    random_state: int,
    rtol: float,
    atol: float,
) -> dict[str, Any]:
    y_train = train["remaining_payments_ntd"].to_numpy(dtype=float)
    y_val = val["remaining_payments_ntd"].to_numpy(dtype=float)
    z_train = (y_train > 0).astype(int)
    L = int(train["landmark_days"].iloc[0])

    # Classifier prep on full F train
    clf_prep = GBPreprocessor(max_bins=max_bins)
    X_train_clf, _ = clf_prep.fit(train).transform(train)
    X_val_clf, unseen_clf = clf_prep.transform(val)
    cat_idx = clf_prep.categorical_feature_indices_

    # Positive regressor prep on Y>0 train only
    train_pos = train.loc[y_train > 0].copy()
    y_train_pos = train_pos["remaining_payments_ntd"].to_numpy(dtype=float)
    reg_prep = GBPreprocessor(max_bins=max_bins)
    X_train_reg, _ = reg_prep.fit(train_pos).transform(train_pos)
    X_val_reg, unseen_reg = reg_prep.transform(val)

    configs = expand_gb_grid(grid_cfg)
    candidates: list[dict[str, Any]] = []
    artifacts: dict[str, dict[str, Any]] = {}

    for cfg in configs:
        cfg_id = (
            f"d3_L{L}_iter{cfg['max_iter']}_leaf{cfg['max_leaf_nodes']}"
            f"_min{cfg['min_samples_leaf']}_l2{cfg['l2_regularization']}"
        )
        t0 = time.perf_counter()
        warn_msgs: list[str] = []
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            clf = HistGradientBoostingClassifier(
                loss="log_loss",
                learning_rate=learning_rate,
                max_iter=int(cfg["max_iter"]),
                max_leaf_nodes=int(cfg["max_leaf_nodes"]),
                min_samples_leaf=int(cfg["min_samples_leaf"]),
                l2_regularization=float(cfg["l2_regularization"]),
                max_bins=max_bins,
                early_stopping=False,
                categorical_features=cat_idx,
                random_state=random_state,
                class_weight=None,
            )
            clf.fit(X_train_clf, z_train)
            reg = HistGradientBoostingRegressor(
                loss="squared_error",
                learning_rate=learning_rate,
                max_iter=int(cfg["max_iter"]),
                max_leaf_nodes=int(cfg["max_leaf_nodes"]),
                min_samples_leaf=int(cfg["min_samples_leaf"]),
                l2_regularization=float(cfg["l2_regularization"]),
                max_bins=max_bins,
                early_stopping=False,
                categorical_features=reg_prep.categorical_feature_indices_,
                random_state=random_state,
            )
            reg.fit(X_train_reg, y_train_pos)
            for w in caught:
                warn_msgs.append(str(w.message))
        runtime = time.perf_counter() - t0

        q_hat = positive_class_proba(clf, X_val_clf)
        m_raw = reg.predict(X_val_reg)
        m_pos = project_nonnegative(m_raw)
        y_hat = q_hat * m_pos
        # No probability thresholding
        va = monetary_metrics(
            y_val,
            y_hat,
            y_total=val["total_h180_payments_ntd"].to_numpy(dtype=float),
            observed=val["observed_payments_ntd"].to_numpy(dtype=float),
            acquisition_month=val["acquisition_month"].to_numpy(),
        )
        entry = {
            "config_id": cfg_id,
            **{k: cfg[k] for k in cfg},
            "learning_rate": learning_rate,
            "max_bins": max_bins,
            "early_stopping": False,
            "random_state": random_state,
            "clf_n_iter": int(getattr(clf, "n_iter_", cfg["max_iter"])),
            "reg_n_iter": int(getattr(reg, "n_iter_", cfg["max_iter"])),
            "projected_validation_rmse": va["rmse"],
            "validation_mae": va["mae"],
            "validation_mean_signed_error": va["mean_signed_error"],
            "runtime_seconds": float(runtime),
            "warnings": warn_msgs,
            "validation_metrics_projected": va,
        }
        candidates.append(entry)
        artifacts[cfg_id] = {"clf": clf, "reg": reg, "q_hat": q_hat, "m_raw": m_raw, "y_hat": y_hat}

    sel_i = select_gb_index(candidates, rtol=rtol, atol=atol)
    selected = candidates[sel_i]
    sel_art = artifacts[selected["config_id"]]

    # Component diagnostics for selected
    q_hat = sel_art["q_hat"]
    m_raw = sel_art["m_raw"]
    m_pos = project_nonnegative(m_raw)
    z_val = (y_val > 0).astype(int)
    q_bar = float(z_train.mean())
    m_bar = float(y_train_pos.mean())
    mean_train = float(y_train.mean())
    decomp_ok = abs(q_bar * m_bar - mean_train) < 1e-9

    clf_metrics = {
        "train_positive_rate": q_bar,
        "val_positive_rate": float(z_val.mean()),
        "mean_predicted_positive_prob": float(q_hat.mean()),
        "calibration_gap_mean": float(q_hat.mean() - z_val.mean()),
        "log_loss": float(log_loss(z_val, q_hat, labels=[0, 1])),
        "brier": float(brier_score_loss(z_val, q_hat)),
        "roc_auc": float(roc_auc_score(z_val, q_hat)),
        "brier_skill_vs_train_rate": float(
            1.0 - brier_score_loss(z_val, q_hat) / brier_score_loss(z_val, np.full_like(q_hat, q_bar))
        )
        if brier_score_loss(z_val, np.full_like(q_hat, q_bar)) > 0
        else None,
        "calibration_table": equal_mass_calibration(z_val, q_hat, n_groups=10),
        "classes_": list(map(int, sel_art["clf"].classes_)),
    }

    val_pos_mask = y_val > 0
    y_val_pos = y_val[val_pos_mask]
    m_pos_on_payers = m_pos[val_pos_mask]
    m_raw_on_payers = m_raw[val_pos_mask]
    pos_base_mse = float(np.mean((m_bar - y_val_pos) ** 2)) if val_pos_mask.any() else None
    pos_metrics = monetary_metrics(y_val_pos, m_pos_on_payers, baseline_mse=pos_base_mse)
    pos_proj = projection_diagnostics(y_val_pos, m_raw_on_payers)
    positive_regression = {
        "n_train_positive": int(len(train_pos)),
        "n_val_positive": int(val_pos_mask.sum()),
        "train_positive_mean": m_bar,
        "val_positive_mean": float(y_val_pos.mean()) if val_pos_mask.any() else None,
        "mean_predicted_on_val_payers": float(m_pos_on_payers.mean()) if val_pos_mask.any() else None,
        "metrics_on_val_payers": pos_metrics,
        "projection_on_val_payers": pos_proj,
        "denominator": "validation customers with actual Y > 0 only",
    }

    return {
        "clf_preprocessor": clf_prep,
        "reg_preprocessor": reg_prep,
        "candidates": candidates,
        "selected_index": sel_i,
        "selected": selected,
        "selected_models": {"clf": sel_art["clf"], "reg": sel_art["reg"]},
        "q_hat": q_hat,
        "m_raw": m_raw,
        "m_pos": m_pos,
        "y_hat": q_hat * m_pos,
        "q_bar": q_bar,
        "m_bar": m_bar,
        "train_mean": mean_train,
        "train_mean_decomp_ok": decomp_ok,
        "classifier_diagnostics": clf_metrics,
        "positive_regression_diagnostics": positive_regression,
        "unseen_clf_validation": unseen_clf,
        "unseen_reg_validation": unseen_reg,
        "n_component_fits": 2 * len(configs),
        "clf_prep_dict": clf_prep.to_dict(),
        "reg_prep_dict": reg_prep.to_dict(),
    }


def ablation_predictions(
    q_hat: np.ndarray,
    m_pos: np.ndarray,
    *,
    q_bar: float,
    m_bar: float,
) -> dict[str, np.ndarray]:
    return {
        "historical_mean": np.full_like(q_hat, q_bar * m_bar, dtype=float),
        "occurrence_only": q_hat * m_bar,
        "amount_only": np.full_like(q_hat, q_bar, dtype=float) * m_pos,
        "full_twopart": q_hat * m_pos,
    }
