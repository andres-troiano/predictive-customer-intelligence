"""D2 HistGradientBoostingRegressor grid for M4.C1."""

from __future__ import annotations

import itertools
import time
import warnings
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from customer_intelligence.m4.metrics import monetary_metrics, project_nonnegative, projection_diagnostics
from customer_intelligence.m4.preprocess_gb import GBPreprocessor
from customer_intelligence.m4.selection import select_gb_index


def expand_gb_grid(grid_cfg: dict[str, list]) -> list[dict[str, Any]]:
    keys = ["max_iter", "max_leaf_nodes", "min_samples_leaf", "l2_regularization"]
    values = [list(grid_cfg[k]) for k in keys]
    out = []
    for combo in itertools.product(*values):
        out.append(dict(zip(keys, combo)))
    if len(out) != 16:
        raise RuntimeError(f"Expected 16 GB configs, got {len(out)}")
    return out


def run_gb_grid(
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
    L = int(train["landmark_days"].iloc[0])

    prep = GBPreprocessor(max_bins=max_bins)
    X_train, _ = prep.fit(train).transform(train)
    X_val, unseen = prep.transform(val)
    cat_idx = prep.categorical_feature_indices_

    candidates: list[dict[str, Any]] = []
    models: dict[str, HistGradientBoostingRegressor] = {}
    configs = expand_gb_grid(grid_cfg)

    for cfg in configs:
        cfg_id = (
            f"gbr_L{L}_iter{cfg['max_iter']}_leaf{cfg['max_leaf_nodes']}"
            f"_min{cfg['min_samples_leaf']}_l2{cfg['l2_regularization']}"
        )
        t0 = time.perf_counter()
        warn_msgs: list[str] = []
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            model = HistGradientBoostingRegressor(
                loss="squared_error",
                learning_rate=learning_rate,
                max_iter=int(cfg["max_iter"]),
                max_leaf_nodes=int(cfg["max_leaf_nodes"]),
                min_samples_leaf=int(cfg["min_samples_leaf"]),
                l2_regularization=float(cfg["l2_regularization"]),
                max_bins=max_bins,
                early_stopping=False,
                categorical_features=cat_idx,
                random_state=random_state,
            )
            model.fit(X_train, y_train)
            for w in caught:
                warn_msgs.append(str(w.message))
        runtime = time.perf_counter() - t0

        n_iter = int(getattr(model, "n_iter_", cfg["max_iter"]))
        if bool(getattr(model, "stop_iter_", None)):
            # older attrs; ensure no early stop
            pass
        if n_iter < int(cfg["max_iter"]):
            # With early_stopping=False, sklearn should run full max_iter
            warn_msgs.append(f"n_iter_={n_iter} < max_iter={cfg['max_iter']}")

        raw_tr = model.predict(X_train)
        raw_va = model.predict(X_val)
        scored_va = project_nonnegative(raw_va)
        tr_m = monetary_metrics(y_train, project_nonnegative(raw_tr))
        va_raw = monetary_metrics(y_val, raw_va)
        va_proj = monetary_metrics(
            y_val,
            scored_va,
            y_total=val["total_h180_payments_ntd"].to_numpy(dtype=float),
            observed=val["observed_payments_ntd"].to_numpy(dtype=float),
            acquisition_month=val["acquisition_month"].to_numpy(),
        )
        proj_diag = projection_diagnostics(y_val, raw_va)
        entry = {
            "config_id": cfg_id,
            **{k: cfg[k] for k in cfg},
            "learning_rate": learning_rate,
            "max_bins": max_bins,
            "early_stopping": False,
            "random_state": random_state,
            "n_iter_actual": n_iter,
            "training_rmse_projected": tr_m["rmse"],
            "raw_validation_rmse": va_raw["rmse"],
            "projected_validation_rmse": va_proj["rmse"],
            "validation_mae": va_proj["mae"],
            "validation_mean_signed_error": va_proj["mean_signed_error"],
            "negative_prediction_rate": proj_diag["negative_rate"],
            "runtime_seconds": float(runtime),
            "warnings": warn_msgs,
            "validation_metrics_projected": va_proj,
            "projection_diagnostics": proj_diag,
        }
        candidates.append(entry)
        models[cfg_id] = model

    sel_i = select_gb_index(candidates, rtol=rtol, atol=atol)
    selected = candidates[sel_i]
    return {
        "preprocessor": prep,
        "candidates": candidates,
        "selected_index": sel_i,
        "selected": selected,
        "models": models,
        "X_train_shape": list(X_train.shape),
        "X_val_shape": list(X_val.shape),
        "unseen_category_counts_validation": unseen,
        "preprocessor_dict": prep.to_dict(),
        "categorical_feature_indices": cat_idx,
    }


def predict_gb(
    model: HistGradientBoostingRegressor,
    prep: GBPreprocessor,
    frame: pd.DataFrame,
) -> np.ndarray:
    X, _ = prep.transform(frame)
    return model.predict(X)
