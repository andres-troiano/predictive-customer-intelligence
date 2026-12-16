"""D1 Ridge regression grid for M4.C1."""

from __future__ import annotations

import time
import warnings
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from customer_intelligence.m4.metrics import monetary_metrics, project_nonnegative, projection_diagnostics
from customer_intelligence.m4.preprocess_ridge import RidgePreprocessor
from customer_intelligence.m4.selection import select_ridge_index


def run_ridge_grid(
    train: pd.DataFrame,
    val: pd.DataFrame,
    *,
    lambdas: list[float],
    solver: str,
    rtol: float,
    atol: float,
) -> dict[str, Any]:
    y_train = train["remaining_payments_ntd"].to_numpy(dtype=float)
    y_val = val["remaining_payments_ntd"].to_numpy(dtype=float)
    n_fit = int(len(train))

    prep = RidgePreprocessor()
    X_train = prep.fit(train).transform(train)
    X_val = prep.transform(val)
    unseen = dict(prep.unseen_counts_)

    candidates: list[dict[str, Any]] = []
    models: dict[str, Ridge] = {}

    for i, lam in enumerate(lambdas):
        alpha = float(n_fit * lam)
        cfg_id = f"ridge_L{int(train['landmark_days'].iloc[0])}_lam_{lam:g}"
        t0 = time.perf_counter()
        warn_msgs: list[str] = []
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            model = Ridge(alpha=alpha, fit_intercept=True, solver=solver)
            model.fit(X_train, y_train)
            for w in caught:
                warn_msgs.append(str(w.message))
        runtime = time.perf_counter() - t0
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
            "lambda": float(lam),
            "alpha": alpha,
            "n_fit": n_fit,
            "n_features": int(X_train.shape[1]),
            "solver": solver,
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

    sel_i = select_ridge_index(candidates, rtol=rtol, atol=atol)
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
    }


def predict_ridge(
    model: Ridge,
    prep: RidgePreprocessor,
    frame: pd.DataFrame,
) -> np.ndarray:
    X = prep.transform(frame)
    return model.predict(X)
