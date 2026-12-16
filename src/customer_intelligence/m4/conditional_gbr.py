"""D2-R and S2a/S2b HistGradientBoosting grids with scenario conditioning."""

from __future__ import annotations

import itertools
import time
import warnings
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from customer_intelligence.m4.features import (
    BOOLEAN_FEATURES,
    CATEGORICAL_FEATURES,
    GB_PREDICTOR_NAMES,
    NUMERIC_FEATURES,
    TERNARY_FEATURES,
)
from customer_intelligence.m4.metrics import monetary_metrics, project_nonnegative, projection_diagnostics
from customer_intelligence.m4.preprocess_gb import GBPreprocessor
from customer_intelligence.m4.scenarios import (
    s2a_weights_from_S,
    s2b_weights_from_S,
    verify_s2b_weights,
)
from customer_intelligence.m4.selection import select_gb_index
from customer_intelligence.m4.renewal import residual_max_day


def expand_gb_grid(grid_cfg: dict[str, list]) -> list[dict[str, Any]]:
    keys = ["max_iter", "max_leaf_nodes", "min_samples_leaf", "l2_regularization"]
    values = [list(grid_cfg[k]) for k in keys]
    out = [dict(zip(keys, combo)) for combo in itertools.product(*values)]
    if len(out) != 16:
        raise RuntimeError(f"Expected 16 GB configs, got {len(out)}")
    return out


def _fit_one(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    *,
    cfg: dict[str, Any],
    learning_rate: float,
    max_bins: int,
    random_state: int,
    cat_idx: list[int],
) -> tuple[HistGradientBoostingRegressor, list[str], float, int]:
    warn_msgs: list[str] = []
    t0 = time.perf_counter()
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
    return model, warn_msgs, runtime, n_iter


def run_d2r_grid(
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
    """Direct H180 GB on R without scenario features (same architecture as D2)."""
    from customer_intelligence.m4.gbr import run_gb_grid

    return run_gb_grid(
        train,
        val,
        grid_cfg=grid_cfg,
        learning_rate=learning_rate,
        max_bins=max_bins,
        random_state=random_state,
        rtol=rtol,
        atol=atol,
    )


def _scenario_preprocessor(extra_cat: str, max_bins: int) -> GBPreprocessor:
    names = list(GB_PREDICTOR_NAMES) + [extra_cat]
    cats = list(CATEGORICAL_FEATURES) + list(BOOLEAN_FEATURES) + list(TERNARY_FEATURES) + [extra_cat]
    return GBPreprocessor(
        numeric_cols=list(NUMERIC_FEATURES),
        categorical_cols=cats,
        predictor_names=names,
        max_bins=max_bins,
    )


def run_s2a_grid(
    train: pd.DataFrame,
    val: pd.DataFrame,
    S_val_full: np.ndarray,
    *,
    grid_cfg: dict[str, list],
    learning_rate: float,
    max_bins: int,
    random_state: int,
    rtol: float,
    atol: float,
) -> dict[str, Any]:
    """Train m(X,Z); select by marginalized validation RMSE on R using Full S(D)."""
    L = int(train["landmark_days"].iloc[0])
    D = residual_max_day(L)
    y_train = train["remaining_payments_ntd"].to_numpy(dtype=float)
    y_val = val["remaining_payments_ntd"].to_numpy(dtype=float)
    months = val["acquisition_month"].to_numpy()
    y_tot = val["total_h180_payments_ntd"].to_numpy(dtype=float)
    obs = val["observed_payments_ntd"].to_numpy(dtype=float)

    prep = _scenario_preprocessor("scenario_Z", max_bins)
    X_train, _ = prep.fit(train).transform(train)
    cat_idx = prep.categorical_feature_indices_

    # Build validation matrices for Z=0 and Z=1 without using observed Z
    val0 = val.copy()
    val0["scenario_Z"] = 0
    val1 = val.copy()
    val1["scenario_Z"] = 1
    X_val0, _ = prep.transform(val0)
    X_val1, _ = prep.transform(val1)

    sD = S_val_full[:, D]
    p0 = 1.0 - sD
    p1 = sD

    candidates: list[dict[str, Any]] = []
    models: dict[str, HistGradientBoostingRegressor] = {}
    for cfg in expand_gb_grid(grid_cfg):
        cfg_id = (
            f"s2a_L{L}_iter{cfg['max_iter']}_leaf{cfg['max_leaf_nodes']}"
            f"_min{cfg['min_samples_leaf']}_l2{cfg['l2_regularization']}"
        )
        model, warn_msgs, runtime, n_iter = _fit_one(
            X_train,
            y_train,
            X_val0,
            cfg=cfg,
            learning_rate=learning_rate,
            max_bins=max_bins,
            random_state=random_state,
            cat_idx=cat_idx,
        )
        m0 = project_nonnegative(model.predict(X_val0))
        m1 = project_nonnegative(model.predict(X_val1))
        yhat = p1 * m1 + p0 * m0
        # Diagnostic: conditional RMSE using actual validation Z (not for selection)
        z_obs = val["scenario_Z"].to_numpy(dtype=int)
        m_obs = np.where(z_obs == 1, m1, m0)
        cond_rmse = float(np.sqrt(np.mean((m_obs - y_val) ** 2)))
        va = monetary_metrics(
            y_val, yhat, y_total=y_tot, observed=obs, acquisition_month=months
        )
        entry = {
            "config_id": cfg_id,
            **{k: cfg[k] for k in cfg},
            "learning_rate": learning_rate,
            "max_bins": max_bins,
            "early_stopping": False,
            "random_state": random_state,
            "n_iter_actual": n_iter,
            "projected_validation_rmse": va["rmse"],
            "validation_mae": va["mae"],
            "validation_mean_signed_error": va["mean_signed_error"],
            "conditional_on_observed_Z_rmse_diagnostic": cond_rmse,
            "runtime_seconds": float(runtime),
            "warnings": warn_msgs,
            "validation_metrics_projected": va,
            "projection_diagnostics": projection_diagnostics(y_val, yhat),
        }
        candidates.append(entry)
        models[cfg_id] = model

    sel_i = select_gb_index(candidates, rtol=rtol, atol=atol)
    selected = candidates[sel_i]
    # Persist selected conditional preds
    model = models[selected["config_id"]]
    m0 = project_nonnegative(model.predict(X_val0))
    m1 = project_nonnegative(model.predict(X_val1))
    yhat = p1 * m1 + p0 * m0
    return {
        "preprocessor": prep,
        "candidates": candidates,
        "selected_index": sel_i,
        "selected": selected,
        "models": models,
        "m0": m0,
        "m1": m1,
        "yhat": yhat,
        "sD": sD,
        "preprocessor_dict": prep.to_dict(),
    }


def run_s2b_grid(
    train: pd.DataFrame,
    val: pd.DataFrame,
    S_val_full: np.ndarray,
    *,
    grid_cfg: dict[str, list],
    learning_rate: float,
    max_bins: int,
    random_state: int,
    rtol: float,
    atol: float,
) -> dict[str, Any]:
    L = int(train["landmark_days"].iloc[0])
    K = 5 if L == 30 else 4
    y_train = train["remaining_payments_ntd"].to_numpy(dtype=float)
    y_val = val["remaining_payments_ntd"].to_numpy(dtype=float)
    months = val["acquisition_month"].to_numpy()
    y_tot = val["total_h180_payments_ntd"].to_numpy(dtype=float)
    obs = val["observed_payments_ntd"].to_numpy(dtype=float)

    prep = _scenario_preprocessor("scenario_k", max_bins)
    X_train, _ = prep.fit(train).transform(train)
    cat_idx = prep.categorical_feature_indices_

    X_by_k = []
    for k in range(1, K + 1):
        vk = val.copy()
        vk["scenario_k"] = k
        Xk, _ = prep.transform(vk)
        X_by_k.append(Xk)

    n = len(val)
    pi = np.zeros((n, K), dtype=float)
    weight_checks_ok = True
    for i in range(n):
        pi[i] = s2b_weights_from_S(S_val_full[i], L)
        chk = verify_s2b_weights(pi[i], S_val_full[i], L)
        if not chk["ok"]:
            weight_checks_ok = False
            raise RuntimeError(f"S2b weight integrity failed at row {i}: {chk}")

    candidates: list[dict[str, Any]] = []
    models: dict[str, HistGradientBoostingRegressor] = {}
    for cfg in expand_gb_grid(grid_cfg):
        cfg_id = (
            f"s2b_L{L}_iter{cfg['max_iter']}_leaf{cfg['max_leaf_nodes']}"
            f"_min{cfg['min_samples_leaf']}_l2{cfg['l2_regularization']}"
        )
        model, warn_msgs, runtime, n_iter = _fit_one(
            X_train,
            y_train,
            X_by_k[0],
            cfg=cfg,
            learning_rate=learning_rate,
            max_bins=max_bins,
            random_state=random_state,
            cat_idx=cat_idx,
        )
        m_k = np.column_stack(
            [project_nonnegative(model.predict(X_by_k[j])) for j in range(K)]
        )
        yhat = np.sum(pi * m_k, axis=1)
        k_obs = val["scenario_k"].to_numpy(dtype=int)
        m_obs = m_k[np.arange(n), k_obs - 1]
        cond_rmse = float(np.sqrt(np.mean((m_obs - y_val) ** 2)))
        va = monetary_metrics(
            y_val, yhat, y_total=y_tot, observed=obs, acquisition_month=months
        )
        entry = {
            "config_id": cfg_id,
            **{k: cfg[k] for k in cfg},
            "learning_rate": learning_rate,
            "max_bins": max_bins,
            "early_stopping": False,
            "random_state": random_state,
            "n_iter_actual": n_iter,
            "projected_validation_rmse": va["rmse"],
            "validation_mae": va["mae"],
            "validation_mean_signed_error": va["mean_signed_error"],
            "conditional_on_observed_k_rmse_diagnostic": cond_rmse,
            "runtime_seconds": float(runtime),
            "warnings": warn_msgs,
            "validation_metrics_projected": va,
            "projection_diagnostics": projection_diagnostics(y_val, yhat),
        }
        candidates.append(entry)
        models[cfg_id] = model

    sel_i = select_gb_index(candidates, rtol=rtol, atol=atol)
    selected = candidates[sel_i]
    model = models[selected["config_id"]]
    m_k = np.column_stack(
        [project_nonnegative(model.predict(X_by_k[j])) for j in range(K)]
    )
    yhat = np.sum(pi * m_k, axis=1)
    return {
        "preprocessor": prep,
        "candidates": candidates,
        "selected_index": sel_i,
        "selected": selected,
        "models": models,
        "m_k": m_k,
        "pi": pi,
        "yhat": yhat,
        "weight_checks_ok": weight_checks_ok,
        "preprocessor_dict": prep.to_dict(),
        "K": K,
    }


def marginalize_s2a(
    model: HistGradientBoostingRegressor,
    prep: GBPreprocessor,
    frame: pd.DataFrame,
    S: np.ndarray | None,
    *,
    km_curve: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Operational S2a inference: never uses observed scenario_Z."""
    L = int(frame["landmark_days"].iloc[0])
    D = residual_max_day(L)
    f0 = frame.copy()
    f0["scenario_Z"] = 0
    f1 = frame.copy()
    f1["scenario_Z"] = 1
    # Drop outcome columns if present — leakage guard for callers
    m0 = project_nonnegative(model.predict(prep.transform(f0)[0]))
    m1 = project_nonnegative(model.predict(prep.transform(f1)[0]))
    if km_curve is not None:
        sD = np.full(len(frame), float(km_curve[D]))
    else:
        assert S is not None
        sD = S[:, D]
    yhat = sD * m1 + (1.0 - sD) * m0
    return {"m0": m0, "m1": m1, "sD": sD, "yhat": yhat}


def marginalize_s2b(
    model: HistGradientBoostingRegressor,
    prep: GBPreprocessor,
    frame: pd.DataFrame,
    S: np.ndarray | None,
    *,
    km_curve: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    L = int(frame["landmark_days"].iloc[0])
    K = 5 if L == 30 else 4
    m_cols = []
    for k in range(1, K + 1):
        fk = frame.copy()
        fk["scenario_k"] = k
        m_cols.append(project_nonnegative(model.predict(prep.transform(fk)[0])))
    m_k = np.column_stack(m_cols)
    n = len(frame)
    pi = np.zeros((n, K), dtype=float)
    for i in range(n):
        if km_curve is not None:
            pi[i] = s2b_weights_from_S(km_curve, L)
        else:
            assert S is not None
            pi[i] = s2b_weights_from_S(S[i], L)
    yhat = np.sum(pi * m_k, axis=1)
    return {"m_k": m_k, "pi": pi, "yhat": yhat}
