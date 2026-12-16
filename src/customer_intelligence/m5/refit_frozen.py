"""Single-configuration frozen refit helpers (no grid search / reselection)."""

from __future__ import annotations

import time
import warnings
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import Ridge

from customer_intelligence.m4.conditional_gbr import _fit_one, _scenario_preprocessor
from customer_intelligence.m4.features import (
    CATEGORICAL_FEATURES,
    BOOLEAN_FEATURES,
    GB_PREDICTOR_NAMES_H150,
    TERNARY_FEATURES_H150,
)
from customer_intelligence.m4.metrics import project_nonnegative
from customer_intelligence.m4.preprocess_gb import GBPreprocessor
from customer_intelligence.m4.preprocess_ridge import RidgePreprocessor
from customer_intelligence.m4.twopart import positive_class_proba


def _require_keys(cfg: dict[str, Any], keys: list[str], *, label: str) -> None:
    for k in keys:
        if k not in cfg:
            raise RuntimeError(f"{label}: missing required hyperparameter {k}")
        # Explicit None is forbidden; 0 / 0.0 / False are valid
        if cfg[k] is None:
            raise RuntimeError(f"{label}: hyperparameter {k} is None (zeros must be explicit)")


def fit_ridge_frozen(
    train: pd.DataFrame,
    *,
    lam: float,
    solver: str,
    target_col: str = "remaining_payments_ntd",
) -> dict[str, Any]:
    y = train[target_col].to_numpy(dtype=float)
    n_fit = int(len(train))
    alpha = float(n_fit * lam)
    prep = RidgePreprocessor()
    X = prep.fit(train).transform(train)
    t0 = time.perf_counter()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model = Ridge(alpha=alpha, fit_intercept=True, solver=solver)
        model.fit(X, y)
        warn_msgs = [str(w.message) for w in caught]
    return {
        "preprocessor": prep,
        "model": model,
        "lambda": float(lam),
        "alpha": alpha,
        "n_fit": n_fit,
        "n_features": int(X.shape[1]),
        "solver": solver,
        "runtime_seconds": float(time.perf_counter() - t0),
        "warnings": warn_msgs,
        "coef_finite": bool(np.isfinite(model.coef_).all()) and bool(np.isfinite(model.intercept_)),
        "preprocessor_dict": prep.to_dict(),
    }


def fit_gb_frozen(
    train: pd.DataFrame,
    *,
    cfg: dict[str, Any],
    target_col: str = "remaining_payments_ntd",
    preprocessor: GBPreprocessor | None = None,
) -> dict[str, Any]:
    _require_keys(
        cfg,
        [
            "max_iter",
            "max_leaf_nodes",
            "min_samples_leaf",
            "l2_regularization",
            "learning_rate",
            "max_bins",
            "random_state",
        ],
        label="GB",
    )
    y = train[target_col].to_numpy(dtype=float)
    prep = preprocessor or GBPreprocessor(max_bins=int(cfg["max_bins"]))
    X, _ = prep.fit(train).transform(train)
    cat_idx = prep.categorical_feature_indices_
    t0 = time.perf_counter()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model = HistGradientBoostingRegressor(
            loss="squared_error",
            learning_rate=float(cfg["learning_rate"]),
            max_iter=int(cfg["max_iter"]),
            max_leaf_nodes=int(cfg["max_leaf_nodes"]),
            min_samples_leaf=int(cfg["min_samples_leaf"]),
            l2_regularization=float(cfg["l2_regularization"]),
            max_bins=int(cfg["max_bins"]),
            early_stopping=False,
            categorical_features=cat_idx,
            random_state=int(cfg["random_state"]),
        )
        model.fit(X, y)
        warn_msgs = [str(w.message) for w in caught]
    n_iter = int(getattr(model, "n_iter_", cfg["max_iter"]))
    return {
        "preprocessor": prep,
        "model": model,
        "config": {**cfg, "early_stopping": False, "l2_regularization": float(cfg["l2_regularization"])},
        "n_fit": int(len(train)),
        "n_iter_actual": n_iter,
        "runtime_seconds": float(time.perf_counter() - t0),
        "warnings": warn_msgs,
        "preprocessor_dict": prep.to_dict(),
        "categorical_feature_indices": cat_idx,
    }


def fit_twopart_frozen(
    train: pd.DataFrame,
    *,
    cfg: dict[str, Any],
) -> dict[str, Any]:
    _require_keys(
        cfg,
        [
            "max_iter",
            "max_leaf_nodes",
            "min_samples_leaf",
            "l2_regularization",
            "learning_rate",
            "max_bins",
            "random_state",
        ],
        label="D3",
    )
    y = train["remaining_payments_ntd"].to_numpy(dtype=float)
    z = (y > 0).astype(int)
    train_pos = train.loc[y > 0].copy()
    y_pos = train_pos["remaining_payments_ntd"].to_numpy(dtype=float)

    clf_prep = GBPreprocessor(max_bins=int(cfg["max_bins"]))
    X_clf, _ = clf_prep.fit(train).transform(train)
    reg_prep = GBPreprocessor(max_bins=int(cfg["max_bins"]))
    X_reg, _ = reg_prep.fit(train_pos).transform(train_pos)

    t0 = time.perf_counter()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        clf = HistGradientBoostingClassifier(
            loss="log_loss",
            learning_rate=float(cfg["learning_rate"]),
            max_iter=int(cfg["max_iter"]),
            max_leaf_nodes=int(cfg["max_leaf_nodes"]),
            min_samples_leaf=int(cfg["min_samples_leaf"]),
            l2_regularization=float(cfg["l2_regularization"]),
            max_bins=int(cfg["max_bins"]),
            early_stopping=False,
            categorical_features=clf_prep.categorical_feature_indices_,
            random_state=int(cfg["random_state"]),
            class_weight=None,
        )
        clf.fit(X_clf, z)
        reg = HistGradientBoostingRegressor(
            loss="squared_error",
            learning_rate=float(cfg["learning_rate"]),
            max_iter=int(cfg["max_iter"]),
            max_leaf_nodes=int(cfg["max_leaf_nodes"]),
            min_samples_leaf=int(cfg["min_samples_leaf"]),
            l2_regularization=float(cfg["l2_regularization"]),
            max_bins=int(cfg["max_bins"]),
            early_stopping=False,
            categorical_features=reg_prep.categorical_feature_indices_,
            random_state=int(cfg["random_state"]),
        )
        reg.fit(X_reg, y_pos)
        warn_msgs = [str(w.message) for w in caught]

    q_bar = float(z.mean())
    m_bar = float(y_pos.mean()) if len(y_pos) else float("nan")
    return {
        "clf_preprocessor": clf_prep,
        "reg_preprocessor": reg_prep,
        "clf": clf,
        "reg": reg,
        "config": {**cfg, "early_stopping": False, "l2_regularization": float(cfg["l2_regularization"])},
        "n_fit": int(len(train)),
        "n_positive": int(len(train_pos)),
        "q_bar": q_bar,
        "m_bar": m_bar,
        "train_mean_decomp_ok": bool(abs(q_bar * m_bar - float(y.mean())) < 1e-9),
        "clf_n_iter": int(getattr(clf, "n_iter_", cfg["max_iter"])),
        "reg_n_iter": int(getattr(reg, "n_iter_", cfg["max_iter"])),
        "runtime_seconds": float(time.perf_counter() - t0),
        "warnings": warn_msgs,
        "clf_prep_dict": clf_prep.to_dict(),
        "reg_prep_dict": reg_prep.to_dict(),
    }


def predict_twopart(
    clf: HistGradientBoostingClassifier,
    reg: HistGradientBoostingRegressor,
    clf_prep: GBPreprocessor,
    reg_prep: GBPreprocessor,
    frame: pd.DataFrame,
) -> dict[str, np.ndarray]:
    Xc, _ = clf_prep.transform(frame)
    Xr, _ = reg_prep.transform(frame)
    q = positive_class_proba(clf, Xc)
    m_raw = reg.predict(Xr)
    m_pos = project_nonnegative(m_raw)
    return {"q": q, "m_raw": m_raw, "m_pos": m_pos, "yhat": q * m_pos}


def fit_d2150_frozen(train: pd.DataFrame, *, cfg: dict[str, Any]) -> dict[str, Any]:
    _require_keys(
        cfg,
        [
            "max_iter",
            "max_leaf_nodes",
            "min_samples_leaf",
            "l2_regularization",
            "learning_rate",
            "max_bins",
            "random_state",
        ],
        label="D2-150",
    )
    prep = GBPreprocessor(
        categorical_cols=list(CATEGORICAL_FEATURES)
        + list(BOOLEAN_FEATURES)
        + list(TERNARY_FEATURES_H150),
        predictor_names=list(GB_PREDICTOR_NAMES_H150),
        max_bins=int(cfg["max_bins"]),
    )
    return fit_gb_frozen(train, cfg=cfg, target_col="y_early", preprocessor=prep)


def fit_s2a_frozen(train: pd.DataFrame, *, cfg: dict[str, Any]) -> dict[str, Any]:
    """Fit conditional m(X,Z) on observed scenarios only (no survival features)."""
    _require_keys(
        cfg,
        [
            "max_iter",
            "max_leaf_nodes",
            "min_samples_leaf",
            "l2_regularization",
            "learning_rate",
            "max_bins",
            "random_state",
        ],
        label="S2a",
    )
    if "scenario_Z" not in train.columns:
        raise RuntimeError("S2a train requires observed scenario_Z")
    y = train["remaining_payments_ntd"].to_numpy(dtype=float)
    prep = _scenario_preprocessor("scenario_Z", int(cfg["max_bins"]))
    X, _ = prep.fit(train).transform(train)
    model, warn_msgs, runtime, n_iter = _fit_one(
        X,
        y,
        X,
        cfg=cfg,
        learning_rate=float(cfg["learning_rate"]),
        max_bins=int(cfg["max_bins"]),
        random_state=int(cfg["random_state"]),
        cat_idx=prep.categorical_feature_indices_,
    )
    return {
        "preprocessor": prep,
        "model": model,
        "config": {**cfg, "early_stopping": False, "l2_regularization": float(cfg["l2_regularization"])},
        "n_fit": int(len(train)),
        "n_iter_actual": n_iter,
        "runtime_seconds": float(runtime),
        "warnings": warn_msgs,
        "preprocessor_dict": prep.to_dict(),
        "scenario_counts": {
            "Z0": int((train["scenario_Z"] == 0).sum()),
            "Z1": int((train["scenario_Z"] == 1).sum()),
        },
    }


def fit_s2b_frozen(train: pd.DataFrame, *, cfg: dict[str, Any]) -> dict[str, Any]:
    _require_keys(
        cfg,
        [
            "max_iter",
            "max_leaf_nodes",
            "min_samples_leaf",
            "l2_regularization",
            "learning_rate",
            "max_bins",
            "random_state",
        ],
        label="S2b",
    )
    if "scenario_k" not in train.columns:
        raise RuntimeError("S2b train requires observed scenario_k")
    L = int(train["landmark_days"].iloc[0])
    K = 5 if L == 30 else 4
    y = train["remaining_payments_ntd"].to_numpy(dtype=float)
    prep = _scenario_preprocessor("scenario_k", int(cfg["max_bins"]))
    X, _ = prep.fit(train).transform(train)
    model, warn_msgs, runtime, n_iter = _fit_one(
        X,
        y,
        X,
        cfg=cfg,
        learning_rate=float(cfg["learning_rate"]),
        max_bins=int(cfg["max_bins"]),
        random_state=int(cfg["random_state"]),
        cat_idx=prep.categorical_feature_indices_,
    )
    counts = {f"k{k}": int((train["scenario_k"] == k).sum()) for k in range(1, K + 1)}
    if sum(counts.values()) != len(train):
        raise RuntimeError("S2b scenario_k counts do not cover all training rows")
    return {
        "preprocessor": prep,
        "model": model,
        "config": {**cfg, "early_stopping": False, "l2_regularization": float(cfg["l2_regularization"])},
        "n_fit": int(len(train)),
        "n_iter_actual": n_iter,
        "runtime_seconds": float(runtime),
        "warnings": warn_msgs,
        "preprocessor_dict": prep.to_dict(),
        "K": K,
        "scenario_counts": counts,
    }
