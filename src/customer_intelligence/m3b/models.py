"""Fit and select L2-regularized discrete-time logistic hazard models."""

from __future__ import annotations

import time
from typing import Any

import numpy as np
from scipy import sparse
from sklearn.linear_model import LogisticRegression

from customer_intelligence.m3b.design import DesignBundle, LandmarkDesignFactory, ModelSpec
from customer_intelligence.m3b.survival import hazards_to_survival


def _mean_nll(model: LogisticRegression, X: sparse.csr_matrix, y: np.ndarray) -> float:
    p = np.clip(model.predict_proba(X)[:, 1], 1e-15, 1 - 1e-15)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def fit_logistic_candidate(
    X: sparse.csr_matrix,
    y: np.ndarray,
    *,
    C: float,
    max_iter: int,
    tol: float,
    random_state: int,
    nll_sample_size: int = 250_000,
    warm_start_model: LogisticRegression | None = None,
) -> dict[str, Any]:
    """Fit one L2 logistic regression (Bernoulli NLL / log-loss)."""
    t0 = time.perf_counter()
    if warm_start_model is None:
        clf = LogisticRegression(
            # Default penalty is L2 in current sklearn; avoid deprecated penalty=/n_jobs.
            C=float(C),
            solver="saga",
            max_iter=int(max_iter),
            tol=float(tol),
            fit_intercept=True,
            random_state=int(random_state),
            # sklearn uses mean log-loss; C is inverse regularization strength
            # on the average objective. Documented in report.
            verbose=0,
            warm_start=True,
        )
    else:
        clf = warm_start_model
        clf.set_params(C=float(C), max_iter=int(max_iter), tol=float(tol))
    clf.fit(X, y)
    elapsed = time.perf_counter() - t0
    # Training mean NLL on a deterministic subsample for candidate logging speed.
    n = len(y)
    rng = np.random.default_rng(int(random_state))
    if n > nll_sample_size:
        idx = rng.choice(n, size=nll_sample_size, replace=False)
        nll_mean = _mean_nll(clf, X[idx], y[idx])
        nll_note = f"mean_nll_on_sample_{nll_sample_size}"
    else:
        nll_mean = _mean_nll(clf, X, y)
        nll_note = "mean_nll_full_train"
    n_iter = int(np.max(clf.n_iter_)) if np.ndim(clf.n_iter_) else int(clf.n_iter_)
    converged = bool(n_iter < max_iter)
    return {
        "model": clf,
        "C": float(C),
        "n_iter": n_iter,
        "converged": converged,
        "train_nll_mean": nll_mean,
        "train_nll_note": nll_note,
        "train_nll_sum": float(nll_mean * n),
        "train_time_seconds": elapsed,
        "n_rows": int(n),
        "n_events": int(y.sum()),
        "n_features": int(X.shape[1]),
    }


def select_by_mean_daily_brier(
    candidates: list[dict[str, Any]],
) -> dict[str, Any]:
    """Lowest validation MeanDailyBrier; ties -> stronger regularization (smaller C)."""
    usable = [c for c in candidates if c.get("converged")]
    if not usable:
        # Fall back with explicit flag if every candidate hit the iteration cap.
        usable = list(candidates)
        if not usable:
            raise RuntimeError("No logistic candidates to select")
    usable_sorted = sorted(
        usable, key=lambda c: (float(c["mean_daily_brier"]), float(c["C"]))
    )
    chosen = dict(usable_sorted[0])
    chosen["selected_from_converged_only"] = bool(
        any(c.get("converged") for c in candidates)
    )
    return chosen


def predict_hazards(model: LogisticRegression, X: sparse.csr_matrix) -> np.ndarray:
    return np.clip(model.predict_proba(X)[:, 1], 0.0, 1.0)


def customer_survival_from_hazards(
    hazards_flat: np.ndarray, *, n_customers: int, grid_len: int
) -> tuple[np.ndarray, np.ndarray]:
    """Reshape flat hazards to (n_customers, grid_len) and return (hazards, survival)."""
    h = np.asarray(hazards_flat, dtype=float).reshape(n_customers, grid_len)
    s = hazards_to_survival(h)
    return h, s
