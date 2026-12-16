"""L-BFGS optimizer for the corrected M3 experiment."""

from __future__ import annotations

import time
from typing import Any

import numpy as np
from scipy import sparse
from scipy.optimize import minimize

from customer_intelligence.m3_corrected.design_reduce import ReducedDesign
from customer_intelligence.m3_numerical_review.objective import evaluate_objective, sigmoid


def _pack(w: np.ndarray, b: float) -> np.ndarray:
    return np.concatenate([np.asarray(w, dtype=np.float64).ravel(), [float(b)]])


def _unpack(theta: np.ndarray, p: int) -> tuple[np.ndarray, float]:
    return theta[:p].astype(np.float64), float(theta[-1])


def fit_candidate_lbfgs(
    reduced: ReducedDesign,
    *,
    C: float,
    w0_full: np.ndarray | None,
    b0: float,
    maxiter: int,
    gtol: float,
    ftol: float,
    batch_rows: int,
) -> dict[str, Any]:
    X = reduced.X_red
    y = reduced.y
    n, p = X.shape
    if w0_full is None:
        w0 = np.zeros(p, dtype=np.float64)
        b_init = float(b0)
    else:
        w0 = reduced.reduce_coef(w0_full)
        b_init = float(b0)
        # If r_known was absorbed historically, intercept already includes it.
    theta0 = _pack(w0, b_init)

    def fun_and_grad(theta: np.ndarray) -> tuple[float, np.ndarray]:
        w, b = _unpack(theta, p)
        nll = 0.0
        g_w = np.zeros(p, dtype=np.float64)
        g_b = 0.0
        for start in range(0, n, batch_rows):
            stop = min(start + batch_rows, n)
            Xb = X[start:stop]
            yb = y[start:stop]
            logits = np.asarray(Xb @ w, dtype=np.float64).ravel() + b
            pb = sigmoid(logits)
            nll += float(np.sum(np.logaddexp(0.0, logits) - yb * logits))
            resid = pb - yb
            g_b += float(resid.sum())
            g_w += np.asarray(Xb.T @ resid, dtype=np.float64).ravel()
        nll += 0.5 / C * float(np.dot(w, w))
        g_w = g_w + w / C
        return nll, _pack(g_w, g_b)

    def fun(theta):
        f, _ = fun_and_grad(theta)
        return f

    def jac(theta):
        _, g = fun_and_grad(theta)
        return g

    t0 = time.perf_counter()
    res = minimize(
        fun,
        theta0,
        method="L-BFGS-B",
        jac=jac,
        options={"maxiter": int(maxiter), "gtol": float(gtol), "ftol": float(ftol)},
    )
    elapsed = time.perf_counter() - t0
    w_red, b_hat = _unpack(res.x, p)
    w_full = reduced.expand_coef(w_red)

    # Full-space diagnostics (includes dropped cols at 0)
    diag = evaluate_objective(
        reduced.X_full,
        y,
        coef=w_full,
        intercept=b_hat,
        C=C,
        batch_rows=batch_rows,
    )
    # Also reduced-space diagnostics for stationarity of optimized params
    diag_red = evaluate_objective(
        X, y, coef=w_red, intercept=b_hat, C=C, batch_rows=batch_rows
    )
    n_events = max(int(diag["n_events"]), 1)
    return {
        "C": float(C),
        "coef_full": w_full,
        "coef_red": w_red,
        "intercept": b_hat,
        "feature_names_full": reduced.feature_names_full,
        "feature_names_red": reduced.feature_names_red,
        "dropped_columns": reduced.dropped,
        "success_flag": bool(res.success),
        "message": str(res.message),
        "nit": int(res.nit),
        "nfev": int(res.nfev),
        "runtime_seconds": float(elapsed),
        "objective_at_optimizer": float(res.fun),
        "diagnostics_full": diag,
        "diagnostics_reduced": diag_red,
        "relative_event_balance": abs(diag["sum_predicted_hazards"] - diag["n_events"]) / n_events,
        "abs_r_known_coef": float(
            abs(w_full[reduced.feature_names_full.index("r_known")])
            if "r_known" in reduced.feature_names_full
            else 0.0
        ),
    }


def check_acceptance(fit: dict[str, Any], acceptance: dict[str, Any]) -> dict[str, Any]:
    diag = fit["diagnostics_reduced"]  # stationarity on optimized parameters
    n_events = max(int(fit["diagnostics_full"]["n_events"]), 1)
    checks = {
        "finite_objective": bool(np.isfinite(diag["objective_sum"])),
        "finite_gradients": bool(
            np.isfinite(diag["intercept_gradient_sum"])
            and np.isfinite(diag["feature_grad_inf_norm_sum"])
        ),
        "intercept_grad_over_events": float(
            abs(diag["intercept_gradient_sum"]) / n_events
        ),
        "intercept_ok": bool(
            abs(diag["intercept_gradient_sum"]) / n_events
            <= float(acceptance["max_abs_intercept_grad_over_events"])
        ),
        "feature_grad_inf_norm": float(diag["feature_grad_inf_norm_sum"]),
        "feature_grad_ok": bool(
            diag["feature_grad_inf_norm_sum"] <= float(acceptance["max_feature_grad_inf_norm"])
        ),
        "r_known_coef_abs": float(fit["abs_r_known_coef"]),
        "r_known_ok": bool(
            fit["abs_r_known_coef"] <= float(acceptance["max_abs_r_known_coef"])
        ),
        "relative_event_balance": float(fit["relative_event_balance"]),
        "event_balance_ok": bool(
            fit["relative_event_balance"]
            <= float(acceptance["max_abs_intercept_grad_over_events"])
        ),
    }
    checks["accepted"] = bool(
        checks["finite_objective"]
        and checks["finite_gradients"]
        and checks["intercept_ok"]
        and checks["feature_grad_ok"]
        and checks["r_known_ok"]
        and checks["event_balance_ok"]
    )
    # Optimizer success flag is informative but not sufficient
    checks["optimizer_success_flag"] = bool(fit["success_flag"])
    return checks


def predict_proba_csr(
    X: sparse.spmatrix,
    *,
    coef: np.ndarray,
    intercept: float,
    batch_rows: int = 500_000,
) -> np.ndarray:
    w = np.asarray(coef, dtype=np.float64).ravel()
    n = X.shape[0]
    out = np.empty(n, dtype=np.float64)
    for start in range(0, n, batch_rows):
        stop = min(start + batch_rows, n)
        logits = np.asarray(X[start:stop] @ w, dtype=np.float64).ravel() + float(intercept)
        out[start:stop] = sigmoid(logits)
    return out
