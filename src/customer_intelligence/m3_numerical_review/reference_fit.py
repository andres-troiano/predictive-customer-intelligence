"""Independent L-BFGS reference fits for the sklearn-equivalent L2 logistic objective."""

from __future__ import annotations

import time
from typing import Any

import numpy as np
from scipy import sparse
from scipy.optimize import minimize

from customer_intelligence.m3_numerical_review.objective import evaluate_objective, sigmoid


def _pack(w: np.ndarray, b: float) -> np.ndarray:
    return np.concatenate([np.asarray(w, dtype=float).ravel(), [float(b)]])


def _unpack(theta: np.ndarray, n_features: int) -> tuple[np.ndarray, float]:
    return theta[:n_features], float(theta[-1])


def fit_lbfgs_reference(
    X: sparse.spmatrix,
    y: np.ndarray,
    *,
    C: float,
    w0: np.ndarray,
    b0: float,
    maxiter: int = 200,
    gtol: float = 1e-8,
    ftol: float = 1e-12,
    batch_rows: int = 500_000,
) -> dict[str, Any]:
    """Minimize summed objective J = sum BCE + ||w||^2/(2C) via L-BFGS-B."""
    X = sparse.csr_matrix(X)
    y = np.asarray(y, dtype=float)
    n, p = X.shape
    theta0 = _pack(w0, b0)

    def fun_and_grad(theta: np.ndarray) -> tuple[float, np.ndarray]:
        w, b = _unpack(theta, p)
        nll = 0.0
        g_w = np.zeros(p, dtype=float)
        g_b = 0.0
        for start in range(0, n, batch_rows):
            stop = min(start + batch_rows, n)
            Xb = X[start:stop]
            yb = y[start:stop]
            logits = np.asarray(Xb @ w).ravel() + b
            pb = sigmoid(logits)
            # stable NLL
            nll += float(np.sum(np.logaddexp(0.0, logits) - yb * logits))
            resid = pb - yb
            g_b += float(resid.sum())
            g_w += np.asarray(Xb.T @ resid).ravel()
        # L2 on weights only
        nll += 0.5 / C * float(np.dot(w, w))
        g_w = g_w + w / C
        grad = _pack(g_w, g_b)
        return nll, grad

    # scipy minimize wants separate fun/jac for some methods; use combined via jac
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
    w_hat, b_hat = _unpack(res.x, p)
    diagnostics = evaluate_objective(X, y, coef=w_hat, intercept=b_hat, C=C, batch_rows=batch_rows)
    return {
        "success": bool(res.success),
        "message": str(res.message),
        "nit": int(res.nit),
        "nfev": int(res.nfev),
        "runtime_seconds": elapsed,
        "coef": w_hat,
        "intercept": b_hat,
        "objective_at_solution": float(res.fun),
        "diagnostics": diagnostics,
        "solver": {
            "method": "L-BFGS-B",
            "maxiter": maxiter,
            "gtol": gtol,
            "ftol": ftol,
            "init": "m3b_selected_coefficients",
        },
    }


def predict_hazards_batched(
    X: sparse.spmatrix,
    *,
    coef: np.ndarray,
    intercept: float,
    batch_rows: int = 500_000,
) -> np.ndarray:
    w = np.asarray(coef, dtype=float).ravel()
    n = X.shape[0]
    out = np.empty(n, dtype=float)
    for start in range(0, n, batch_rows):
        stop = min(start + batch_rows, n)
        logits = np.asarray(X[start:stop] @ w).ravel() + float(intercept)
        out[start:stop] = sigmoid(logits)
    return out
