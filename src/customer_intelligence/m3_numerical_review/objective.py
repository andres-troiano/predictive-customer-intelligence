"""Exact logistic L2 objective and gradients matching sklearn conventions."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy import sparse


def sigmoid(z: np.ndarray) -> np.ndarray:
    z = np.asarray(z, dtype=float)
    out = np.empty_like(z, dtype=float)
    pos = z >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    ez = np.exp(z[~pos])
    out[~pos] = ez / (1.0 + ez)
    return out


def binary_nll_from_logits(y: np.ndarray, logits: np.ndarray) -> float:
    """Summed Bernoulli NLL with log1p-exp stable form."""
    y = np.asarray(y, dtype=float)
    z = np.asarray(logits, dtype=float)
    # BCE = softplus(z) - y z
    return float(np.sum(np.logaddexp(0.0, z) - y * z))


def evaluate_objective(
    X: sparse.spmatrix,
    y: np.ndarray,
    *,
    coef: np.ndarray,
    intercept: float,
    C: float,
    batch_rows: int = 500_000,
) -> dict[str, Any]:
    """Compute summed and mean NLL, L2, sklearn-equivalent averaged objective, gradients.

    sklearn LogisticRegression (fit_intercept, L2) optimizes:
        J_avg = mean_i BCE(y_i, X_i w + b) + ||w||^2 / (2 C n)
    Equivalent summed objective:
        J_sum = sum_i BCE + ||w||^2 / (2 C)
    with
        g_b = sum(p - y)
        g_w = X'(p - y) + w / C
    """
    y = np.asarray(y, dtype=float)
    w = np.asarray(coef, dtype=float).ravel()
    n = int(X.shape[0])
    p_dim = int(X.shape[1])
    assert w.shape[0] == p_dim

    nll_sum = 0.0
    sum_p = 0.0
    sum_y = float(y.sum())
    g_w_data = np.zeros(p_dim, dtype=float)  # X'(p-y) without penalty
    g_b = 0.0
    max_abs_logit = 0.0

    for start in range(0, n, batch_rows):
        stop = min(start + batch_rows, n)
        Xb = X[start:stop]
        yb = y[start:stop]
        logits = np.asarray(Xb @ w).ravel() + float(intercept)
        max_abs_logit = max(max_abs_logit, float(np.max(np.abs(logits))))
        pb = sigmoid(logits)
        nll_sum += binary_nll_from_logits(yb, logits)
        resid = pb - yb
        g_b += float(resid.sum())
        g_w_data += np.asarray(Xb.T @ resid).ravel()
        sum_p += float(pb.sum())

    l2_sum = float(0.5 / C * np.dot(w, w))  # ||w||^2 / (2C)
    j_sum = nll_sum + l2_sum
    nll_mean = nll_sum / n
    l2_avg = l2_sum / n  # ||w||^2 / (2 C n)
    j_avg = nll_mean + l2_avg

    g_w = g_w_data + w / C
    g_w_avg = g_w / n
    g_b_avg = g_b / n

    top_idx = np.argsort(np.abs(g_w))[::-1][:15]
    return {
        "n_rows": n,
        "n_events": int(sum_y),
        "sum_predicted_hazards": sum_p,
        "nll_sum": nll_sum,
        "nll_mean": nll_mean,
        "l2_penalty_sum": l2_sum,
        "l2_penalty_avg": l2_avg,
        "objective_sum": j_sum,
        "objective_avg_sklearn": j_avg,
        "intercept_gradient_sum": g_b,
        "intercept_gradient_avg": g_b_avg,
        "feature_grad_sum": g_w,
        "feature_grad_avg": g_w_avg,
        "feature_grad_inf_norm_sum": float(np.max(np.abs(g_w))) if g_w.size else 0.0,
        "feature_grad_l2_norm_sum": float(np.linalg.norm(g_w)) if g_w.size else 0.0,
        "feature_grad_inf_norm_avg": float(np.max(np.abs(g_w_avg))) if g_w_avg.size else 0.0,
        "feature_grad_l2_norm_avg": float(np.linalg.norm(g_w_avg)) if g_w_avg.size else 0.0,
        "max_abs_logit": max_abs_logit,
        "C": float(C),
        "l2_reg_strength_sklearn": float(1.0 / (C * n)),
        "top_abs_feature_gradients_sum": [
            {"index": int(i), "grad": float(g_w[i])} for i in top_idx
        ],
        "coef_norm": float(np.linalg.norm(w)),
        "intercept": float(intercept),
    }


def reparameterize_absorb_r_known(
    coef: np.ndarray,
    intercept: float,
    feature_names: list[str],
) -> tuple[np.ndarray, float, dict[str, Any]]:
    names = list(feature_names)
    if "r_known" not in names:
        raise KeyError("r_known missing")
    idx = names.index("r_known")
    w = np.asarray(coef, dtype=float).ravel().copy()
    b = float(intercept)
    meta = {
        "r_known_old": float(w[idx]),
        "intercept_old": b,
        "r_known_new": 0.0,
        "intercept_new": b + float(w[idx]),
    }
    b_new = b + float(w[idx])
    w[idx] = 0.0
    return w, b_new, meta
