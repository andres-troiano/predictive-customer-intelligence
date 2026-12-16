"""S2 probability-source monetary error decomposition (exploratory)."""

from __future__ import annotations

from typing import Any

import numpy as np


def s2a_probability_decomposition(
    y: np.ndarray,
    z: np.ndarray,
    m0: np.ndarray,
    m1: np.ndarray,
    s_by_source: dict[str, np.ndarray],
) -> dict[str, Any]:
    """Decompose Y_hat_j - Y into probability and conditional-monetary components."""
    y = np.asarray(y, dtype=float)
    z = np.asarray(z, dtype=float)
    m0 = np.asarray(m0, dtype=float)
    m1 = np.asarray(m1, dtype=float)
    g = m1 - m0
    y_oracle = m0 + z * g
    e_mon = y_oracle - y
    out: dict[str, Any] = {
        "n": int(len(y)),
        "mean_g": float(np.mean(g)),
        "mean_e_monetary": float(np.mean(e_mon)),
        "mse_e_monetary": float(np.mean(e_mon**2)),
        "sources": {},
    }
    for name, s in s_by_source.items():
        s = np.asarray(s, dtype=float)
        yhat = m0 + s * g
        e_prob = (s - z) * g
        e_tot = yhat - y
        if not np.allclose(e_tot, e_prob + e_mon, atol=1e-8):
            raise RuntimeError(f"S2a identity failed for {name}")
        mse_tot = float(np.mean(e_tot**2))
        cross = float(2 * np.mean(e_prob * e_mon))
        recon = float(np.mean(e_prob**2)) + float(np.mean(e_mon**2)) + cross
        out["sources"][name] = {
            "mean_s": float(np.mean(s)),
            "mean_e_probability": float(np.mean(e_prob)),
            "mean_e_total": float(np.mean(e_tot)),
            "mse_e_probability": float(np.mean(e_prob**2)),
            "mse_e_monetary": float(np.mean(e_mon**2)),
            "cross_2mean": cross,
            "mse_total": mse_tot,
            "mse_reconstruction": recon,
            "mse_identity_ok": abs(mse_tot - recon) < 1e-6,
            "rmse": float(np.sqrt(mse_tot)),
        }
    # Full vs Temporal difference decomposition
    if "Full" in s_by_source and "Temporal" in s_by_source:
        s_f = np.asarray(s_by_source["Full"], dtype=float)
        s_t = np.asarray(s_by_source["Temporal"], dtype=float)
        e_pf = (s_f - z) * g
        e_pt = (s_t - z) * g
        mse_f = float(np.mean((m0 + s_f * g - y) ** 2))
        mse_t = float(np.mean((m0 + s_t * g - y) ** 2))
        term_a = float(np.mean(e_pf**2 - e_pt**2))
        term_b = float(2 * np.mean(e_mon * (e_pf - e_pt)))
        out["full_minus_temporal"] = {
            "mse_diff": mse_f - mse_t,
            "prob_squared_term": term_a,
            "cross_compensation_term": term_b,
            "sum_terms": term_a + term_b,
            "identity_ok": abs((mse_f - mse_t) - (term_a + term_b)) < 1e-6,
        }
    return out


def weighted_brier(
    s: np.ndarray,
    z: np.ndarray,
    g: np.ndarray,
) -> dict[str, Any]:
    """Monetary-exposure-weighted Brier: sum g^2 (s-Z)^2 / sum g^2."""
    s = np.asarray(s, dtype=float)
    z = np.asarray(z, dtype=float)
    g = np.asarray(g, dtype=float)
    w = g**2
    den = float(np.sum(w))
    if den == 0.0:
        return {"weighted_brier": None, "denominator_zero": True}
    num = float(np.sum(w * (s - z) ** 2))
    return {
        "weighted_brier": num / den,
        "denominator_zero": False,
        "mean_g2": float(np.mean(w)),
        "terminal_brier": float(np.mean((s - z) ** 2)),
    }


def s2b_probability_decomposition(
    y: np.ndarray,
    k_obs: np.ndarray,
    m_k: np.ndarray,
    pi_by_source: dict[str, np.ndarray],
) -> dict[str, Any]:
    """e_prob = sum_k (pi_k - 1[k_obs=k]) m_k; e_mon = m_obs - Y."""
    y = np.asarray(y, dtype=float)
    k_obs = np.asarray(k_obs, dtype=int)
    m_k = np.asarray(m_k, dtype=float)
    n, K = m_k.shape
    m_obs = m_k[np.arange(n), k_obs - 1]
    e_mon = m_obs - y
    out: dict[str, Any] = {"n": n, "K": K, "mean_e_monetary": float(np.mean(e_mon)), "sources": {}}
    for name, pi in pi_by_source.items():
        pi = np.asarray(pi, dtype=float)
        onehot = np.zeros_like(pi)
        onehot[np.arange(n), k_obs - 1] = 1.0
        e_prob = np.sum((pi - onehot) * m_k, axis=1)
        yhat = np.sum(pi * m_k, axis=1)
        e_tot = yhat - y
        if not np.allclose(e_tot, e_prob + e_mon, atol=1e-8):
            raise RuntimeError(f"S2b identity failed for {name}")
        mse_tot = float(np.mean(e_tot**2))
        cross = float(2 * np.mean(e_prob * e_mon))
        recon = float(np.mean(e_prob**2)) + float(np.mean(e_mon**2)) + cross
        out["sources"][name] = {
            "mean_e_probability": float(np.mean(e_prob)),
            "mean_e_total": float(np.mean(e_tot)),
            "mse_e_probability": float(np.mean(e_prob**2)),
            "mse_e_monetary": float(np.mean(e_mon**2)),
            "cross_2mean": cross,
            "mse_total": mse_tot,
            "mse_reconstruction": recon,
            "mse_identity_ok": abs(mse_tot - recon) < 1e-6,
            "rmse": float(np.sqrt(mse_tot)),
        }
    return out
