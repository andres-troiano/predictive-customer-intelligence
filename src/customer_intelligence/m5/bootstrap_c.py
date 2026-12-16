"""M5.C paired customer bootstrap (frozen M4.E procedure, batched index draws).

Index draws reproduce the M4.E sequential procedure exactly: a single
``np.random.default_rng(seed)`` stream with one ``integers(0, n, size=n)`` draw
per replicate. Drawing ``size=(batch, n)`` consumes the same stream in the same
order, so replicate ``i`` sees the same resample as in
``customer_intelligence.m4.bootstrap_e.paired_delta_rmse_bootstrap``.
"""

from __future__ import annotations

from typing import Any, Iterator

import numpy as np

from customer_intelligence.m4.review_e import delta_method_se_delta_rmse
from customer_intelligence.m4.seeds_e import m5_primary_seed, stable_seed_from_identifier


def index_batches(n: int, *, n_boot: int, seed: int, batch_size: int) -> Iterator[np.ndarray]:
    rng = np.random.default_rng(int(seed))
    done = 0
    while done < n_boot:
        b = min(int(batch_size), n_boot - done)
        yield rng.integers(0, n, size=(b, n))
        done += b


def resolve_seed(label: str, *, family: str, cfg_bootstrap: dict[str, Any], manifest_path=None) -> dict[str, Any]:
    """Primary labels must have a recorded M5 seed; other families use SHA-256 derivation."""
    if family == "primary":
        from customer_intelligence.m4.seeds_e import load_bootstrap_seed_manifest

        man = load_bootstrap_seed_manifest(manifest_path)
        recorded = man.get("m5", {}).get("seeds_by_label", {})
        if label not in recorded:
            raise KeyError(f"Primary label {label!r} has no recorded M5 seed")
        return {
            "seed": int(m5_primary_seed(label, manifest_path=manifest_path)),
            "seed_source": "configs/m4_bootstrap_seeds.json:m5.seeds_by_label",
        }
    d = cfg_bootstrap["non_primary_seed_derivation"]
    identifier = str(d["identifier_template"]).format(family=family, label=label)
    seed = stable_seed_from_identifier(
        identifier, base_seed=int(d["base_seed"]), modulus=int(d["modulus"])
    )
    return {"seed": int(seed), "seed_source": f"sha256({identifier!r}) derivation", "identifier": identifier}


def tail_sensitivity(
    boots: np.ndarray,
    *,
    point: float,
    q_low: float,
    mc_mult: float,
) -> dict[str, Any]:
    """Monte Carlo sensitivity of the zero-exclusion decision at a given tail level."""
    valid = boots[np.isfinite(boots)]
    B = len(valid)
    if B == 0:
        return {"n_valid": 0, "tail_sensitive": None}
    if point < 0:
        n_opp = int(np.sum(valid >= 0.0))
    elif point > 0:
        n_opp = int(np.sum(valid <= 0.0))
    else:
        n_opp = int(B)
    expected_tail = q_low * B
    mc_se = float(np.sqrt(B * q_low * (1.0 - q_low)))
    return {
        "n_valid": B,
        "n_replicates_opposite_side_of_zero": n_opp,
        "share_opposite_side_of_zero": n_opp / B,
        "tail_count_at_quantile": expected_tail,
        "mc_se_tail_count": mc_se,
        "tail_sensitive": bool(abs(n_opp - expected_tail) <= mc_mult * mc_se),
    }


def _ci(boots: np.ndarray, q: tuple[float, float]) -> tuple[float, float]:
    valid = boots[np.isfinite(boots)]
    lo, hi = np.quantile(valid, [q[0], q[1]])
    return float(lo), float(hi)


def summarize_boots(
    boots: np.ndarray,
    *,
    point: float,
    nominal_q: tuple[float, float],
    bonferroni_q: tuple[float, float] | None,
    mc_mult: float,
) -> dict[str, Any]:
    valid = boots[np.isfinite(boots)]
    lo, hi = _ci(boots, nominal_q)
    out: dict[str, Any] = {
        "point": float(point),
        "bootstrap_mean": float(np.mean(valid)),
        "bootstrap_se": float(np.std(valid, ddof=1)),
        "nominal_ci_low": lo,
        "nominal_ci_high": hi,
        "nominal_ci_excludes_zero": bool(not (lo <= 0.0 <= hi)),
        "nominal_tail": tail_sensitivity(boots, point=point, q_low=nominal_q[0], mc_mult=mc_mult),
        "n_boot": int(len(boots)),
        "n_invalid_replicates": int(len(boots) - len(valid)),
        "n_below_zero": int(np.sum(valid < 0)),
        "n_above_zero": int(np.sum(valid > 0)),
        "n_equal_zero": int(np.sum(valid == 0)),
    }
    if bonferroni_q is not None:
        blo, bhi = _ci(boots, bonferroni_q)
        out.update(
            {
                "bonferroni_ci_low": blo,
                "bonferroni_ci_high": bhi,
                "bonferroni_ci_excludes_zero": bool(not (blo <= 0.0 <= bhi)),
                "bonferroni_tail": tail_sensitivity(
                    boots, point=point, q_low=bonferroni_q[0], mc_mult=mc_mult
                ),
            }
        )
    return out


def paired_rmse_bootstrap(
    y: np.ndarray,
    pred_a: np.ndarray,
    pred_b: np.ndarray,
    *,
    n_boot: int,
    seed: int,
    batch_size: int = 200,
    nominal_q: tuple[float, float] = (0.025, 0.975),
    bonferroni_q: tuple[float, float] | None = None,
    mc_mult: float = 2.0,
) -> tuple[dict[str, Any], np.ndarray]:
    """Delta_RMSE = RMSE_A - RMSE_B with paired customer resampling."""
    y = np.asarray(y, dtype=float)
    a = np.asarray(pred_a, dtype=float)
    b = np.asarray(pred_b, dtype=float)
    n = len(y)
    if not (len(a) == n and len(b) == n):
        raise ValueError("paired arrays must share length")
    if not (np.isfinite(y).all() and np.isfinite(a).all() and np.isfinite(b).all()):
        raise RuntimeError("non-finite inputs to paired bootstrap")
    sq_a = (a - y) ** 2
    sq_b = (b - y) ** 2
    mse_a = float(np.mean(sq_a))
    mse_b = float(np.mean(sq_b))
    point = float(np.sqrt(mse_a) - np.sqrt(mse_b))
    boots = np.empty(n_boot, dtype=float)
    n_degenerate = 0
    i = 0
    for idx in index_batches(n, n_boot=n_boot, seed=seed, batch_size=batch_size):
        ma = sq_a[idx].mean(axis=1)
        mb = sq_b[idx].mean(axis=1)
        n_degenerate += int(np.sum((ma == 0.0) | (mb == 0.0)))
        boots[i : i + len(ma)] = np.sqrt(ma) - np.sqrt(mb)
        i += len(ma)
    summary = summarize_boots(
        boots, point=point, nominal_q=nominal_q, bonferroni_q=bonferroni_q, mc_mult=mc_mult
    )
    dm = delta_method_se_delta_rmse(y, a, b)
    summary.update(
        {
            "n": n,
            "seed": int(seed),
            "rmse_a": float(np.sqrt(mse_a)),
            "rmse_b": float(np.sqrt(mse_b)),
            "mse_a": mse_a,
            "mse_b": mse_b,
            "n_degenerate_replicates": n_degenerate,
            "delta_method_se": dm.get("se_delta"),
            "se_ratio_boot_over_delta_method": (
                summary["bootstrap_se"] / dm["se_delta"] if dm.get("se_delta") else None
            ),
        }
    )
    return summary, boots


def cross_landmark_bootstrap(
    y30: np.ndarray,
    p30: np.ndarray,
    b30: np.ndarray,
    y60: np.ndarray,
    p60: np.ndarray,
    b60: np.ndarray,
    *,
    n_boot: int,
    seed: int,
    batch_size: int = 200,
    nominal_q: tuple[float, float] = (0.025, 0.975),
    bonferroni_q: tuple[float, float] | None = None,
    mc_mult: float = 2.0,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Joint customer resampling of identical F at L30 and L60 (D2 vs frozen B0 baselines).

    Baseline (B0) MSE is recomputed inside each replicate so that predictions,
    outcomes, and baselines of each sampled customer are preserved jointly.
    A fixed-baseline variant (M4.E implementation) is reported alongside.
    """
    arrs = [np.asarray(x, dtype=float) for x in (y30, p30, b30, y60, p60, b60)]
    n = len(arrs[0])
    if any(len(x) != n for x in arrs):
        raise ValueError("cross-landmark arrays must share identical customer order/length")
    y30, p30, b30, y60, p60, b60 = arrs
    s30 = (p30 - y30) ** 2
    s60 = (p60 - y60) ** 2
    sb30 = (b30 - y30) ** 2
    sb60 = (b60 - y60) ** 2
    m30, m60, mb30, mb60 = (float(np.mean(v)) for v in (s30, s60, sb30, sb60))
    points = {
        "delta_rmse_L60_minus_L30": float(np.sqrt(m60) - np.sqrt(m30)),
        "mse_reduction": float(1.0 - m60 / m30),
        "skill_change": float((1.0 - m60 / mb60) - (1.0 - m30 / mb30)),
        "skill_change_fixed_baseline": float((1.0 - m60 / mb60) - (1.0 - m30 / mb30)),
    }
    boots = {k: np.empty(n_boot, dtype=float) for k in points}
    i = 0
    for idx in index_batches(n, n_boot=n_boot, seed=seed, batch_size=batch_size):
        a30 = s30[idx].mean(axis=1)
        a60 = s60[idx].mean(axis=1)
        c30 = sb30[idx].mean(axis=1)
        c60 = sb60[idx].mean(axis=1)
        k = len(a30)
        boots["delta_rmse_L60_minus_L30"][i : i + k] = np.sqrt(a60) - np.sqrt(a30)
        with np.errstate(divide="ignore", invalid="ignore"):
            boots["mse_reduction"][i : i + k] = np.where(a30 > 0, 1.0 - a60 / a30, np.nan)
            boots["skill_change"][i : i + k] = (1.0 - a60 / c60) - (1.0 - a30 / c30)
        boots["skill_change_fixed_baseline"][i : i + k] = (1.0 - a60 / mb60) - (1.0 - a30 / mb30)
        i += k
    out: dict[str, Any] = {
        "n": n,
        "n_boot": int(n_boot),
        "seed": int(seed),
        "mse_L30": m30,
        "mse_L60": m60,
        "rmse_L30": float(np.sqrt(m30)),
        "rmse_L60": float(np.sqrt(m60)),
        "baseline_mse_L30": mb30,
        "baseline_mse_L60": mb60,
        "skill_L30": 1.0 - m30 / mb30,
        "skill_L60": 1.0 - m60 / mb60,
        "statistics": {},
    }
    for k, pt in points.items():
        out["statistics"][k] = summarize_boots(
            boots[k],
            point=pt,
            nominal_q=nominal_q,
            bonferroni_q=bonferroni_q if k == "delta_rmse_L60_minus_L30" else None,
            mc_mult=mc_mult,
        )
    return out, boots


def cross_landmark_delta_method_se(
    y30: np.ndarray, p30: np.ndarray, y60: np.ndarray, p60: np.ndarray
) -> float:
    """First-order influence SE for RMSE_L60 - RMSE_L30 with joint customer pairing."""
    e30 = np.asarray(p30, float) - np.asarray(y30, float)
    e60 = np.asarray(p60, float) - np.asarray(y60, float)
    m30, m60 = float(np.mean(e30**2)), float(np.mean(e60**2))
    phi = (e60**2 - m60) / (2.0 * np.sqrt(m60)) - (e30**2 - m30) / (2.0 * np.sqrt(m30))
    return float(np.std(phi, ddof=1) / np.sqrt(len(phi)))


def paired_mean_difference_bootstrap(
    loss_a: np.ndarray,
    loss_b: np.ndarray,
    *,
    n_boot: int,
    seed: int,
    batch_size: int = 200,
) -> tuple[dict[str, Any], np.ndarray]:
    """Improvement(A over B) = mean(loss_B) - mean(loss_A); positive favors A."""
    la = np.asarray(loss_a, dtype=float)
    lb = np.asarray(loss_b, dtype=float)
    n = len(la)
    point = float(np.mean(lb) - np.mean(la))
    boots = np.empty(n_boot, dtype=float)
    i = 0
    for idx in index_batches(n, n_boot=n_boot, seed=seed, batch_size=batch_size):
        k = idx.shape[0]
        boots[i : i + k] = lb[idx].mean(axis=1) - la[idx].mean(axis=1)
        i += k
    s = summarize_boots(boots, point=point, nominal_q=(0.025, 0.975), bonferroni_q=None, mc_mult=2.0)
    s.update({"n": n, "seed": int(seed)})
    return s, boots
