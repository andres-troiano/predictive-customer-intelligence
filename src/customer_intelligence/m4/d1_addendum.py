"""Focused M4.D1 interpretation corrections and expiration SSE diagnostics."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from customer_intelligence.m4.io_util import write_json


def expiration_sse_contributions(
    pred: pd.DataFrame,
    *,
    r_col: str = "r",
    y_col: str = "y_early",
    pred_col: str = "prediction_scored",
) -> dict[str, Any]:
    """Partition S1-Full signed error and SSE by r=0 vs r>0."""
    p = pred.copy()
    if r_col not in p.columns:
        raise KeyError(r_col)
    err = p[pred_col].to_numpy(dtype=float) - p[y_col].to_numpy(dtype=float)
    r0 = p[r_col].to_numpy(dtype=float) == 0
    out: dict[str, Any] = {"n_total": int(len(p))}
    total_signed = float(np.sum(err))
    total_sse = float(np.sum(err**2))
    out["aggregate_signed_error"] = total_signed
    out["total_sse"] = total_sse
    for name, mask in (("r_eq_0", r0), ("r_gt_0", ~r0)):
        e = err[mask]
        sse = float(np.sum(e**2))
        signed = float(np.sum(e))
        out[name] = {
            "n": int(mask.sum()),
            "share_customers": float(mask.mean()),
            "sum_signed_error": signed,
            "share_aggregate_signed_error": (signed / total_signed) if total_signed != 0 else None,
            "sse": sse,
            "share_sse": (sse / total_sse) if total_sse != 0 else None,
            "mean_signed_error": float(np.mean(e)) if mask.any() else None,
        }
    # Cancellation note when subgroup signed errors have opposite signs
    s0 = out["r_eq_0"]["sum_signed_error"]
    s1 = out["r_gt_0"]["sum_signed_error"]
    out["opposite_signed_subgroup_bias"] = bool(s0 * s1 < 0)
    return out


def run_d1_addendum(*, repo_root: Path, artifacts_d1: Path, interim_d1: Path) -> dict[str, Any]:
    """Compute expiration diagnostics and persist correction notes."""
    corrections = {
        "constant_price_error_sign": {
            "definition": "e_amount = p * N_early - Y_early",
            "negative_mean_interpretation": (
                "A negative mean e_amount indicates that the constant-price "
                "approximation underestimates actual monetary value on average "
                "(p * N_early < Y_early on average)."
            ),
            "caution": (
                "Do not infer the frequency of underestimation solely from the "
                "mean signed error; the mean mixes magnitudes and directions."
            ),
            "prior_incorrect_claim": (
                "Section 13 previously described negative amount error as actual "
                "payments often being below p * N_early; that reverses the algebra."
            ),
        },
        "oracle_terminology": {
            "preferred": (
                "Retrospective diagnostics under specified assumptions "
                "(constant landmark price; hypothetical renewal grid; realized "
                "first-churn or known payment counts)."
            ),
            "avoid": (
                "Do not call survival/count oracles formal performance ceilings "
                "or lower bounds on predictive error."
            ),
        },
    }

    expire: dict[str, Any] = {}
    for L in (30, 60):
        pred = pd.read_parquet(interim_d1 / f"val_predictions_L{L}_S1_Full.parquet")
        # Ensure r available; D1 S1 parquet includes r
        if "y_early" not in pred.columns:
            # join from frame if needed
            frame = pd.read_parquet(interim_d1 / "structured_h150_frame.parquet")
            val = frame[(frame["temporal_partition"] == "validation") & (frame["landmark_days"] == L)]
            pred = pred.merge(
                val[["msno", "landmark_days", "y_early"]],
                on=["msno", "landmark_days"],
                how="left",
                validate="one_to_one",
            )
        expire[str(L)] = expiration_sse_contributions(pred)

    out = {
        "corrections": corrections,
        "expiration_sse_contributions_S1_Full": expire,
    }
    write_json(artifacts_d1 / "d1_interpretation_addendum.json", out)
    return out
