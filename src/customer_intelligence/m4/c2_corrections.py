"""Focused M4.C2 interpretation corrections (no model reselection)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from customer_intelligence.m4.io_util import write_json


def _sse(y: np.ndarray, pred: np.ndarray) -> float:
    return float(np.sum((pred - y) ** 2))


def _partition_delta(
    y: np.ndarray,
    pred_a: np.ndarray,
    pred_b: np.ndarray,
    in_s: np.ndarray,
) -> dict[str, Any]:
    def block(mask: np.ndarray) -> dict[str, Any]:
        return {
            "n": int(mask.sum()),
            "SSE_A": _sse(y[mask], pred_a[mask]),
            "SSE_B": _sse(y[mask], pred_b[mask]),
            "Delta_SSE": _sse(y[mask], pred_a[mask]) - _sse(y[mask], pred_b[mask]),
        }

    s = block(in_s)
    ns = block(~in_s)
    d_f = s["Delta_SSE"] + ns["Delta_SSE"]
    d_check = _sse(y, pred_a) - _sse(y, pred_b)
    return {
        "S": s,
        "F_minus_S": ns,
        "Delta_SSE_F": d_f,
        "Delta_SSE_F_direct": d_check,
        "identity_ok": abs(d_f - d_check) < 1e-4,
        "share_S": (s["Delta_SSE"] / d_f) if d_f != 0 else None,
        "share_nonS": (ns["Delta_SSE"] / d_f) if d_f != 0 else None,
        # Flag when net is small relative to opposing subgroup contributions,
        # or when a share falls outside [0, 1] (cancellation / reinforcement).
        "note_unstable_share_if_small_net": bool(
            abs(d_f) < max(1e7, 0.25 * (abs(s["Delta_SSE"]) + abs(ns["Delta_SSE"])))
            or (
                d_f != 0
                and (
                    abs(s["Delta_SSE"] / d_f) > 1.0 + 1e-9
                    or abs(ns["Delta_SSE"] / d_f) > 1.0 + 1e-9
                )
            )
        ),
    }


def compute_subgroup_comparisons(
    *,
    c1_interim: Path,
    c2_interim: Path,
    c1_artifacts: Path,
) -> dict[str, Any]:
    baselines = json.loads((c1_artifacts / "historical_baselines.json").read_text())
    out: dict[str, Any] = {}
    for L in (30, 60):
        b0 = pd.read_parquet(c1_interim / f"val_predictions_L{L}_B0.parquet")
        d2 = pd.read_parquet(c1_interim / f"val_predictions_L{L}_D2.parquet")
        d3 = pd.read_parquet(c2_interim / f"val_predictions_L{L}_D3.parquet")
        m = (
            b0[["msno", "landmark_days", "y_remaining", "prediction_scored", "in_S"]]
            .rename(columns={"prediction_scored": "B0"})
            .merge(
                d2[["msno", "landmark_days", "prediction_scored"]].rename(
                    columns={"prediction_scored": "D2"}
                ),
                on=["msno", "landmark_days"],
            )
            .merge(
                d3[["msno", "landmark_days", "prediction_scored", "q_hat", "m_hat_projected"]].rename(
                    columns={"prediction_scored": "D3"}
                ),
                on=["msno", "landmark_days"],
            )
        )
        # Ensure global B0 constant (not subset means)
        mu = float(baselines["landmarks"][str(L)]["means"]["B0"])
        y = m["y_remaining"].to_numpy(dtype=float)
        pred_b0 = np.full_like(y, mu)
        # sanity: frozen B0 file should match global mean
        assert np.allclose(m["B0"].to_numpy(dtype=float), pred_b0)
        pred_d2 = m["D2"].to_numpy(dtype=float)
        pred_d3 = m["D3"].to_numpy(dtype=float)
        in_s = m["in_S"].astype(bool).to_numpy()

        comps = {
            "B0_vs_D2": _partition_delta(y, pred_b0, pred_d2, in_s),
            "B0_vs_D3": _partition_delta(y, pred_b0, pred_d3, in_s),
            "D2_vs_D3": _partition_delta(y, pred_d2, pred_d3, in_s),
        }

        # D3 bias identity
        q = m["q_hat"].to_numpy(dtype=float)
        m_hat = m["m_hat_projected"].to_numpy(dtype=float)
        z = (y > 0).astype(float)
        total_err = q * m_hat - y
        occ_comp = (q - z) * m_hat
        amt_comp = z * (m_hat - y)
        assert np.allclose(total_err, occ_comp + amt_comp, atol=1e-8)

        # Ablation context from c2 artifacts if present
        out[str(L)] = {
            "n": int(len(m)),
            "global_B0_mean": mu,
            "comparisons": comps,
            "d3_bias_decomposition": {
                "mean_total_signed_error": float(np.mean(total_err)),
                "mean_occurrence_component": float(np.mean(occ_comp)),
                "mean_amount_component": float(np.mean(amt_comp)),
                "identity_ok": bool(np.allclose(total_err, occ_comp + amt_comp, atol=1e-8)),
                "formula": "q*m - Y = (q-Z)*m + Z*(m-Y)",
            },
            "interpretation": {
                "B0_to_D2": (
                    "At L30, net B0→D2 SSE reduction is entirely from F\\S "
                    "(S contribution negative)."
                    if L == 30
                    else "At L60, both S and F\\S contribute positively to B0→D2."
                ),
                "D2_to_D3": (
                    "At L30, nearly all additional D2→D3 SSE reduction comes from S."
                    if L == 30
                    else "At L60, D2→D3 net SSE change is small; interpret absolute "
                    "contributions cautiously (avoid unstable percentages)."
                ),
            },
        }
    return out


def run_c2_corrections(
    *,
    repo_root: Path,
    artifacts_dir: Path,
) -> dict[str, Any]:
    c1_interim = repo_root / "data/interim/m4/c1"
    c2_interim = repo_root / "data/interim/m4/c2"
    c1_artifacts = repo_root / "artifacts/m4/c1"
    c2_artifacts = repo_root / "artifacts/m4/c2"
    report = compute_subgroup_comparisons(
        c1_interim=c1_interim, c2_interim=c2_interim, c1_artifacts=c1_artifacts
    )
    # Attach ablation means for context
    abl_path = c2_artifacts / "ablations.json"
    if abl_path.exists():
        abl = json.loads(abl_path.read_text())
        for L in ("30", "60"):
            report[L]["ablation_signed_errors"] = {
                row["variant"]: row["mean_signed_error"]
                for row in abl
                if str(row["landmark_days"]) == L
            }
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    write_json(artifacts_dir / "c2_interpretation_corrections.json", report)
    return report
