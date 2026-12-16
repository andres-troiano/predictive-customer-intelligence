"""Optional original-vs-corrected comparison using historical M3.B artifacts.

Canonical execution must not require these loaders. Comparisons align arrays on
``msno`` keys so differing encounter orders are safe.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from customer_intelligence.m3_corrected.config import M3CorrectedConfig
from customer_intelligence.m3_corrected.ordering import prepare_validation_customers
from customer_intelligence.m3_corrected.tied_patterns import (
    HISTORICAL_PATTERNS,
    compare_fixed_feature_patterns,
)
from customer_intelligence.m3b.evaluate import outcome_matrix
from customer_intelligence.m3c.calibration import calibration_in_the_large

SPECS = ("temporal", "full")


class HistoricalArtifactsMissing(FileNotFoundError):
    """Raised when historical comparison is requested without prerequisites."""


def _prediction_change_stats(a: np.ndarray, b: np.ndarray) -> dict[str, Any]:
    d = np.abs(a - b)
    return {
        "mean_abs": float(np.mean(d)),
        "median_abs": float(np.median(d)),
        "p90_abs": float(np.quantile(d, 0.90)),
        "p95_abs": float(np.quantile(d, 0.95)),
        "p99_abs": float(np.quantile(d, 0.99)),
        "max_abs": float(np.max(d)),
        "share_gt_0p01": float(np.mean(d > 0.01)),
        "share_gt_0p05": float(np.mean(d > 0.05)),
        "share_gt_0p10": float(np.mean(d > 0.10)),
    }


def require_historical_paths(cfg: M3CorrectedConfig, landmarks: list[int]) -> None:
    """Raise an actionable error if required historical M3.B artifacts are missing."""
    required: list[Path] = [cfg.m3b_primary_results]
    for L in landmarks:
        for spec in SPECS:
            required.append(
                cfg.m3b_interim_dir / f"val_predictions_summary_L{L}_{spec}.parquet"
            )
            required.append(cfg.m3b_interim_dir / f"val_survival_L{L}_{spec}.npy")
    missing = [p for p in required if not p.exists()]
    if missing:
        preview = "\n".join(f"  - {p}" for p in missing[:12])
        more = "" if len(missing) <= 12 else f"\n  ... and {len(missing) - 12} more"
        raise HistoricalArtifactsMissing(
            "Historical comparison requires original M3.B artifacts that were not found:\n"
            f"{preview}{more}\n"
            "Run the historical M3.B pipeline first, or omit --compare-historical.\n"
            "Canonical corrected results do not need these files."
        )


def require_canonical_outputs(cfg: M3CorrectedConfig, landmarks: list[int]) -> None:
    """Ensure corrected interim predictions exist for comparison-only mode."""
    missing: list[Path] = [cfg.artifacts_dir / "primary_results.json"]
    for L in landmarks:
        for spec in SPECS:
            missing.append(cfg.interim_dir / f"val_survival_L{L}_{spec}.npy")
            missing.append(
                cfg.interim_dir / f"val_predictions_summary_L{L}_{spec}.parquet"
            )
    missing = [p for p in missing if not p.exists()]
    if missing:
        preview = "\n".join(f"  - {p}" for p in missing[:8])
        raise FileNotFoundError(
            "Canonical corrected outputs are missing. Run:\n"
            "  uv run python scripts/run_m3_corrected.py\n"
            "before --compare-historical-only.\n"
            f"Missing:\n{preview}"
        )


def load_survival_aligned_to_msno(
    *,
    survival_path: Path,
    summary_path: Path,
    canonical_msno: pd.Series,
) -> np.ndarray:
    """Load a survival matrix and reorder rows to ``canonical_msno`` via summary keys."""
    hist_msno = pd.read_parquet(summary_path, columns=["msno"])["msno"].astype(str)
    S = np.load(survival_path)
    if len(hist_msno) != S.shape[0]:
        raise RuntimeError(
            f"msno/survival length mismatch for {survival_path}: "
            f"{len(hist_msno)} vs {S.shape[0]}"
        )
    idx_map = pd.Series(np.arange(len(hist_msno)), index=hist_msno)
    try:
        gather = idx_map.loc[canonical_msno.astype(str)].to_numpy()
    except KeyError as exc:
        raise RuntimeError(f"survival file missing customers: {survival_path}") from exc
    return np.asarray(S[gather], dtype=np.float64)


def compare_landmark(
    cfg: M3CorrectedConfig,
    *,
    landmark: int,
    val_L: pd.DataFrame,
    Y: np.ndarray,
    primary_corrected: list[dict[str, Any]],
    selected_C: dict[str, float],
    prior_objectives: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build original-vs-corrected diagnostics for one landmark (key-aligned)."""
    L = int(landmark)
    m3b_primary = json.loads(cfg.m3b_primary_results.read_text(encoding="utf-8"))
    r = pd.to_numeric(val_L["remaining_entitlement_days"], errors="coerce").to_numpy()
    orig_vs: dict[str, Any] = {}
    for spec in SPECS:
        S_orig = load_survival_aligned_to_msno(
            survival_path=cfg.m3b_interim_dir / f"val_survival_L{L}_{spec}.npy",
            summary_path=cfg.m3b_interim_dir
            / f"val_predictions_summary_L{L}_{spec}.parquet",
            canonical_msno=val_L["msno"],
        )
        S_new = load_survival_aligned_to_msno(
            survival_path=cfg.interim_dir / f"val_survival_L{L}_{spec}.npy",
            summary_path=cfg.interim_dir
            / f"val_predictions_summary_L{L}_{spec}.parquet",
            canonical_msno=val_L["msno"],
        )
        if S_orig.shape != S_new.shape:
            raise RuntimeError(
                f"survival shape mismatch L{L} {spec}: {S_orig.shape} vs {S_new.shape}"
            )
        orig_c = float(
            m3b_primary[str(L)]["primary_comparison"][1 if spec == "temporal" else 2][
                "selected_C"
            ]
        )
        new_c = float(selected_C[spec])
        same_c_note = (
            "same_C" if abs(orig_c - new_c) < 1e-12 else "different_C_selected"
        )
        block: dict[str, Any] = {
            "original_selected_C": orig_c,
            "corrected_selected_C": new_c,
            "selection_change": same_c_note,
            "h150_prediction_change": _prediction_change_stats(
                S_orig[:, -1], S_new[:, -1]
            ),
            "original_primary": m3b_primary[str(L)]["primary_comparison"][
                1 if spec == "temporal" else 2
            ],
            "corrected_primary": primary_corrected[1 if spec == "temporal" else 2],
            "alignment": {
                "method": "msno_key",
                "n": int(len(val_L)),
                "canonical_order": "lexicographic_ascending_msno",
            },
        }
        prior_key = f"L{L}_{spec}"
        if prior_objectives and prior_key in prior_objectives:
            block["prior_saga_objective_sum"] = float(
                prior_objectives[prior_key]["objective_sum"]
            )
            rel = float(
                cfg.analysis["acceptance"].get("objective_not_worse_than_prior_rel", 1e-6)
            )
            # Selected corrected objective is recorded on primary meta when available.
            corr_obj = primary_corrected[1 if spec == "temporal" else 2].get(
                "objective_sum"
            )
            if corr_obj is not None:
                prior_j = block["prior_saga_objective_sum"]
                block["prior_objective_comparison"] = {
                    "prior_saga_objective_sum": prior_j,
                    "corrected_objective_sum": float(corr_obj),
                    "delta": float(corr_obj) - prior_j,
                    "not_worse": float(corr_obj) <= prior_j * (1.0 + rel),
                }
        if L == 60 and spec == "full":
            m = r == 0
            block["r0_h150"] = {
                "original": calibration_in_the_large(S_orig[m, -1], Y[m, -1]),
                "corrected": calibration_in_the_large(S_new[m, -1], Y[m, -1]),
            }
        if prior_key in HISTORICAL_PATTERNS:
            block["tied_feature_patterns"] = compare_fixed_feature_patterns(
                val_L,
                Y[:, -1],
                S_orig[:, -1],
                S_new[:, -1],
                HISTORICAL_PATTERNS[prior_key],
            )
        orig_vs[spec] = block
    return orig_vs


def run_historical_comparison(
    cfg: M3CorrectedConfig,
    *,
    results_by_landmark: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compare historical M3.B outputs to existing canonical corrected outputs.

    Does not retrain. Loads corrected predictions from ``cfg.interim_dir``.
    """
    landmarks = sorted(cfg.landmarks)
    require_historical_paths(cfg, landmarks)
    require_canonical_outputs(cfg, landmarks)

    if results_by_landmark is not None:
        primary = {
            L: results_by_landmark[L]["primary_comparison"] for L in results_by_landmark
        }
    else:
        primary = json.loads(
            (cfg.artifacts_dir / "primary_results.json").read_text(encoding="utf-8")
        )

    customers = pd.read_parquet(cfg.m3a_customers)
    prior_obj: dict[str, Any] = {}
    prior_path = cfg.numerical_review_dir / "objective_diagnostics.json"
    if prior_path.exists():
        prior_obj = json.loads(prior_path.read_text(encoding="utf-8"))

    out: dict[str, Any] = {}
    for L in landmarks:
        val_L = prepare_validation_customers(cfg, customers, landmark=L)
        residual_max = cfg.residual_max(L)
        Y = outcome_matrix(val_L, residual_max)
        selected_C = {
            spec: float(
                primary[str(L)][1 if spec == "temporal" else 2]["selected_C"]
            )
            for spec in SPECS
        }
        out[str(L)] = compare_landmark(
            cfg,
            landmark=L,
            val_L=val_L,
            Y=Y,
            primary_corrected=primary[str(L)],
            selected_C=selected_C,
            prior_objectives=prior_obj or None,
        )
    return out
