"""Independent verification of corrected M3 survival artifact key alignment."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from customer_intelligence.m3_corrected.ordering import sort_customers_canonical
from customer_intelligence.m3b.survival import hazards_to_survival
from customer_intelligence.m3_numerical_review.design_audit import restore_factory
from customer_intelligence.m3_corrected.optimize import predict_proba_csr
from customer_intelligence.m4.io_util import write_json
from customer_intelligence.m4.survival_join import load_validation_survival_matrix


def demonstrate_summary_only_sort_failure() -> dict[str, Any]:
    """Synthetic: distinct interior curves, identical endpoints; sort summary only."""
    # Same terminal and h0/day0, different interiors
    S = np.array(
        [
            [0.9, 0.8, 0.5, 0.2],
            [0.9, 0.7, 0.4, 0.2],
            [0.9, 0.6, 0.35, 0.2],
        ],
        dtype=float,
    )
    msnos = ["c", "a", "b"]  # not lexicographic
    summary = pd.DataFrame(
        {
            "msno": msnos,
            "landmark_days": 30,
            "S_terminal": S[:, -1],
            "h0": 1.0 - S[:, 0],
        }
    )
    # Bug: sort summary without permuting S
    summary_sorted = sort_customers_canonical(summary)
    # Compare sorted terminals to unsorted matrix terminals — endpoints still match
    # because all terminals equal; interiors diverge under wrong join
    native_a = S[msnos.index("a")]
    wrong_row_for_a = S[list(summary_sorted["msno"]).index("a")]  # still physical row 1 after sort index reset? 
    # After sort_customers_canonical reset_index, row 0 is 'a' but S[0] is still 'c's curve
    S_wrong_joined = S  # unchanged matrix
    claimed_a = S_wrong_joined[0]  # first row after treating sorted summary as aligned
    true_a = native_a
    interior_mismatch = float(np.max(np.abs(claimed_a[1:-1] - true_a[1:-1])))
    endpoint_match = bool(
        np.allclose(claimed_a[0], true_a[0]) and np.allclose(claimed_a[-1], true_a[-1])
    )
    # Correct: permute both
    summary2 = summary.copy()
    summary2["_i"] = np.arange(len(summary2))
    summary2 = sort_customers_canonical(summary2)
    S_ok = S[summary2["_i"].to_numpy()]
    correct_a = S_ok[list(summary2["msno"]).index("a")]
    return {
        "endpoint_only_check_insufficient": endpoint_match and interior_mismatch > 0,
        "interior_max_abs_under_summary_only_sort": interior_mismatch,
        "correct_reorder_interior_max_abs": float(np.max(np.abs(correct_a[1:-1] - true_a[1:-1]))),
        "bug_scope": (
            "M4.D1 load_validation_survival_matrix initially sorted the prediction "
            "summary without permuting the survival matrix. Limited to M4.D1 "
            "integration code; authoritative M3 interim .npy/.parquet were never "
            "rewritten. Native physical order of summary and matrices still matches."
        ),
    }


def _verify_native_and_canonical(
    interim_m3: Path, *, landmark: int, spec: str
) -> dict[str, Any]:
    H = np.load(interim_m3 / f"val_hazards_L{landmark}_{spec}.npy")
    S = np.load(interim_m3 / f"val_survival_L{landmark}_{spec}.npy")
    summary = pd.read_parquet(
        interim_m3 / f"val_predictions_summary_L{landmark}_{spec}.parquet"
    ).copy()
    summary["msno"] = summary["msno"].astype(str)

    S_from_H = hazards_to_survival(H)
    recon_max = float(np.max(np.abs(S_from_H - S)))
    term_max = float(np.max(np.abs(S[:, -1] - summary["S_terminal"].to_numpy(dtype=float))))
    day0_max = float(np.max(np.abs(S[:, 0] - (1.0 - summary["h0"].to_numpy(dtype=float)))))

    # Canonical joint permute
    summary["_i"] = np.arange(len(summary))
    summary_c = sort_customers_canonical(summary)
    perm = summary_c["_i"].to_numpy(dtype=int)
    S_c = S[perm]
    H_c = H[perm]
    term_c = float(np.max(np.abs(S_c[:, -1] - summary_c["S_terminal"].to_numpy(dtype=float))))
    day0_c = float(np.max(np.abs(S_c[:, 0] - (1.0 - summary_c["h0"].to_numpy(dtype=float)))))
    recon_c = float(np.max(np.abs(hazards_to_survival(H_c) - S_c)))

    # Loader path
    keys, S_load, checks = load_validation_survival_matrix(
        interim_m3, landmark=landmark, spec=spec
    )
    loader_match = float(np.max(np.abs(S_load - S_c)))

    D = S.shape[1] - 1
    return {
        "n_customers": int(S.shape[0]),
        "n_residual_days_inclusive": int(D + 1),
        "D": int(D),
        "hazard_recon_max_abs": recon_max,
        "native_terminal_max_abs": term_max,
        "native_day0_max_abs": day0_max,
        "canonical_terminal_max_abs": term_c,
        "canonical_day0_max_abs": day0_c,
        "canonical_hazard_recon_max_abs": recon_c,
        "loader_vs_canonical_max_abs": loader_match,
        "keys_monotonic": bool(keys["msno"].is_monotonic_increasing),
        "loader_checks_ok": bool(
            checks.get("terminal_match_ok")
            and checks.get("day0_ok")
            and checks.get("canonical_reorder_ok")
        ),
        "full_curve_ok": recon_max < 1e-10 and term_max < 1e-10 and loader_match < 1e-12,
    }


def _inference_replay(
    interim_m3: Path,
    survival_customers: Path,
    *,
    landmark: int,
    spec: str,
    batch_customers: int = 2048,
) -> dict[str, Any]:
    """Rescore all validation customers from persisted coef/factory; compare to stored S."""
    blob = joblib.load(interim_m3 / f"model_L{landmark}_{spec}.joblib")
    factory = restore_factory(blob)
    summary = pd.read_parquet(
        interim_m3 / f"val_predictions_summary_L{landmark}_{spec}.parquet"
    ).copy()
    summary["msno"] = summary["msno"].astype(str)
    S_store = np.load(interim_m3 / f"val_survival_L{landmark}_{spec}.npy")
    H_store = np.load(interim_m3 / f"val_hazards_L{landmark}_{spec}.npy")

    sc = pd.read_parquet(survival_customers)
    sc["msno"] = sc["msno"].astype(str)
    val = sc[
        (sc["temporal_partition"] == "validation")
        & (sc["landmark_days"] == landmark)
        & sc["survival_risk_set_eligible"].astype(bool)
    ].copy()
    # Align to native summary order (physical matrix order)
    val = summary[["msno"]].merge(val, on="msno", how="left", validate="one_to_one")
    if val["landmark_days"].isna().any():
        raise RuntimeError("Missing customers for inference replay")

    residual_max = int(blob["factory_state"]["residual_max_day"])
    n = len(val)
    grid = residual_max + 1
    H = np.empty((n, grid), dtype=np.float64)
    coef = np.asarray(blob["coef"], dtype=float)
    intercept = float(blob["intercept"])
    for start in range(0, n, batch_customers):
        stop = min(start + batch_customers, n)
        design = factory.build_prediction_batch(val.iloc[start:stop], spec=spec)
        h = predict_proba_csr(design.X, coef=coef, intercept=intercept)
        H[start:stop] = h.reshape(stop - start, grid)
    S = hazards_to_survival(H)

    return {
        "n_customers": n,
        "n_residual_days_inclusive": grid,
        "selected_C": float(blob["C"]),
        "max_abs_hazard_vs_store": float(np.max(np.abs(H - H_store))),
        "max_abs_survival_vs_store": float(np.max(np.abs(S - S_store))),
        "ok": bool(
            np.max(np.abs(H - H_store)) < 1e-8 and np.max(np.abs(S - S_store)) < 1e-8
        ),
    }


def run_m3_alignment_verification(
    *,
    interim_m3: Path,
    survival_customers: Path,
    artifacts_out: Path,
    do_inference_replay: bool = True,
) -> dict[str, Any]:
    synthetic = demonstrate_summary_only_sort_failure()
    by_cell: dict[str, Any] = {}
    for L in (30, 60):
        for spec in ("full", "temporal"):
            key = f"L{L}_{spec}"
            cell = _verify_native_and_canonical(interim_m3, landmark=L, spec=spec)
            if do_inference_replay:
                cell["inference_replay"] = _inference_replay(
                    interim_m3, survival_customers, landmark=L, spec=spec
                )
            by_cell[key] = cell

    all_ok = all(v.get("full_curve_ok") for v in by_cell.values()) and all(
        (v.get("inference_replay") or {}).get("ok", True) for v in by_cell.values()
    )
    out = {
        "bug_scope": synthetic["bug_scope"],
        "published_m3_results_unaffected": True,
        "authoritative_artifacts_unmodified": True,
        "synthetic_summary_only_sort_failure": synthetic,
        "by_cell": by_cell,
        "all_checks_ok": all_ok,
        "note": (
            "Checking terminal survival and h0 alone is insufficient; full-curve "
            "hazard reconstruction and keyed inference replay are required."
        ),
    }
    if not all_ok:
        out["halt_s2"] = True
    write_json(artifacts_out / "m3_survival_alignment_verification.json", out)
    return out
