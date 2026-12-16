"""Keyed join of corrected M3 survival curves for structured monetary customers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from customer_intelligence.m3_corrected.ordering import sort_customers_canonical


EXPECTED_C = {
    (30, "temporal"): 0.01,
    (30, "full"): 0.001,
    (60, "temporal"): 1.0,
    (60, "full"): 1.0,
}


def load_km_survival(artifacts_m3a: Path, landmark: int) -> np.ndarray:
    """Return unconditional S(d) for d=0..D from training KM curve."""
    raw = json.loads((artifacts_m3a / f"km_daily_L{landmark}.json").read_text())
    D = int(raw["residual_max_day"])
    by_day = {int(row["residual_day"]): float(row["survival_gt_d"]) for row in raw["curve"]}
    S = np.array([by_day[d] for d in range(0, D + 1)], dtype=float)
    if S.shape[0] != D + 1:
        raise RuntimeError("KM curve length mismatch")
    return S


def verify_m3_selected_C(primary_results: Path) -> dict[str, Any]:
    pr = json.loads(primary_results.read_text())
    found: dict[str, float] = {}
    for L in ("30", "60"):
        for item in pr[L]:
            model = item.get("model")
            c = item.get("selected_C")
            if model == "logistic_temporal":
                found[f"L{L}_temporal"] = c
            elif model == "logistic_full":
                found[f"L{L}_full"] = c
    ok = (
        found.get("L30_temporal") == 0.01
        and found.get("L30_full") == 0.001
        and found.get("L60_temporal") == 1.0
        and found.get("L60_full") == 1.0
    )
    return {"selected_C": found, "matches_expected": ok}


def load_validation_survival_matrix(
    interim_m3: Path,
    *,
    landmark: int,
    spec: str,
    expected_shape: tuple[int, int] | None = None,
) -> tuple[pd.DataFrame, np.ndarray, dict[str, Any]]:
    """Load val survival matrix with canonical msno order and integrity checks.

    Summary parquet and ``.npy`` rows share the same physical encounter order.
    Integrity checks are performed in that native order, then both are permuted
    together into the authoritative lexicographic ``msno`` order so keyed joins
    never rely on unverified physical alignment.
    """
    S_native = np.load(interim_m3 / f"val_survival_L{landmark}_{spec}.npy")
    summary_native = pd.read_parquet(
        interim_m3 / f"val_predictions_summary_L{landmark}_{spec}.parquet"
    ).copy()
    summary_native["msno"] = summary_native["msno"].astype(str)
    D = 120 if landmark == 30 else 90
    expected_cols = D + 1
    expected_rows = 62973 if landmark == 30 else 55224
    if expected_shape is not None:
        expected_rows, expected_cols = int(expected_shape[0]), int(expected_shape[1])
    checks = {
        "shape": list(S_native.shape),
        "expected_shape": [expected_rows, expected_cols],
        "shape_ok": list(S_native.shape) == [expected_rows, expected_cols],
        "finite": bool(np.isfinite(S_native).all()),
        "in_unit_interval": bool(
            (S_native >= -1e-10).all() and (S_native <= 1 + 1e-10).all()
        ),
        "n_summary": int(len(summary_native)),
        "summary_rows_match": int(len(summary_native)) == int(S_native.shape[0]),
    }
    # Monotonic non-increasing across days (native order)
    diffs = np.diff(S_native, axis=1)
    checks["nonincreasing_ok"] = bool((diffs <= 1e-8).all())
    # Terminal vs summary in native physical order
    term = summary_native["S_terminal"].to_numpy(dtype=float)
    checks["terminal_match_max_abs"] = float(np.max(np.abs(S_native[:, -1] - term)))
    checks["terminal_match_ok"] = checks["terminal_match_max_abs"] < 1e-8
    # Day-zero vs 1-h0 in native physical order
    h0 = summary_native["h0"].to_numpy(dtype=float)
    checks["day0_vs_1_minus_h0_max_abs"] = float(
        np.max(np.abs(S_native[:, 0] - (1.0 - h0)))
    )
    checks["day0_ok"] = checks["day0_vs_1_minus_h0_max_abs"] < 1e-8
    if not checks["shape_ok"] or not checks["summary_rows_match"]:
        raise RuntimeError(f"Survival matrix integrity failed: {checks}")
    if not checks["terminal_match_ok"] or not checks["day0_ok"]:
        raise RuntimeError(
            "Survival matrix/summary physical-order mismatch before canonical reorder: "
            f"{checks}"
        )

    # Permute matrix with summary into canonical msno order
    summary_native["_native_row"] = np.arange(len(summary_native), dtype=int)
    summary = sort_customers_canonical(summary_native)
    perm = summary["_native_row"].to_numpy(dtype=int)
    S = S_native[perm]
    summary = summary.drop(columns=["_native_row"])
    # Post-reorder sanity: terminal/day0 still match
    if np.max(np.abs(S[:, -1] - summary["S_terminal"].to_numpy(dtype=float))) >= 1e-8:
        raise RuntimeError("Terminal mismatch after canonical reorder")
    if np.max(np.abs(S[:, 0] - (1.0 - summary["h0"].to_numpy(dtype=float)))) >= 1e-8:
        raise RuntimeError("Day-zero mismatch after canonical reorder")
    checks["canonical_reorder_ok"] = True

    keys = summary[["msno", "landmark_days"]].copy()
    keys["msno"] = keys["msno"].astype(str)
    keys["row_index"] = np.arange(len(keys))
    return keys, S, checks


def attach_survival_rows(
    structured: pd.DataFrame,
    keys: pd.DataFrame,
    S: np.ndarray,
) -> tuple[pd.DataFrame, np.ndarray]:
    """Align structured validation customers to survival matrix rows by msno."""
    s = structured.copy()
    s["msno"] = s["msno"].astype(str)
    m = s.merge(keys, on=["msno", "landmark_days"], how="left", validate="one_to_one")
    if m["row_index"].isna().any():
        raise RuntimeError("Structured customers missing from M3 validation survival keys")
    idx = m["row_index"].astype(int).to_numpy()
    return m, S[idx]
