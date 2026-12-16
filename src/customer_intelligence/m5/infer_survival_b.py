"""Held-out survival inference from frozen M5.A artifacts (outcome-blind)."""

from __future__ import annotations

from typing import Any

import joblib
import numpy as np
import pandas as pd

from customer_intelligence.m3_corrected.ordering import sort_customers_canonical
from customer_intelligence.m3b.survival import hazards_to_survival, validate_survival_properties
from customer_intelligence.m4.io_util import write_json, write_parquet
from customer_intelligence.m4.renewal import residual_max_day
from customer_intelligence.m5.config_b import M5BConfig
from customer_intelligence.m5.heldout_data import slice_pop
from customer_intelligence.m5.refit_survival import reconstruct_survival_from_bundle


def _assert_survival_ok(hazards: np.ndarray, survival: np.ndarray, *, label: str) -> dict[str, Any]:
    props = validate_survival_properties(hazards, survival)
    finite = bool(np.isfinite(hazards).all() and np.isfinite(survival).all())
    in_unit = bool((survival >= -1e-12).all() and (survival <= 1.0 + 1e-12).all())
    mono = bool(np.all(np.diff(survival, axis=1) <= 1e-10))
    ok = finite and in_unit and mono and all(props.values())
    if not ok:
        raise RuntimeError(f"Survival integrity failed for {label}: props={props} finite={finite}")
    return {
        "ok": ok,
        "properties": props,
        "day0_mean": float(survival[:, 0].mean()),
        "terminal_mean": float(survival[:, -1].mean()),
        "shape": list(survival.shape),
    }


def run_heldout_survival_inference(cfg: M5BConfig, df: pd.DataFrame) -> dict[str, Any]:
    interim = cfg.interim_dir / "survival"
    art = cfg.artifacts_dir / "survival"
    interim.mkdir(parents=True, exist_ok=True)
    art.mkdir(parents=True, exist_ok=True)
    m5a_interim = cfg.path("m5_a_interim")
    batch = int(cfg.raw["survival_batch_customers"])
    summary: dict[str, Any] = {"landmarks": {}}

    for L in cfg.landmarks_days:
        r = slice_pop(df, landmark=L, population="R")
        r = sort_customers_canonical(r)
        D = residual_max_day(L)
        keys = r[["msno", "landmark_days"]].copy()
        write_parquet(interim / f"R_keys_L{L}.parquet", keys)

        km = np.load(m5a_interim / "survival" / f"km_curve_L{L}.npy")
        if len(km) != D + 1:
            raise RuntimeError(f"KM curve length {len(km)} != {D+1} for L{L}")
        np.save(interim / f"km_curve_L{L}.npy", km)
        S_km = np.tile(km.astype(np.float64), (len(r), 1))
        # Synthetic hazards for KM property check via differences (not used operationally)
        # Validate KM shared curve only
        if not (np.isfinite(km).all() and np.all(np.diff(km) <= 1e-12)):
            raise RuntimeError(f"KM curve invalid for L{L}")

        landmark_block: dict[str, Any] = {
            "n_R": int(len(r)),
            "residual_max_day": D,
            "curve_length": D + 1,
            "km": {
                "path": f"data/interim/m5/b/survival/km_curve_L{L}.npy",
                "n_days": int(len(km)),
                "S0": float(km[0]),
                "S_terminal": float(km[-1]),
            },
            "sources": {},
        }

        for spec in ("temporal", "full"):
            print(f"m5.b survival: L{L} {spec} n={len(r)}", flush=True)
            bundle = joblib.load(m5a_interim / "survival" / f"model_L{L}_{spec}.joblib")
            hazards, survival = reconstruct_survival_from_bundle(
                bundle, r, batch_customers=batch
            )
            if survival.shape != (len(r), D + 1):
                raise RuntimeError(
                    f"Unexpected survival shape {survival.shape} for L{L} {spec}"
                )
            checks = _assert_survival_ok(hazards, survival, label=f"L{L}_{spec}")
            np.save(interim / f"hazards_L{L}_{spec}.npy", hazards)
            np.save(interim / f"survival_L{L}_{spec}.npy", survival)
            write_parquet(
                interim / f"survival_summary_L{L}_{spec}.parquet",
                pd.DataFrame(
                    {
                        "msno": r["msno"].astype(str).to_numpy(),
                        "landmark_days": L,
                        "S_day0": survival[:, 0],
                        "S_terminal": survival[:, -1],
                        "h0": hazards[:, 0],
                    }
                ),
            )
            landmark_block["sources"][spec] = {
                "model_path": f"data/interim/m5/a/survival/model_L{L}_{spec}.joblib",
                "survival_path": f"data/interim/m5/b/survival/survival_L{L}_{spec}.npy",
                "hazards_path": f"data/interim/m5/b/survival/hazards_L{L}_{spec}.npy",
                "checks": checks,
            }

        # Persist KM constant matrix reference metadata (compact curve only on disk)
        landmark_block["sources"]["km"] = {
            "representation": "shared_curve_tiled_at_load",
            "curve_path": f"data/interim/m5/b/survival/km_curve_L{L}.npy",
            "n_customers": int(len(r)),
            "checks": {
                "ok": True,
                "day0": float(km[0]),
                "terminal": float(km[-1]),
                "nonincreasing": bool(np.all(np.diff(km) <= 1e-12)),
            },
        }
        # Align keys order file
        landmark_block["key_order"] = "lexicographic_ascending_msno"
        landmark_block["keys_path"] = f"data/interim/m5/b/survival/R_keys_L{L}.parquet"
        summary["landmarks"][str(L)] = landmark_block

    write_json(art / "survival_inference_summary.json", summary)
    return summary


def load_survival_matrix(
    cfg: M5BConfig,
    *,
    landmark: int,
    source: str,
    n_customers: int,
) -> np.ndarray:
    """Load Full/Temporal matrix or tile KM curve."""
    interim = cfg.interim_dir / "survival"
    D = residual_max_day(landmark)
    if source == "km":
        km = np.load(interim / f"km_curve_L{landmark}.npy")
        return np.tile(km.astype(np.float64), (n_customers, 1))
    if source in ("full", "temporal"):
        S = np.load(interim / f"survival_L{landmark}_{source}.npy")
        if S.shape != (n_customers, D + 1):
            raise RuntimeError(f"Survival matrix shape mismatch for {source} L{landmark}")
        return S
    raise ValueError(source)
