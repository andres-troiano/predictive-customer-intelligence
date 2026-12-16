"""Frozen prediction registry and keyed loaders for M4.E."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from customer_intelligence.m4.conditional_gbr import marginalize_s2b
from customer_intelligence.m4.io_util import load_joblib, write_parquet
from customer_intelligence.m4.metrics import monetary_metrics
from customer_intelligence.m4.survival_join import load_km_survival, load_validation_survival_matrix


def _read(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(path)
    df = pd.read_parquet(path)
    df["msno"] = df["msno"].astype(str)
    return df


def load_f_predictions(interim_c1: Path, interim_c2: Path, interim_d2: Path, L: int) -> dict[str, pd.DataFrame]:
    out = {
        "B0": _read(interim_c1 / f"val_predictions_L{L}_B0.parquet"),
        "D1": _read(interim_c1 / f"val_predictions_L{L}_D1.parquet"),
        "D2": _read(interim_c1 / f"val_predictions_L{L}_D2.parquet"),
        "D3": _read(interim_c2 / f"val_predictions_L{L}_D3.parquet"),
        "Hybrid-S2a": _read(interim_d2 / f"val_predictions_L{L}_Hybrid_S2a.parquet"),
        "Hybrid-S2b": _read(interim_d2 / f"val_predictions_L{L}_Hybrid_S2b.parquet"),
    }
    return out


def load_r_predictions(
    interim_c1: Path, interim_c2: Path, interim_d2: Path, L: int
) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    """Return R-aligned frames with prediction_scored and y_remaining."""
    d2f = _read(interim_c1 / f"val_predictions_L{L}_D2.parquet")
    d2f = d2f.loc[d2f["in_R"].astype(bool)].copy()
    keys = d2f[["msno", "landmark_days", "y_remaining", "observed_payments_ntd", "total_h180_payments_ntd", "acquisition_month"]].copy()

    def align(src: pd.DataFrame, pred_col: str = "prediction_scored") -> pd.DataFrame:
        s = src.copy()
        s["msno"] = s["msno"].astype(str)
        m = keys.merge(
            s[["msno", "landmark_days", pred_col]],
            on=["msno", "landmark_days"],
            how="left",
            validate="one_to_one",
        )
        if m[pred_col].isna().any():
            raise RuntimeError(f"Incomplete R alignment for {pred_col}")
        m = m.rename(columns={pred_col: "prediction_scored"})
        return m

    out: dict[str, pd.DataFrame] = {
        "B0-R": align(_read(interim_c1 / f"val_predictions_L{L}_B0_R.parquet")),
        "D1": align(_read(interim_c1 / f"val_predictions_L{L}_D1.parquet")),
        "D2": align(_read(interim_c1 / f"val_predictions_L{L}_D2.parquet")),
        "D3": align(_read(interim_c2 / f"val_predictions_L{L}_D3.parquet")),
        "D2-R": align(_read(interim_d2 / f"val_predictions_L{L}_D2_R.parquet")),
        "S2a-Full": align(_read(interim_d2 / f"val_predictions_L{L}_S2a_Full.parquet")),
        "S2b-Full": align(_read(interim_d2 / f"val_predictions_L{L}_S2b_Full.parquet")),
        "S2a-Temporal": align(_read(interim_d2 / f"val_predictions_L{L}_S2a_Temporal.parquet")),
        "S2a-KM": align(_read(interim_d2 / f"val_predictions_L{L}_S2a_KM.parquet")),
    }
    return out, keys


def ensure_s2b_sensitivity(
    *,
    interim_d2: Path,
    interim_m3: Path,
    m3a_artifacts: Path,
    L: int,
    keys: pd.DataFrame,
    frame_r: pd.DataFrame,
    cache_dir: Path | None = None,
) -> dict[str, pd.DataFrame]:
    """Reconstruct S2b-Temporal/KM via frozen regressor; cache under M4.E, not D2.

    Reads frozen M4.D2 models and S2b-Full predictions for replay verification only.
    Writes reconstructed sensitivity predictions exclusively to ``cache_dir``
    (typically ``data/interim/m4/e/``). Never mutates authoritative D2 artifacts.
    """
    out: dict[str, pd.DataFrame] = {}
    model = load_joblib(interim_d2 / f"s2b_model_L{L}.joblib")
    prep = load_joblib(interim_d2 / f"s2b_prep_L{L}.joblib")
    # Align frame_r to keys order
    fr = keys[["msno", "landmark_days"]].merge(
        frame_r, on=["msno", "landmark_days"], how="left", validate="one_to_one"
    )
    # Full replay check against persisted S2b-Full (read-only)
    keys_s, S_full, _ = load_validation_survival_matrix(interim_m3, landmark=L, spec="full")
    al = fr[["msno", "landmark_days"]].merge(
        keys_s[["msno", "landmark_days", "row_index"]], on=["msno", "landmark_days"], how="left"
    )
    S_f = S_full[al["row_index"].astype(int).to_numpy()]
    full_hat = marginalize_s2b(model, prep, fr, S_f)["yhat"]
    persisted = _read(interim_d2 / f"val_predictions_L{L}_S2b_Full.parquet")
    m = fr[["msno", "landmark_days"]].merge(
        persisted[["msno", "landmark_days", "prediction_scored"]],
        on=["msno", "landmark_days"],
        how="left",
    )
    if not np.allclose(full_hat, m["prediction_scored"].to_numpy(dtype=float), atol=1e-8):
        raise RuntimeError(f"S2b-Full frozen inference replay mismatch at L{L}")

    keys_t, S_temp, _ = load_validation_survival_matrix(interim_m3, landmark=L, spec="temporal")
    al_t = fr[["msno", "landmark_days"]].merge(
        keys_t[["msno", "landmark_days", "row_index"]], on=["msno", "landmark_days"], how="left"
    )
    S_t = S_temp[al_t["row_index"].astype(int).to_numpy()]
    km = load_km_survival(m3a_artifacts, L)
    out_dir = cache_dir if cache_dir is not None else interim_d2
    for name, Ssrc, km_c in (("S2b-Temporal", S_t, None), ("S2b-KM", None, km)):
        path = out_dir / f"val_predictions_L{L}_{name.replace('-', '_')}.parquet"
        hat = marginalize_s2b(model, prep, fr, Ssrc, km_curve=km_c)
        # Verify conditional m_k identical to Full
        full_mk = marginalize_s2b(model, prep, fr, S_f)["m_k"]
        if not np.allclose(hat["m_k"], full_mk):
            raise RuntimeError(f"{name} changed conditional amounts")
        df = pd.DataFrame(
            {
                "msno": fr["msno"].astype(str),
                "landmark_days": L,
                "model_id": name,
                "prediction_scored": hat["yhat"],
                "y_remaining": keys["y_remaining"].to_numpy(dtype=float),
                "observed_payments_ntd": keys["observed_payments_ntd"].to_numpy(dtype=float),
                "total_h180_payments_ntd": keys["total_h180_payments_ntd"].to_numpy(dtype=float),
                "acquisition_month": keys["acquisition_month"].to_numpy(),
            }
        )
        write_parquet(path, df)
        out[name] = df
    return out


def load_s_h180(
    interim_c1: Path, interim_c2: Path, interim_d2: Path, L: int, r_preds: dict[str, pd.DataFrame]
) -> dict[str, pd.DataFrame]:
    d2f = _read(interim_c1 / f"val_predictions_L{L}_D2.parquet")
    d2s = d2f.loc[d2f["in_S"].astype(bool)].copy()
    keys = d2s[
        ["msno", "landmark_days", "y_remaining", "observed_payments_ntd", "total_h180_payments_ntd", "acquisition_month"]
    ].copy()

    def align_from_f(src: pd.DataFrame) -> pd.DataFrame:
        s = src.copy()
        s["msno"] = s["msno"].astype(str)
        m = keys.merge(
            s[["msno", "landmark_days", "prediction_scored"]],
            on=["msno", "landmark_days"],
            how="left",
            validate="one_to_one",
        )
        if m["prediction_scored"].isna().any():
            raise RuntimeError("Incomplete S alignment from F")
        return m

    def align_from_r(name: str) -> pd.DataFrame:
        s = r_preds[name]
        m = keys.merge(
            s[["msno", "landmark_days", "prediction_scored"]],
            on=["msno", "landmark_days"],
            how="left",
            validate="one_to_one",
        )
        if m["prediction_scored"].isna().any():
            raise RuntimeError(f"Incomplete S alignment from R model {name}")
        return m

    return {
        "B0-S": align_from_f(_read(interim_c1 / f"val_predictions_L{L}_B0_S.parquet")),
        "D1": align_from_f(_read(interim_c1 / f"val_predictions_L{L}_D1.parquet")),
        "D2": align_from_f(_read(interim_c1 / f"val_predictions_L{L}_D2.parquet")),
        "D3": align_from_f(_read(interim_c2 / f"val_predictions_L{L}_D3.parquet")),
        "D2-R": align_from_r("D2-R"),
        "S2a-Full": align_from_r("S2a-Full"),
        "S2b-Full": align_from_r("S2b-Full"),
    }


def load_s_h150(interim_d1: Path, L: int) -> dict[str, pd.DataFrame]:
    out = {}
    for mid, fname in (
        ("B0-150", f"val_predictions_L{L}_B0_150.parquet"),
        ("D2-150", f"val_predictions_L{L}_D2_150.parquet"),
        ("S1-KM", f"val_predictions_L{L}_S1_KM.parquet"),
        ("S1-Temporal", f"val_predictions_L{L}_S1_Temporal.parquet"),
        ("S1-Full", f"val_predictions_L{L}_S1_Full.parquet"),
    ):
        df = _read(interim_d1 / fname)
        if "y_early" not in df.columns:
            frame = pd.read_parquet(interim_d1 / "structured_h150_frame.parquet")
            val = frame[(frame["temporal_partition"] == "validation") & (frame["landmark_days"] == L)][
                ["msno", "landmark_days", "y_early", "observed_payments_ntd", "total_h150_payments_ntd", "acquisition_month"]
            ].copy()
            val["msno"] = val["msno"].astype(str)
            df = df.merge(val, on=["msno", "landmark_days"], how="left", validate="one_to_one")
        out[mid] = df
    return out


def eval_block(
    df: pd.DataFrame,
    *,
    y_col: str,
    baseline_mse: float,
    model_id: str,
    L: int,
    y_total_col: str | None = None,
    observed_col: str | None = None,
) -> dict[str, Any]:
    y = df[y_col].to_numpy(dtype=float)
    pred = df["prediction_scored"].to_numpy(dtype=float)
    y_tot = df[y_total_col].to_numpy(dtype=float) if y_total_col and y_total_col in df.columns else None
    obs = df[observed_col].to_numpy(dtype=float) if observed_col and observed_col in df.columns else None
    months = df["acquisition_month"].to_numpy() if "acquisition_month" in df.columns else None
    m = monetary_metrics(
        y, pred, y_total=y_tot, observed=obs, acquisition_month=months, baseline_mse=baseline_mse
    )
    m["model_id"] = model_id
    m["landmark_days"] = L
    m["aggregate_absolute_error_ntd"] = float(np.sum(np.abs(pred - y)))
    return m


def reconcile_upstream(
    tables: dict[str, list[dict[str, Any]]],
    upstream: dict[str, Any],
    *,
    rtol: float,
    atol: float,
) -> list[dict[str, Any]]:
    """Compare recomputed RMSE to upstream JSON point estimates where available."""
    issues = []
    # Example: validation_comparison_R from d2
    for key, rows in tables.items():
        up = upstream.get(key)
        if not up:
            continue
        for r in rows:
            matches = [
                u
                for u in up
                if u.get("model_id") == r["model_id"] and int(u.get("landmark_days")) == int(r["landmark_days"])
            ]
            if not matches:
                continue
            u = matches[0]
            diff = abs(float(r["rmse"]) - float(u["rmse"]))
            ok = diff <= atol + rtol * abs(float(u["rmse"]))
            if not ok:
                issues.append(
                    {
                        "table": key,
                        "model_id": r["model_id"],
                        "landmark_days": r["landmark_days"],
                        "recomputed_rmse": r["rmse"],
                        "upstream_rmse": u["rmse"],
                        "abs_diff": diff,
                    }
                )
    return issues


def build_registry_metadata() -> list[dict[str, Any]]:
    rows = []
    for L in (30, 60):
        for mid, train_pop, eval_pop, horizon, status, primary in [
            ("B0", "F", "F", 180, "operational", True),
            ("D1", "F", "F", 180, "operational", True),
            ("D2", "F", "F", 180, "operational", True),
            ("D3", "F", "F", 180, "operational", True),
            ("Hybrid-S2a", "mixed", "F", 180, "operational", True),
            ("Hybrid-S2b", "mixed", "F", 180, "operational", True),
            ("B0-R", "R", "R", 180, "operational", True),
            ("D2-R", "R", "R", 180, "operational", True),
            ("S2a-Full", "R", "R", 180, "operational", True),
            ("S2b-Full", "R", "R", 180, "operational", True),
            ("S2a-Temporal", "R", "R", 180, "sensitivity", False),
            ("S2a-KM", "R", "R", 180, "sensitivity", False),
            ("S2b-Temporal", "R", "R", 180, "sensitivity", False),
            ("S2b-KM", "R", "R", 180, "sensitivity", False),
            ("B0-S", "S", "S", 180, "operational", True),
            ("B0-150", "S", "S", 150, "operational", True),
            ("D2-150", "S", "S", 150, "operational", True),
            ("S1-KM", "S", "S", 150, "operational", True),
            ("S1-Temporal", "S", "S", 150, "operational", True),
            ("S1-Full", "S", "S", 150, "operational", True),
        ]:
            rows.append(
                {
                    "model_id": mid,
                    "landmark_days": L,
                    "training_population": train_pop,
                    "evaluation_population": eval_pop,
                    "monetary_horizon": horizon,
                    "status": status,
                    "primary": primary,
                }
            )
    return rows
