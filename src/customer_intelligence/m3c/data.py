"""Load frozen M3.A/B validation customers and prediction artifacts."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import duckdb
import joblib
import numpy as np
import pandas as pd

from customer_intelligence.m3b.evaluate import load_m3a_km, outcome_matrix
from customer_intelligence.m3c.config import M3CConfig


SPECS = ("temporal", "full")
MODEL_KEYS = ("km", "temporal", "full")


@dataclass
class LandmarkBundle:
    landmark_days: int
    residual_max: int
    customers: pd.DataFrame
    Y: np.ndarray
    survival: dict[str, np.ndarray]
    hazards: dict[str, np.ndarray]
    km_curve: np.ndarray
    models: dict[str, Any]
    feature_names: dict[str, list[str]]


def _load_structured_flag(glob_path: str, landmark: int) -> pd.DataFrame:
    con = duckdb.connect()
    df = con.execute(
        f"""
        SELECT CAST(msno AS VARCHAR) AS msno,
               landmark_days,
               structured_comparator_eligible
        FROM read_parquet('{glob_path}')
        WHERE temporal_partition = 'validation'
          AND survival_risk_set_eligible
          AND landmark_days = {int(landmark)}
        """
    ).fetchdf()
    con.close()
    return df.drop_duplicates(subset=["msno", "landmark_days"], keep="first")


def load_validation_customers(cfg: M3CConfig, landmark: int) -> pd.DataFrame:
    cust = pd.read_parquet(cfg.m3a_customers)
    val = cust.loc[
        (cust["temporal_partition"] == "validation")
        & (cust["landmark_days"] == int(landmark))
        & (cust["survival_risk_set_eligible"])
    ].copy()
    # Align to prediction summary order (stable by msno as written in M3.B)
    summary = pd.read_parquet(
        cfg.m3b_interim_dir / f"val_predictions_summary_L{landmark}_temporal.parquet",
        columns=["msno"],
    )
    order = summary["msno"].astype(str)
    val["msno"] = val["msno"].astype(str)
    val = val.set_index("msno").loc[order].reset_index()
    struct = _load_structured_flag(cfg.m1c_landmarks_glob, landmark)
    val = val.merge(struct[["msno", "structured_comparator_eligible"]], on="msno", how="left")
    if val["structured_comparator_eligible"].isna().any():
        missing = int(val["structured_comparator_eligible"].isna().sum())
        raise RuntimeError(f"Missing structured comparator flag for {missing} customers")
    val["structured_comparator_eligible"] = val["structured_comparator_eligible"].astype(bool)
    # Acquisition month labels
    acq = pd.to_datetime(val["acquisition_date"])
    val["acquisition_month_label"] = acq.dt.strftime("%Y-%m")
    return val.reset_index(drop=True)


def load_landmark_bundle(cfg: M3CConfig, landmark: int) -> LandmarkBundle:
    residual_max = cfg.residual_max(landmark)
    customers = load_validation_customers(cfg, landmark)
    Y = outcome_matrix(customers, residual_max)
    km_curve, _ = load_m3a_km(cfg.m3a_km_path(landmark))
    km_curve = np.asarray(km_curve[: residual_max + 1], dtype=float)
    n = len(customers)
    survival: dict[str, np.ndarray] = {
        "km": np.tile(km_curve.reshape(1, -1), (n, 1)),
    }
    hazards: dict[str, np.ndarray] = {}
    models: dict[str, Any] = {}
    feature_names: dict[str, list[str]] = {}
    for spec in SPECS:
        S = np.load(cfg.m3b_interim_dir / f"val_survival_L{landmark}_{spec}.npy")
        H = np.load(cfg.m3b_interim_dir / f"val_hazards_L{landmark}_{spec}.npy")
        if S.shape != (n, residual_max + 1) or H.shape != (n, residual_max + 1):
            raise RuntimeError(
                f"Shape mismatch L{landmark} {spec}: S={S.shape} H={H.shape} expected={(n, residual_max + 1)}"
            )
        survival[spec] = S
        hazards[spec] = H
        blob = joblib.load(cfg.m3b_interim_dir / f"model_L{landmark}_{spec}.joblib")
        models[spec] = blob
        feature_names[spec] = list(blob["feature_names"])
    return LandmarkBundle(
        landmark_days=int(landmark),
        residual_max=int(residual_max),
        customers=customers,
        Y=Y,
        survival=survival,
        hazards=hazards,
        km_curve=km_curve,
        models=models,
        feature_names=feature_names,
    )


def assert_held_out_excluded(customers: pd.DataFrame, held_out_name: str = "held_out") -> None:
    if "temporal_partition" in customers.columns:
        if (customers["temporal_partition"] == held_out_name).any():
            raise AssertionError("held-out customers present in evaluation frame")
