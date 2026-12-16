"""Development population builders for F, R, and S."""

from __future__ import annotations

from typing import Any

import duckdb
import pandas as pd

from customer_intelligence.m4.config import M4C1Config
from customer_intelligence.m4.features import (
    ALL_PREDICTOR_NAMES,
    BASE_FEATURE_NAMES,
    add_derived_indicators,
)

META_COLS = [
    "msno",
    "landmark_days",
    "acquisition_date",
    "acquisition_month",
    "temporal_partition",
    "landmark_lifecycle_state",
    "survival_risk_set_eligible",
    "structured_comparator_eligible",
    "monetary_label_mature",
    "monetary_label_available_at_initial_fit",
    "monetary_label_available_at_selection",
    "remaining_payments_ntd",
    "observed_payments_ntd",
    "total_h180_payments_ntd",
    "monetary_reconciliation_ok",
]

# Cutoff-specific monetary availability (not administrative maturity alone).
TRAIN_AVAILABILITY_COL = "monetary_label_available_at_initial_fit"
VALIDATION_AVAILABILITY_COL = "monetary_label_available_at_selection"


def connect(cfg: M4C1Config) -> duckdb.DuckDBPyConnection:
    con = duckdb.connect()
    threads = int(cfg.resources.get("duckdb_threads", 4))
    mem = cfg.resources.get("duckdb_memory_limit", "12GB")
    con.execute(f"PRAGMA threads={threads}")
    con.execute(f"PRAGMA memory_limit='{mem}'")
    return con


def availability_column(partition: str) -> str:
    if partition == "initial_train":
        return TRAIN_AVAILABILITY_COL
    if partition == "validation":
        return VALIDATION_AVAILABILITY_COL
    raise ValueError(f"Unsupported development partition: {partition}")


def load_development_landmarks(cfg: M4C1Config, con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """Load F-eligible development rows for both landmarks; exclude held-out early."""
    glob = cfg.m1c_landmarks_glob
    feature_cols = ", ".join(BASE_FEATURE_NAMES)
    # BASE includes landmark_lifecycle_state which is also in META — select distinct.
    meta_only = [c for c in META_COLS if c not in BASE_FEATURE_NAMES]
    meta_sql = ", ".join(meta_only)
    sql = f"""
    SELECT
      {meta_sql},
      {feature_cols}
    FROM read_parquet('{glob}')
    WHERE temporal_partition IN ('initial_train', 'validation')
      AND landmark_days IN (30, 60)
      AND remaining_payments_ntd IS NOT NULL
      AND monetary_label_mature
      AND (
        (temporal_partition = 'initial_train' AND {TRAIN_AVAILABILITY_COL})
        OR (temporal_partition = 'validation' AND {VALIDATION_AVAILABILITY_COL})
      )
    """
    df = con.execute(sql).df()
    if df.empty:
        raise RuntimeError("No development landmark rows loaded for M4.C1")
    bad = set(df["temporal_partition"].unique()) - {"initial_train", "validation"}
    if bad:
        raise RuntimeError(f"Excluded partitions leaked into development frame: {bad}")
    df = add_derived_indicators(df)
    return df


def slice_population(
    df: pd.DataFrame,
    *,
    partition: str,
    landmark: int,
    population: str,
) -> pd.DataFrame:
    """Return a copy of one population cell."""
    avail = availability_column(partition)
    mask = (
        (df["temporal_partition"] == partition)
        & (df["landmark_days"] == landmark)
        & df[avail].astype(bool)
        & df["monetary_label_mature"].astype(bool)
        & df["remaining_payments_ntd"].notna()
    )
    if population == "F":
        pass
    elif population == "R":
        mask = mask & df["survival_risk_set_eligible"].astype(bool)
    elif population == "S":
        mask = mask & df["structured_comparator_eligible"].astype(bool)
    else:
        raise ValueError(population)
    out = df.loc[mask].copy()
    out["population"] = population
    return out


def reconcile_populations(df: pd.DataFrame, cfg: M4C1Config) -> dict[str, Any]:
    expected = cfg.analysis["expected_counts"]
    cells: list[dict[str, Any]] = []
    ok = True
    for partition in cfg.analysis["development_partitions"]:
        for L in cfg.landmarks_days:
            f = slice_population(df, partition=partition, landmark=L, population="F")
            r = slice_population(df, partition=partition, landmark=L, population="R")
            s = slice_population(df, partition=partition, landmark=L, population="S")
            exp = expected[partition][str(L)]
            counts = {"F": int(len(f)), "R": int(len(r)), "S": int(len(s))}
            match = counts == {k: int(v) for k, v in exp.items()}
            f_keys = set(zip(f["msno"], f["landmark_days"]))
            r_keys = set(zip(r["msno"], r["landmark_days"]))
            s_keys = set(zip(s["msno"], s["landmark_days"]))
            nesting = r_keys <= f_keys and s_keys <= r_keys
            dup_f = int(f.duplicated(["msno", "landmark_days"]).sum())
            y = f["remaining_payments_ntd"].to_numpy(dtype=float)
            nonneg = bool((y >= 0).all()) if len(y) else True
            recon = f["observed_payments_ntd"].to_numpy(dtype=float) + y
            total = f["total_h180_payments_ntd"].to_numpy(dtype=float)
            recon_ok = bool(np_allclose(recon, total)) if len(f) else True
            cell = {
                "partition": partition,
                "landmark_days": L,
                "counts": counts,
                "expected": {k: int(v) for k, v in exp.items()},
                "counts_match": match,
                "nesting_ok": nesting,
                "duplicate_keys_F": dup_f,
                "targets_nonnegative": nonneg,
                "monetary_identity_ok": recon_ok,
                "lifecycle_state_counts_F": f["landmark_lifecycle_state"].value_counts(dropna=False).to_dict(),
                "lifecycle_state_counts_R": r["landmark_lifecycle_state"].value_counts(dropna=False).to_dict(),
            }
            cells.append(cell)
            ok = ok and match and nesting and dup_f == 0 and nonneg and recon_ok

    # Identical F customers across landmarks within partition
    cross: dict[str, Any] = {}
    for partition in cfg.analysis["development_partitions"]:
        f30 = set(
            slice_population(df, partition=partition, landmark=30, population="F")["msno"]
        )
        f60 = set(
            slice_population(df, partition=partition, landmark=60, population="F")["msno"]
        )
        cross[partition] = {
            "n_L30": len(f30),
            "n_L60": len(f60),
            "identical": f30 == f60,
            "symmetric_diff": len(f30 ^ f60),
        }
        ok = ok and (f30 == f60)

    train_msno = set(
        slice_population(df, partition="initial_train", landmark=30, population="F")["msno"]
    )
    val_msno = set(
        slice_population(df, partition="validation", landmark=30, population="F")["msno"]
    )
    overlap = len(train_msno & val_msno)
    ok = ok and overlap == 0

    return {
        "ok": ok,
        "cells": cells,
        "identical_F_customers_across_landmarks": cross,
        "train_validation_customer_overlap": overlap,
        "predictor_columns": list(ALL_PREDICTOR_NAMES),
    }


def np_allclose(a, b, rtol: float = 1e-9, atol: float = 1e-6) -> bool:
    import numpy as np

    return bool(np.allclose(a, b, rtol=rtol, atol=atol, equal_nan=False))
