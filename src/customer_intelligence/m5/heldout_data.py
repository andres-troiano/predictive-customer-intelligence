"""Outcome-blind held-out landmark loading with column projection at source."""

from __future__ import annotations

from typing import Any

import duckdb
import numpy as np
import pandas as pd

from customer_intelligence.m4.features import add_derived_indicators
from customer_intelligence.m5.config_b import M5BConfig
from customer_intelligence.m5.heldout_contract import (
    ALLOWED_COLUMNS,
    FORBIDDEN_OUTCOME_COLUMNS,
    assert_no_forbidden_columns,
    assert_only_allowed_columns,
)


def connect(cfg: M5BConfig) -> duckdb.DuckDBPyConnection:
    con = duckdb.connect()
    con.execute(f"PRAGMA threads={int(cfg.resources.get('duckdb_threads', 4))}")
    con.execute(f"PRAGMA memory_limit='{cfg.resources.get('duckdb_memory_limit', '12GB')}'")
    return con


def load_heldout_landmarks_blind(cfg: M5BConfig, con: duckdb.DuckDBPyConnection) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load held-out landmarks with explicit allowlist projection — never SELECT *."""
    glob = str(cfg.repo_root / cfg.raw["paths"]["m1c_landmarks_glob"])
    ho = cfg.raw["held_out"]
    # Ensure forbidden columns are never requested
    for col in ALLOWED_COLUMNS:
        if col in FORBIDDEN_OUTCOME_COLUMNS:
            raise RuntimeError(f"Internal error: {col} is both allowed and forbidden")

    select_list = ", ".join(f'"{c}"' for c in ALLOWED_COLUMNS)
    # Administrative maturity also derived in SQL for reconciliation (not remaining payments)
    sql = f"""
    SELECT
      {select_list},
      ((acquisition_date + INTERVAL 180 DAY) <= DATE '{ho["observation_end"]}') AS maturity_derived_admin
    FROM read_parquet('{glob}')
    WHERE temporal_partition = '{ho["partition"]}'
      AND landmark_days IN (30, 60)
      AND acquisition_date >= DATE '{ho["acquisition_start"]}'
      AND acquisition_date <= DATE '{ho["acquisition_end"]}'
      AND landmark_within_observation
      AND monetary_label_mature
    """
    # Verify projection list does not contain forbidden names before execute
    assert_no_forbidden_columns(ALLOWED_COLUMNS, context="ALLOWED_COLUMNS contract")

    df = con.execute(sql).df()
    loaded_cols = [c for c in df.columns if c != "maturity_derived_admin"]
    assert_only_allowed_columns(loaded_cols, context="held-out DuckDB projection result")

    if df.empty:
        raise RuntimeError("No held-out landmark rows loaded under blind contract")
    if set(df["temporal_partition"].unique()) != {"held_out"}:
        raise RuntimeError("Non-held_out partitions leaked into M5.B frame")

    # Reconcile administrative maturity flag vs derived calendar rule
    mature_ok = bool(
        (df["monetary_label_mature"].astype(bool) == df["maturity_derived_admin"].astype(bool)).all()
    )
    if not mature_ok:
        raise RuntimeError("monetary_label_mature disagrees with A+180 <= observation_end")

    df = df.drop(columns=["maturity_derived_admin"])
    df["msno"] = df["msno"].astype(str)
    df = add_derived_indicators(df)

    meta = {
        "source_glob": cfg.raw["paths"]["m1c_landmarks_glob"],
        "partition": ho["partition"],
        "acquisition_window": [ho["acquisition_start"], ho["acquisition_end"]],
        "observation_end": ho["observation_end"],
        "allowed_columns": list(ALLOWED_COLUMNS),
        "forbidden_columns_excluded": list(FORBIDDEN_OUTCOME_COLUMNS),
        "projection": "explicit_allowlist_at_duckdb_boundary",
        "n_rows_loaded": int(len(df)),
        "maturity_admin_reconciled": True,
        "outcome_columns_accessed": False,
    }
    return df, meta


def slice_pop(df: pd.DataFrame, *, landmark: int, population: str) -> pd.DataFrame:
    mask = (df["landmark_days"] == landmark) & df["monetary_label_mature"].astype(bool)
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


def reconcile_heldout_populations(cfg: M5BConfig, df: pd.DataFrame, con: duckdb.DuckDBPyConnection) -> dict[str, Any]:
    expected = cfg.raw["expected_counts"]
    cells = []
    ok = True
    discrepancies: list[str] = []
    for L in cfg.landmarks_days:
        f = slice_pop(df, landmark=L, population="F")
        r = slice_pop(df, landmark=L, population="R")
        s = slice_pop(df, landmark=L, population="S")
        counts = {"F": int(len(f)), "R": int(len(r)), "S": int(len(s))}
        exp = {k: int(v) for k, v in expected[str(L)].items()}
        match = counts == exp
        f_keys = set(zip(f["msno"], f["landmark_days"]))
        r_keys = set(zip(r["msno"], r["landmark_days"]))
        s_keys = set(zip(s["msno"], s["landmark_days"]))
        nesting = r_keys <= f_keys and s_keys <= r_keys
        dup = int(f.duplicated(["msno", "landmark_days"]).sum())
        cell = {
            "landmark_days": L,
            "counts": counts,
            "expected": exp,
            "counts_match": match,
            "nesting_S_subseteq_R_subseteq_F": nesting,
            "duplicate_keys_F": dup,
            "n_expire_at_landmark_R": int(
                (r["remaining_entitlement_days"] == 0).sum()
            ),
        }
        cells.append(cell)
        if not match:
            discrepancies.append(f"L{L} counts {counts} != {exp}")
            ok = False
        if not nesting or dup:
            discrepancies.append(f"L{L} nesting/dup failure")
            ok = False

    f30 = set(slice_pop(df, landmark=30, population="F")["msno"])
    f60 = set(slice_pop(df, landmark=60, population="F")["msno"])
    identical_f = f30 == f60
    if not identical_f:
        discrepancies.append(f"F customer IDs differ across landmarks |Δ|={len(f30 ^ f60)}")
        ok = False

    # Disjoint from development — keys only
    glob = str(cfg.repo_root / cfg.raw["paths"]["m1c_landmarks_glob"])
    overlap = con.execute(
        f"""
        WITH ho AS (
          SELECT DISTINCT CAST(msno AS VARCHAR) AS msno
          FROM read_parquet('{glob}')
          WHERE temporal_partition = 'held_out'
        ),
        dev AS (
          SELECT DISTINCT CAST(msno AS VARCHAR) AS msno
          FROM read_parquet('{glob}')
          WHERE temporal_partition IN ('initial_train', 'validation')
        )
        SELECT COUNT(*) AS n FROM ho INNER JOIN dev USING (msno)
        """
    ).fetchone()[0]
    if int(overlap) != 0:
        discrepancies.append(f"held_out overlaps development customers: {overlap}")
        ok = False

    return {
        "ok": ok,
        "cells": cells,
        "identical_F_across_landmarks": {
            "identical": identical_f,
            "n": len(f30),
            "symmetric_diff": len(f30 ^ f60),
        },
        "train_validation_heldout_overlap": int(overlap),
        "discrepancies": discrepancies,
        "eligibility_lineage": {
            "F": "monetary_label_mature (admin A+180<=obs_end) ∧ landmark_within_observation",
            "R": "F ∧ survival_risk_set_eligible (PIT inclusive-active)",
            "S": "R ∧ structured_comparator_eligible (PIT plan_days=30 unambiguous)",
            "remaining_payments_ntd_not_used_for_membership": True,
        },
    }


def stable_replay_sample(df: pd.DataFrame, *, size: int, hash_mod: int) -> pd.DataFrame:
    """Outcome-independent deterministic sample via stable hash of msno."""
    keys = df["msno"].astype(str).to_numpy()
    # hashlib-free portable: use sum of ordinals (deterministic across processes)
    scores = np.array([sum(ord(c) for c in k) % hash_mod for k in keys], dtype=int)
    order = np.argsort(scores, kind="mergesort")
    idx = order[: min(size, len(order))]
    return df.iloc[idx].sort_values("msno", kind="mergesort").reset_index(drop=True)
