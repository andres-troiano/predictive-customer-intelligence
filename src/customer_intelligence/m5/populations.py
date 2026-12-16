"""Development-only pooled populations for final refit."""

from __future__ import annotations

from typing import Any

import duckdb
import numpy as np
import pandas as pd

from customer_intelligence.m4.config import M4C1Config, load_m4_c1_config
from customer_intelligence.m4.data import (
    connect,
    load_development_landmarks,
    reconcile_populations,
    slice_population,
)
from customer_intelligence.m4.h150_data import build_h150_structured_frame
from customer_intelligence.m5.config import M5AConfig


def m4_c1_for_paths(cfg: M5AConfig) -> M4C1Config:
    """Reuse M4.C1 loader with M5.A landmark/path overrides for development loaders."""
    base = load_m4_c1_config(repo_root=cfg.repo_root, config_path=cfg.path("m4_c1_config"))
    raw = dict(base.raw)
    paths = dict(raw["paths"])
    paths["m1c_landmarks_glob"] = cfg.raw["paths"]["m1c_landmarks_glob"]
    paths["interim_dir"] = cfg.raw["paths"]["interim_dir"]
    paths["artifacts_dir"] = cfg.raw["paths"]["artifacts_dir"]
    raw["paths"] = paths
    analysis = dict(raw["analysis"])
    analysis["development_partitions"] = list(cfg.raw["development_partitions"])
    analysis["excluded_partitions"] = list(cfg.raw["excluded_partitions"])
    analysis["expected_counts"] = cfg.raw["expected_partition_counts"]
    raw["analysis"] = analysis
    raw["resources"] = cfg.resources
    return M4C1Config(repo_root=cfg.repo_root, raw=raw)


def load_pooled_development(cfg: M5AConfig) -> tuple[pd.DataFrame, duckdb.DuckDBPyConnection, M4C1Config]:
    m4cfg = m4_c1_for_paths(cfg)
    con = connect(m4cfg)
    df = load_development_landmarks(m4cfg, con)
    bad = set(df["temporal_partition"].unique()) - {"initial_train", "validation"}
    if bad:
        raise RuntimeError(f"Held-out or excluded partitions leaked into M5.A frame: {bad}")
    return df, con, m4cfg


def pool_population(
    df: pd.DataFrame,
    *,
    landmark: int,
    population: str,
) -> pd.DataFrame:
    """Concatenate initial_train ∪ validation for one population/landmark."""
    parts = [
        slice_population(df, partition="initial_train", landmark=landmark, population=population),
        slice_population(df, partition="validation", landmark=landmark, population=population),
    ]
    out = pd.concat(parts, ignore_index=True)
    out["population"] = population
    out["refit_pool"] = "initial_train_union_validation"
    return out


def reconcile_pooled(cfg: M5AConfig, df: pd.DataFrame, m4cfg: M4C1Config) -> dict[str, Any]:
    """Reconcile partition cells, pooled counts, nesting, keys, and labels."""
    part = reconcile_populations(df, m4cfg)
    expected_pooled = cfg.raw["expected_pooled_counts"]
    pooled_cells: list[dict[str, Any]] = []
    ok = bool(part["ok"])
    discrepancies: list[str] = []

    for L in cfg.landmarks_days:
        f = pool_population(df, landmark=L, population="F")
        r = pool_population(df, landmark=L, population="R")
        s = pool_population(df, landmark=L, population="S")
        counts = {"F": int(len(f)), "R": int(len(r)), "S": int(len(s))}
        exp = {k: int(v) for k, v in expected_pooled[str(L)].items()}
        match = counts == exp
        f_keys = set(zip(f["msno"].astype(str), f["landmark_days"].astype(int)))
        r_keys = set(zip(r["msno"].astype(str), r["landmark_days"].astype(int)))
        s_keys = set(zip(s["msno"].astype(str), s["landmark_days"].astype(int)))
        nesting = r_keys <= f_keys and s_keys <= r_keys
        dup = int(f.duplicated(["msno", "landmark_days"]).sum())
        y = f["remaining_payments_ntd"].to_numpy(dtype=float)
        recon = f["observed_payments_ntd"].to_numpy(dtype=float) + y
        total = f["total_h180_payments_ntd"].to_numpy(dtype=float)
        identity_ok = bool(np.allclose(recon, total, rtol=1e-9, atol=1e-6))
        null_y = int(f["remaining_payments_ntd"].isna().sum())
        cell = {
            "landmark_days": L,
            "counts": counts,
            "expected": exp,
            "counts_match": match,
            "nesting_S_subseteq_R_subseteq_F": nesting,
            "duplicate_keys_F": dup,
            "monetary_identity_ok": identity_ok,
            "null_remaining_payments": null_y,
            "targets_nonnegative": bool((y >= 0).all()) if len(y) else True,
        }
        pooled_cells.append(cell)
        if not match:
            discrepancies.append(f"L{L} pooled counts {counts} != expected {exp}")
            ok = False
        if not nesting:
            discrepancies.append(f"L{L} nesting S⊆R⊆F failed")
            ok = False
        if dup or null_y or not identity_ok:
            discrepancies.append(f"L{L} key/label integrity failure")
            ok = False

    # Identical F customer IDs across landmarks (pooled)
    f30 = set(pool_population(df, landmark=30, population="F")["msno"].astype(str))
    f60 = set(pool_population(df, landmark=60, population="F")["msno"].astype(str))
    identical_f = f30 == f60
    if not identical_f:
        discrepancies.append(
            f"Pooled F customer IDs differ across landmarks: |Δ|={len(f30 ^ f60)}"
        )
        ok = False

    train_ids = set(
        slice_population(df, partition="initial_train", landmark=30, population="F")["msno"].astype(
            str
        )
    )
    val_ids = set(
        slice_population(df, partition="validation", landmark=30, population="F")["msno"].astype(str)
    )
    overlap = len(train_ids & val_ids)
    if overlap:
        discrepancies.append(f"Train/validation customer overlap: {overlap}")
        ok = False

    return {
        "ok": ok,
        "partition_reconciliation": part,
        "pooled_cells": pooled_cells,
        "identical_F_customer_ids_across_landmarks": {
            "identical": identical_f,
            "n_L30": len(f30),
            "n_L60": len(f60),
            "symmetric_diff": len(f30 ^ f60),
        },
        "train_validation_customer_overlap": overlap,
        "discrepancies": discrepancies,
        "cutoff": cfg.final_refit_cutoff,
    }


def verify_label_availability_at_refit_cutoff(
    cfg: M5AConfig,
    df: pd.DataFrame,
    survival_customers: pd.DataFrame,
) -> dict[str, Any]:
    """Assert monetary and survival labels usable for every pooled training observation."""
    issues: list[str] = []
    monetary: dict[str, Any] = {}
    for L in cfg.landmarks_days:
        for pop in ("F", "R", "S"):
            pool = pool_population(df, landmark=L, population=pop)
            # Partition-specific availability already enforced at load.
            n = len(pool)
            n_null = int(pool["remaining_payments_ntd"].isna().sum())
            n_immature = int((~pool["monetary_label_mature"].astype(bool)).sum())
            monetary[f"L{L}_{pop}"] = {
                "n": n,
                "null_target": n_null,
                "immature": n_immature,
            }
            if n_null or n_immature:
                issues.append(f"Monetary label unavailable for L{L} {pop}")

    survival: dict[str, Any] = {}
    sc = survival_customers.copy()
    sc["msno"] = sc["msno"].astype(str)
    for L in cfg.landmarks_days:
        mask = (
            sc["temporal_partition"].isin(["initial_train", "validation"])
            & (sc["landmark_days"] == L)
            & sc["survival_risk_set_eligible"].astype(bool)
        )
        usable = mask & sc["outcome_usable"].astype(bool)
        follow = sc.loc[usable, "followup_complete_h150"].astype(bool)
        n_risk = int(mask.sum())
        n_usable = int(usable.sum())
        n_incomplete = int((~follow).sum()) if n_usable else 0
        survival[f"L{L}"] = {
            "n_risk_set_development": n_risk,
            "n_outcome_usable": n_usable,
            "n_incomplete_followup_among_usable": n_incomplete,
            "matches_expected_R": n_usable == int(cfg.raw["expected_pooled_counts"][str(L)]["R"]),
        }
        if n_usable != n_risk:
            issues.append(f"Survival L{L}: risk-set without usable outcomes: {n_risk - n_usable}")
        if n_incomplete:
            issues.append(f"Survival L{L}: incomplete H150 follow-up among usable: {n_incomplete}")
        if not survival[f"L{L}"]["matches_expected_R"]:
            issues.append(f"Survival L{L} usable count {n_usable} != expected R")

    # H150 vs H180 separation check on structured frame if built later; stub here
    return {
        "ok": not issues,
        "issues": issues,
        "monetary": monetary,
        "survival": survival,
        "refit_cutoff": cfg.final_refit_cutoff,
        "note": "Availability uses original partition availability columns; no held-out rows.",
    }


def load_h150_pooled(cfg: M5AConfig, m4cfg: M4C1Config) -> tuple[pd.DataFrame, dict[str, Any]]:
    frame, meta = build_h150_structured_frame(
        m4cfg,
        m1a_duckdb=str(cfg.path("m1a_duckdb")),
    )
    # Ensure no held-out
    if (frame["temporal_partition"] == "held_out").any():
        raise RuntimeError("held_out leaked into H150 structured frame")
    return frame, meta


def verify_h150_h180_separation(h150: pd.DataFrame, df_s_h180: pd.DataFrame) -> dict[str, Any]:
    """Confirm Y_early != remaining_payments_ntd identity and tail contribution exists."""
    left = h150[["msno", "landmark_days", "y_early", "y_tail"]].copy()
    left["msno"] = left["msno"].astype(str)
    right = df_s_h180[["msno", "landmark_days", "remaining_payments_ntd"]].copy()
    right["msno"] = right["msno"].astype(str)
    m = left.merge(right, on=["msno", "landmark_days"], how="inner", validate="one_to_one")
    # On structured S, remaining H180 = early + tail (eligible payments definition)
    sum_et = m["y_early"].to_numpy(dtype=float) + m["y_tail"].to_numpy(dtype=float)
    rem = m["remaining_payments_ntd"].to_numpy(dtype=float)
    identity = bool(np.allclose(sum_et, rem, rtol=1e-9, atol=1e-6))
    n_tail_pos = int((m["y_tail"] > 0).sum())
    n_diff_early_vs_rem = int((np.abs(m["y_early"] - m["remaining_payments_ntd"]) > 1e-6).sum())
    return {
        "ok": identity and n_diff_early_vs_rem > 0,
        "early_plus_tail_equals_remaining_h180": identity,
        "n_customers": int(len(m)),
        "n_with_positive_tail": n_tail_pos,
        "n_where_y_early_differs_from_remaining_h180": n_diff_early_vs_rem,
    }
