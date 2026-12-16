"""H150 vs H180 monetary payment-date decomposition."""

from __future__ import annotations

from typing import Any

import duckdb
import numpy as np
import pandas as pd

from customer_intelligence.m4a.config import M4AConfig
from customer_intelligence.m4a.distributions import _load_cell
from customer_intelligence.m4a.stats import summarize_continuous


def _horizon_cell(df: pd.DataFrame, *, meta: dict[str, Any]) -> dict[str, Any]:
    y = df["y"].to_numpy(dtype=float)
    early = df["y_early"].to_numpy(dtype=float)
    tail = df["y_tail"].to_numpy(dtype=float)
    n = len(df)
    sum_y = float(y.sum())
    sum_tail = float(tail.sum())
    both_pos = (early > 0) & (tail > 0)
    early_only = (early > 0) & (tail == 0)
    tail_only = (early == 0) & (tail > 0)
    both_zero = (early == 0) & (tail == 0)
    return {
        **meta,
        "mean_y_early": float(early.mean()) if n else None,
        "mean_y_tail": float(tail.mean()) if n else None,
        "mean_y": float(y.mean()) if n else None,
        "frac_tail_positive": float((tail > 0).mean()) if n else None,
        "frac_early_zero_tail_positive": float(tail_only.mean()) if n else None,
        "frac_early_positive_tail_zero": float(early_only.mean()) if n else None,
        "frac_both_positive": float(both_pos.mean()) if n else None,
        "frac_both_zero": float(both_zero.mean()) if n else None,
        "share_remaining_value_in_tail": (sum_tail / sum_y) if sum_y != 0 else None,
        "sum_y_early": float(early.sum()),
        "sum_y_tail": float(tail.sum()),
        "sum_y": sum_y,
    }


def run_horizon_decomposition(con: duckdb.DuckDBPyConnection, cfg: M4AConfig) -> dict[str, Any]:
    cells: list[dict[str, Any]] = []
    for partition in cfg.development_partitions:
        for landmark in cfg.landmarks_days:
            for population in ("full_monetary", "structured"):
                df = _load_cell(con, partition, landmark, population)
                # attach n_tail from facts
                facts = con.execute(
                    f"""
                    SELECT msno, n_tail_events, y_exact_age_150, y_exact_age_180
                    FROM analysis.remaining_payment_facts
                    WHERE temporal_partition = '{partition}'
                      AND landmark_days = {int(landmark)}
                    """
                ).df()
                df = df.merge(facts, on="msno", how="left")
                meta = {
                    "temporal_partition": partition,
                    "landmark_days": landmark,
                    "population": population,
                    "n_customers": int(len(df)),
                }
                cell = _horizon_cell(df, meta=meta)
                n_tail = df["n_tail_events"].fillna(0).to_numpy(dtype=int)
                cell["n_tail_events_distribution"] = {
                    str(k): int((n_tail == k).sum())
                    for k in range(0, 6)
                }
                cell["n_tail_events_gt5"] = int((n_tail > 5).sum())
                cell["n_tail_events_summary"] = summarize_continuous(
                    n_tail, percentiles=[0, 25, 50, 75, 90, 95, 99, 100]
                )
                sum_y = float(df["y"].sum())
                cell["share_remaining_value_exact_age_150"] = (
                    float(df["y_exact_age_150"].sum() / sum_y) if sum_y else None
                )
                cell["share_remaining_value_exact_age_180"] = (
                    float(df["y_exact_age_180"].sum() / sum_y) if sum_y else None
                )
                # identity check
                cell["identity_ok"] = bool(
                    np.allclose(
                        df["y_early"].to_numpy() + df["y_tail"].to_numpy(),
                        df["y"].to_numpy(),
                    )
                )
                cells.append(cell)

    # Structured by remaining entitlement bins
    structured_r: list[dict[str, Any]] = []
    for partition in cfg.development_partitions:
        for landmark in cfg.landmarks_days:
            df = con.execute(
                f"""
                SELECT
                  f.y_tail,
                  f.y_early,
                  f.label_remaining AS y,
                  lm.remaining_entitlement_days
                FROM analysis.remaining_payment_facts f
                JOIN analysis.dev_landmarks lm USING (msno, landmark_days, temporal_partition)
                WHERE f.temporal_partition = '{partition}'
                  AND f.landmark_days = {int(landmark)}
                  AND lm.structured_comparator_eligible
                """
            ).df()
            r = df["remaining_entitlement_days"]
            bins = pd.Series(index=df.index, dtype=object)
            bins[r.isna()] = "missing"
            bins[r == 0] = "r0"
            bins[(r > 0) & (r <= 15)] = "r1_15"
            bins[(r > 15) & (r < 30)] = "r16_29"
            bins[r == 30] = "r30"
            bins[r > 30] = "r_gt_30"
            df["r_bin"] = bins
            for key, g in df.groupby("r_bin"):
                y = g["y"].to_numpy(dtype=float)
                tail = g["y_tail"].to_numpy(dtype=float)
                structured_r.append(
                    {
                        "temporal_partition": partition,
                        "landmark_days": landmark,
                        "r_bin": str(key),
                        "n_customers": int(len(g)),
                        "mean_y_tail": float(tail.mean()),
                        "frac_tail_positive": float((tail > 0).mean()),
                        "share_value_in_tail": float(tail.sum() / y.sum()) if y.sum() else None,
                    }
                )

    return {
        "definition": (
            "Y_early = sum eligible payments with T < txn <= A+150; "
            "Y_tail = sum with A+150 < txn <= A+180; payment-date decomposition only."
        ),
        "cells": cells,
        "structured_tail_by_remaining_entitlement": structured_r,
    }
