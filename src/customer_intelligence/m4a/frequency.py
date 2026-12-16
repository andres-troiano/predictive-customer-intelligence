"""Remaining payment count and amount frequency diagnostics."""

from __future__ import annotations

from typing import Any

import duckdb
import numpy as np
import pandas as pd

from customer_intelligence.m4a.config import M4AConfig
from customer_intelligence.m4a.distributions import _load_cell
from customer_intelligence.m4a.stats import summarize_continuous, variance_decomposition_by_count


def _count_distribution(n_rem: np.ndarray, bins: list[int]) -> dict[str, Any]:
    total = int(n_rem.size)
    out: dict[str, Any] = {"n": total, "exact": {}, "gt_max_bin": {}}
    for b in bins:
        c = int(np.sum(n_rem == b))
        out["exact"][str(b)] = {
            "n_customers": c,
            "share": (c / total) if total else None,
        }
    max_b = max(bins) if bins else 6
    c_gt = int(np.sum(n_rem > max_b))
    out["gt_max_bin"] = {
        "threshold": max_b,
        "n_customers": c_gt,
        "share": (c_gt / total) if total else None,
    }
    return out


def characterize_frequency_cell(
    df: pd.DataFrame, cfg: M4AConfig, *, meta: dict[str, Any]
) -> dict[str, Any]:
    n_rem = df["n_remaining"].to_numpy(dtype=int)
    n_days = df["n_remaining_days"].to_numpy(dtype=int)
    y = df["y"].to_numpy(dtype=float)
    count_dist = _count_distribution(n_rem, cfg.payment_count_exact_bins)
    days_dist = _count_distribution(n_days, cfg.payment_count_exact_bins)

    # By exact count category (collapse > max bin)
    max_b = max(cfg.payment_count_exact_bins)
    cat = np.where(n_rem > max_b, max_b + 1, n_rem)
    by_count: list[dict[str, Any]] = []
    for k in list(cfg.payment_count_exact_bins) + [max_b + 1]:
        mask = cat == k
        sub_y = y[mask]
        label = f">{k}" if k <= max_b else f">{max_b}"
        row: dict[str, Any] = {
            "n_remaining_category": label,
            "n_customers": int(mask.sum()),
            "share_customers": float(mask.mean()) if len(y) else None,
            "mean_y": float(sub_y.mean()) if mask.any() else None,
            "std_y": float(sub_y.std(ddof=0)) if mask.any() else None,
        }
        if k > 0 and mask.any():
            # customer-level mean of per-customer mean remaining payment
            means = df.loc[mask, "mean_remaining_payment"].to_numpy(dtype=float)
            row["mean_of_customer_mean_payment"] = float(np.nanmean(means))
        by_count.append(row)

    var_decomp = variance_decomposition_by_count(y, n_rem)

    # Event-weighted payment amounts: need raw remaining events
    # Approximated via customer max/mean fields for cell-level; event-level loaded separately
    same_day_frac = float(df["has_same_day_multi_payment"].mean()) if len(df) else None

    return {
        **meta,
        "n_remaining_distribution": count_dist,
        "n_remaining_days_distribution": days_dist,
        "n_remaining_summary": summarize_continuous(
            n_rem, percentiles=[0, 25, 50, 75, 90, 95, 99, 100]
        ),
        "n_remaining_days_summary": summarize_continuous(
            n_days, percentiles=[0, 25, 50, 75, 90, 95, 99, 100]
        ),
        "by_count_category": by_count,
        "variance_decomposition": var_decomp,
        "frac_customers_same_day_multi_remaining_payment": same_day_frac,
        "note": (
            "N_remaining is retrospective; never a landmark feature. "
            "Variance decomposition uses population moments over customers."
        ),
    }


def event_level_payment_amounts(
    con: duckdb.DuckDBPyConnection, cfg: M4AConfig
) -> list[dict[str, Any]]:
    """Event-weighted amount summaries by analytical cell."""
    rows: list[dict[str, Any]] = []
    for partition in cfg.development_partitions:
        for landmark in cfg.landmarks_days:
            for population in ("full_monetary", "structured"):
                filt = (
                    "AND lm.structured_comparator_eligible"
                    if population == "structured"
                    else ""
                )
                df = con.execute(
                    f"""
                    SELECT p.actual_amount_paid AS amount
                    FROM analysis.dev_landmarks lm
                    JOIN analysis.dev_payment_events p
                      ON lm.msno = p.msno
                     AND p.transaction_date > lm.landmark_date
                     AND p.transaction_date <= lm.h180_end
                    WHERE lm.temporal_partition = '{partition}'
                      AND lm.landmark_days = {int(landmark)}
                      {filt}
                    """
                ).df()
                amt = df["amount"].to_numpy(dtype=float) if len(df) else np.array([])
                rows.append(
                    {
                        "temporal_partition": partition,
                        "landmark_days": landmark,
                        "population": population,
                        "n_events": int(len(amt)),
                        "event_weighted_amount_summary": summarize_continuous(
                            amt, percentiles=[1, 5, 25, 50, 75, 90, 95, 99]
                        ),
                    }
                )
    return rows


def customer_positive_mean_amounts(
    con: duckdb.DuckDBPyConnection, cfg: M4AConfig
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for partition in cfg.development_partitions:
        for landmark in cfg.landmarks_days:
            for population in ("full_monetary", "structured"):
                df = _load_cell(con, partition, landmark, population)
                pos = df.loc[df["n_remaining"] > 0, "mean_remaining_payment"].to_numpy(
                    dtype=float
                )
                rows.append(
                    {
                        "temporal_partition": partition,
                        "landmark_days": landmark,
                        "population": population,
                        "n_customers_with_payments": int(len(pos)),
                        "customer_mean_payment_summary": summarize_continuous(
                            pos, percentiles=[1, 5, 25, 50, 75, 90, 95, 99]
                        ),
                    }
                )
    return rows


def run_frequency_diagnostics(con: duckdb.DuckDBPyConnection, cfg: M4AConfig) -> dict[str, Any]:
    cells: list[dict[str, Any]] = []
    for partition in cfg.development_partitions:
        for landmark in cfg.landmarks_days:
            for population in ("full_monetary", "structured"):
                df = _load_cell(con, partition, landmark, population)
                cells.append(
                    characterize_frequency_cell(
                        df,
                        cfg,
                        meta={
                            "temporal_partition": partition,
                            "landmark_days": landmark,
                            "population": population,
                            "n_customers": int(len(df)),
                        },
                    )
                )
    return {
        "cells": cells,
        "event_weighted_amounts": event_level_payment_amounts(con, cfg),
        "customer_weighted_positive_mean_amounts": customer_positive_mean_amounts(con, cfg),
    }
