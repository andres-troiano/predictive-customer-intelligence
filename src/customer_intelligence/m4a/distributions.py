"""Remaining-payment target distribution diagnostics."""

from __future__ import annotations

from typing import Any

import duckdb
import numpy as np
import pandas as pd

from customer_intelligence.m4a.config import M4AConfig
from customer_intelligence.m4a.stats import (
    concentration_shares,
    summarize_continuous,
    zero_positive_split,
)


def _cell_filter(population: str) -> str:
    if population == "structured":
        return "AND lm.structured_comparator_eligible"
    return ""


def _load_cell(
    con: duckdb.DuckDBPyConnection, partition: str, landmark: int, population: str
) -> pd.DataFrame:
    filt = _cell_filter(population)
    return con.execute(
        f"""
        SELECT
          lm.msno,
          lm.remaining_payments_ntd AS y,
          f.n_remaining,
          f.n_remaining_days,
          f.max_remaining_payment,
          f.mean_remaining_payment,
          f.y_early,
          f.y_tail,
          s.has_same_day_multi_payment,
          s.max_payments_on_one_day,
          lm.observable_plan_days,
          lm.n_observed_payments,
          lm.landmark_lifecycle_state
        FROM analysis.dev_landmarks lm
        JOIN analysis.remaining_payment_facts f
          ON lm.msno = f.msno
         AND lm.landmark_days = f.landmark_days
         AND lm.temporal_partition = f.temporal_partition
        JOIN analysis.remaining_same_day s
          ON lm.msno = s.msno
         AND lm.landmark_days = s.landmark_days
         AND lm.temporal_partition = s.temporal_partition
        WHERE lm.temporal_partition = '{partition}'
          AND lm.landmark_days = {int(landmark)}
          {filt}
        """
    ).df()


def characterize_target_cell(
    df: pd.DataFrame, cfg: M4AConfig, *, meta: dict[str, Any]
) -> dict[str, Any]:
    y = df["y"].to_numpy(dtype=float)
    zp = zero_positive_split(y)
    summary = summarize_continuous(
        y, percentiles=cfg.percentiles, skewness_convention=cfg.skewness_convention
    )
    pos = y[y > 0]
    pos_summary = summarize_continuous(
        pos, percentiles=cfg.percentiles, skewness_convention=cfg.skewness_convention
    )
    conc = concentration_shares(
        y, fractions=cfg.concentration_fractions, ids=df["msno"].astype(str).tolist()
    )
    # High-value thresholds from empirical quantiles of this cell
    high: dict[str, Any] = {}
    for q in cfg.high_value_quantiles:
        thr = float(np.percentile(y, 100 * q)) if len(y) else None
        high[str(q)] = {
            "threshold_y": thr,
            "n_exceeding": int(np.sum(y > thr)) if thr is not None else 0,
            "frac_exceeding": float(np.mean(y > thr)) if thr is not None and len(y) else None,
        }

    # Most frequent exact amounts
    vc = df["y"].value_counts().head(cfg.top_exact_amounts)
    n = len(df)
    top_amounts = [
        {
            "amount_ntd": float(amt),
            "n_customers": int(cnt),
            "share_customers": float(cnt / n) if n else None,
        }
        for amt, cnt in vc.items()
    ]
    # Cumulative share over top exact amounts ranked by frequency
    cum = 0
    for row in top_amounts:
        cum += row["n_customers"]
        row["cumulative_share_customers"] = float(cum / n) if n else None

    # Extreme-value aggregate associations (top 0.1% or top 50, whichever smaller useful)
    k_ext = max(1, min(50, int(round(0.001 * n)))) if n else 0
    extreme: dict[str, Any] = {"k": k_ext}
    if k_ext and n:
        order = np.argsort(-y)
        top_idx = order[:k_ext]
        rest_idx = order[k_ext:]
        top = df.iloc[top_idx]
        rest = df.iloc[rest_idx] if len(rest_idx) else top.iloc[0:0]

        def _mean(series: pd.Series) -> float | None:
            return float(series.mean()) if len(series) else None

        extreme["top_mean_y"] = _mean(top["y"])
        extreme["rest_mean_y"] = _mean(rest["y"]) if len(rest) else None
        extreme["top_mean_n_remaining"] = _mean(top["n_remaining"])
        extreme["rest_mean_n_remaining"] = _mean(rest["n_remaining"]) if len(rest) else None
        extreme["top_mean_max_payment"] = _mean(top["max_remaining_payment"])
        extreme["rest_mean_max_payment"] = (
            _mean(rest["max_remaining_payment"]) if len(rest) else None
        )
        extreme["top_share_plan_days_gt_30"] = (
            float((top["observable_plan_days"].fillna(-1) > 30).mean()) if len(top) else None
        )
        extreme["rest_share_plan_days_gt_30"] = (
            float((rest["observable_plan_days"].fillna(-1) > 30).mean()) if len(rest) else None
        )
        extreme["top_share_same_day_multi"] = float(top["has_same_day_multi_payment"].mean())
        extreme["rest_share_same_day_multi"] = (
            float(rest["has_same_day_multi_payment"].mean()) if len(rest) else None
        )

    return {
        **meta,
        "missing_target_count": 0,
        "zero_positive": zp,
        "all_y": summary,
        "positive_y": pos_summary,
        "concentration": conc,
        "high_value_thresholds": high,
        "top_exact_amounts": top_amounts,
        "extremes_aggregate": extreme,
    }


def run_target_distributions(con: duckdb.DuckDBPyConnection, cfg: M4AConfig) -> dict[str, Any]:
    cells: list[dict[str, Any]] = []
    for partition in cfg.development_partitions:
        for landmark in cfg.landmarks_days:
            for population in ("full_monetary", "structured"):
                df = _load_cell(con, partition, landmark, population)
                cells.append(
                    characterize_target_cell(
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
        "skewness_convention": cfg.skewness_convention,
        "concentration_tie_rule": cfg.concentration_tie_rule,
        "note": "No winsorization/clipping/transformation applied to Y.",
    }
