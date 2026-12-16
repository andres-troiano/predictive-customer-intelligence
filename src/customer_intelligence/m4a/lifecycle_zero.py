"""Zero-payment and lifecycle / observable-group diagnostics (full monetary)."""

from __future__ import annotations

from typing import Any

import duckdb
import pandas as pd

from customer_intelligence.m4a.config import M4AConfig


def _group_stats(df: pd.DataFrame, group_col: str) -> list[dict[str, Any]]:
    total_y = float(df["y"].sum()) if len(df) else 0.0
    n_total = len(df)
    rows: list[dict[str, Any]] = []
    for key, g in df.groupby(group_col, dropna=False):
        y = g["y"].to_numpy(dtype=float)
        n = len(g)
        pos = y[y > 0]
        rows.append(
            {
                "group": None if pd.isna(key) else (str(key) if not isinstance(key, (int, float)) else key),
                "n_customers": n,
                "share_customers": (n / n_total) if n_total else None,
                "frac_zero": float((y == 0).mean()) if n else None,
                "mean_y": float(y.mean()) if n else None,
                "median_y": float(np_median(y)) if n else None,
                "mean_y_positive": float(pos.mean()) if len(pos) else None,
                "share_of_total_remaining_value": (
                    float(y.sum() / total_y) if total_y != 0 else None
                ),
            }
        )
    rows.sort(key=lambda r: (-(r["n_customers"] or 0), str(r["group"])))
    return rows


def np_median(y) -> float:
    import numpy as np

    return float(np.median(y))


def _bin_remaining_entitlement(r: pd.Series) -> pd.Series:
    out = pd.Series(index=r.index, dtype=object)
    out[r.isna()] = "missing"
    out[r == 0] = "r0"
    out[(r > 0) & (r <= 7)] = "r1_7"
    out[(r > 7) & (r <= 15)] = "r8_15"
    out[(r > 15) & (r <= 29)] = "r16_29"
    out[r == 30] = "r30"
    out[r > 30] = "r_gt_30"
    return out


def run_lifecycle_zero_diagnostics(
    con: duckdb.DuckDBPyConnection, cfg: M4AConfig
) -> dict[str, Any]:
    cells: list[dict[str, Any]] = []
    for partition in cfg.development_partitions:
        for landmark in cfg.landmarks_days:
            df = con.execute(
                f"""
                SELECT
                  remaining_payments_ntd AS y,
                  landmark_lifecycle_state,
                  observable_plan_days,
                  observable_is_auto_renew,
                  remaining_entitlement_days,
                  expire_equals_landmark,
                  n_observed_payments
                FROM analysis.dev_landmarks
                WHERE temporal_partition = '{partition}'
                  AND landmark_days = {int(landmark)}
                """
            ).df()
            df["r_bin"] = _bin_remaining_entitlement(df["remaining_entitlement_days"])
            df["n_obs_pay_bin"] = df["n_observed_payments"].clip(upper=5).astype(str)
            df.loc[df["n_observed_payments"] > 5, "n_obs_pay_bin"] = "gt5"
            cells.append(
                {
                    "temporal_partition": partition,
                    "landmark_days": landmark,
                    "population": "full_monetary",
                    "n_customers": int(len(df)),
                    "by_lifecycle_state": _group_stats(df, "landmark_lifecycle_state"),
                    "by_observable_plan_days": _group_stats(df, "observable_plan_days"),
                    "by_auto_renew": _group_stats(df, "observable_is_auto_renew"),
                    "by_remaining_entitlement_bin": _group_stats(df, "r_bin"),
                    "by_expire_equals_landmark": _group_stats(df, "expire_equals_landmark"),
                    "by_n_observed_payments_bin": _group_stats(df, "n_obs_pay_bin"),
                }
            )
    return {
        "cells": cells,
        "note": (
            "Lifecycle state is the existing landmark_lifecycle_state from M1.C "
            "(prefix-observable). Categories are not merged."
        ),
    }
