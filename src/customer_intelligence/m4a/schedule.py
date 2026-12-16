"""Hypothetical renewal-schedule diagnostics for the structured comparator."""

from __future__ import annotations

from datetime import timedelta
from typing import Any

import duckdb
import numpy as np
import pandas as pd

from customer_intelligence.m4a.config import M4AConfig
from customer_intelligence.m4a.stats import (
    classify_payment_vs_expire,
    hypothetical_renewal_grid,
    summarize_continuous,
)


def _e0_bin(delta: int | None) -> str:
    if delta is None:
        return "missing"
    if delta == 0:
        return "e0_eq_t"
    if 1 <= delta <= 7:
        return "d1_7"
    if 8 <= delta <= 15:
        return "d8_15"
    if 16 <= delta <= 29:
        return "d16_29"
    if delta == 30:
        return "d30"
    if delta > 30:
        return "d_gt_30"
    return "d_negative"


def run_schedule_diagnostics(con: duckdb.DuckDBPyConnection, cfg: M4AConfig) -> dict[str, Any]:
    """Descriptive only — not an approved predictive renewal model."""
    cells: list[dict[str, Any]] = []
    first_pay_rows: list[dict[str, Any]] = []

    for partition in cfg.development_partitions:
        for landmark in cfg.landmarks_days:
            lm = con.execute(
                f"""
                SELECT
                  msno,
                  landmark_date,
                  acquisition_date,
                  h150_end,
                  h180_end,
                  remaining_entitlement_days,
                  expire_equals_landmark,
                  acquisition_episode_id
                FROM analysis.dev_landmarks
                WHERE temporal_partition = '{partition}'
                  AND landmark_days = {int(landmark)}
                  AND structured_comparator_eligible
                """
            ).df()
            # E0 = landmark_date + remaining_entitlement_days (active structured)
            lm["e0"] = lm.apply(
                lambda r: (
                    r["landmark_date"] + timedelta(days=int(r["remaining_entitlement_days"]))
                    if pd.notna(r["remaining_entitlement_days"])
                    else None
                ),
                axis=1,
            )
            lm["delta_e0"] = lm["remaining_entitlement_days"]

            n_grid_h180 = []
            n_grid_h150 = []
            n_grid_tail = []
            has_opp_beyond_150 = []
            has_opp_exact_180 = []
            e0_bins: dict[str, int] = {}

            for _, r in lm.iterrows():
                e0 = r["e0"]
                if e0 is None:
                    n_grid_h180.append(0)
                    n_grid_h150.append(0)
                    n_grid_tail.append(0)
                    has_opp_beyond_150.append(False)
                    has_opp_exact_180.append(False)
                    e0_bins["missing"] = e0_bins.get("missing", 0) + 1
                    continue
                grid = hypothetical_renewal_grid(
                    landmark_date=r["landmark_date"],
                    expire_at_landmark=e0,
                    acquisition_date=r["acquisition_date"],
                    horizon_days=cfg.horizon_days,
                    plan_days=30,
                )
                g150 = [d for d in grid if d <= r["h150_end"]]
                gtail = [d for d in grid if d > r["h150_end"]]
                n_grid_h180.append(len(grid))
                n_grid_h150.append(len(g150))
                n_grid_tail.append(len(gtail))
                has_opp_beyond_150.append(len(gtail) > 0)
                has_opp_exact_180.append(r["h180_end"] in grid)
                b = _e0_bin(int(r["delta_e0"]) if pd.notna(r["delta_e0"]) else None)
                e0_bins[b] = e0_bins.get(b, 0) + 1

            n = len(lm)
            cells.append(
                {
                    "temporal_partition": partition,
                    "landmark_days": landmark,
                    "n_structured": n,
                    "frac_e0_equals_t": float(lm["expire_equals_landmark"].mean()) if n else None,
                    "delta_e0_summary": summarize_continuous(
                        lm["delta_e0"].dropna().to_numpy(dtype=float),
                        percentiles=[0, 5, 25, 50, 75, 90, 95, 100],
                    ),
                    "delta_e0_bins": {
                        k: {"n": v, "share": v / n if n else None} for k, v in sorted(e0_bins.items())
                    },
                    "n_grid_through_h180_summary": summarize_continuous(
                        np.asarray(n_grid_h180, dtype=float),
                        percentiles=[0, 25, 50, 75, 90, 100],
                    ),
                    "n_grid_through_h150_summary": summarize_continuous(
                        np.asarray(n_grid_h150, dtype=float),
                        percentiles=[0, 25, 50, 75, 90, 100],
                    ),
                    "n_grid_tail_summary": summarize_continuous(
                        np.asarray(n_grid_tail, dtype=float),
                        percentiles=[0, 25, 50, 75, 90, 100],
                    ),
                    "frac_with_opportunity_beyond_h150": float(np.mean(has_opp_beyond_150))
                    if n
                    else None,
                    "frac_with_opportunity_exact_h180": float(np.mean(has_opp_exact_180))
                    if n
                    else None,
                    "note_e0_eq_t": (
                        "E0=T is retained. Landmark-day payments are never remaining payments; "
                        "expire-on-landmark may still imply later grace renewals."
                    ),
                }
            )

            # First future eligible payment vs E0
            first = con.execute(
                f"""
                SELECT
                  lm.msno,
                  lm.landmark_date,
                  lm.acquisition_date,
                  lm.acquisition_episode_id,
                  lm.remaining_entitlement_days,
                  MIN(p.transaction_date) AS first_future_pay_date
                FROM analysis.dev_landmarks lm
                LEFT JOIN analysis.dev_payment_events p
                  ON lm.msno = p.msno
                 AND p.transaction_date > lm.landmark_date
                 AND p.transaction_date <= lm.h180_end
                WHERE lm.temporal_partition = '{partition}'
                  AND lm.landmark_days = {int(landmark)}
                  AND lm.structured_comparator_eligible
                GROUP BY 1, 2, 3, 4, 5
                """
            ).df()
            # Episode attribution for first payment via entitlement intervals
            ep = con.execute(
                f"""
                SELECT
                  CAST(msno AS VARCHAR) AS msno,
                  episode_id,
                  episode_start_date,
                  effective_churn_date,
                  reactivation_date
                FROM read_parquet('{cfg.m1b_episodes_parquet}')
                """
            ).df()
            # Restrict episodes to customers in first
            ep = ep[ep["msno"].isin(first["msno"])]

            offsets = []
            classes = {"before": 0, "exact": 0, "after": 0, "no_future_payment": 0, "missing_e0": 0}
            attribution = {
                "acquisition_episode": 0,
                "subsequent_or_reactivation": 0,
                "unresolved": 0,
                "no_payment": 0,
            }
            for _, r in first.iterrows():
                if pd.isna(r["remaining_entitlement_days"]):
                    classes["missing_e0"] += 1
                    continue
                e0 = r["landmark_date"] + timedelta(days=int(r["remaining_entitlement_days"]))
                if pd.isna(r["first_future_pay_date"]):
                    classes["no_future_payment"] += 1
                    attribution["no_payment"] += 1
                    continue
                pay = r["first_future_pay_date"]
                off = (pay - e0).days
                offsets.append(off)
                classes[classify_payment_vs_expire(pay, e0)] += 1
                # Attribution: acquisition episode if payment on/before confirmation
                # of first churn, else subsequent. Use episode covering payment date.
                cust_eps = ep[ep["msno"] == r["msno"]]
                acq_id = r["acquisition_episode_id"]
                attributed = False
                if pd.notna(acq_id):
                    acq = cust_eps[cust_eps["episode_id"] == int(acq_id)]
                    if len(acq):
                        row = acq.iloc[0]
                        # Payment in acquisition episode if before reactivation
                        # (or no churn), using episode start <= pay and
                        # (no effective churn or pay <= effective churn + grace window
                        # is too speculative). Prefer: pay < reactivation if any,
                        # else treat as acquisition if episode_id matches covering.
                        if pd.isna(row["reactivation_date"]) or pay < row["reactivation_date"]:
                            # still could be after confirmation — use:
                            # if effective churn exists and pay > effective_churn
                            # then subsequent unless before reactivation is same episode...
                            # Canonical: reactivation starts a new episode. So if pay
                            # is before reactivation_date (or none), and episode is acq,
                            # attribute to acquisition episode when pay >= episode_start
                            # and (last episode covering).
                            if pd.isna(row["effective_churn_date"]) or pay <= row["effective_churn_date"]:
                                attribution["acquisition_episode"] += 1
                                attributed = True
                            elif pd.notna(row["reactivation_date"]) and pay >= row["reactivation_date"]:
                                attribution["subsequent_or_reactivation"] += 1
                                attributed = True
                            else:
                                # between effective churn and reactivation (gap) or
                                # post-churn without reactivation date on acq episode
                                attribution["subsequent_or_reactivation"] += 1
                                attributed = True
                if not attributed:
                    # payment in a later episode?
                    later = cust_eps[
                        (cust_eps["episode_id"] != acq_id)
                        & (cust_eps["episode_start_date"] <= pay)
                    ]
                    if len(later):
                        attribution["subsequent_or_reactivation"] += 1
                    else:
                        attribution["unresolved"] += 1

            n_off = len(offsets)
            first_pay_rows.append(
                {
                    "temporal_partition": partition,
                    "landmark_days": landmark,
                    "n_structured": n,
                    "first_future_vs_e0_class_counts": classes,
                    "first_future_vs_e0_class_shares": {
                        k: (v / n if n else None) for k, v in classes.items()
                    },
                    "offset_days_summary": summarize_continuous(
                        np.asarray(offsets, dtype=float),
                        percentiles=[1, 5, 10, 25, 50, 75, 90, 95, 99],
                    )
                    if n_off
                    else summarize_continuous([], percentiles=[50]),
                    "frac_offset_within_1": float(np.mean(np.abs(offsets) <= 1)) if n_off else None,
                    "frac_offset_within_3": float(np.mean(np.abs(offsets) <= 3)) if n_off else None,
                    "frac_offset_within_7": float(np.mean(np.abs(offsets) <= 7)) if n_off else None,
                    "first_payment_episode_attribution": attribution,
                    "matching_note": (
                        "Compared only the first future eligible payment to E0; "
                        "no multi-payment nearest-date matching to the full grid."
                    ),
                }
            )

    return {
        "scope": "structured_comparator_eligible only",
        "grid_definition": "E0, E0+30, ... dates with T < d <= A+180",
        "cells": cells,
        "first_future_payment_vs_e0": first_pay_rows,
    }
