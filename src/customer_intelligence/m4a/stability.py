"""Landmark-observable amount vs future payment amount stability (structured)."""

from __future__ import annotations

from typing import Any

import duckdb
import numpy as np

from customer_intelligence.m4a.config import M4AConfig
from customer_intelligence.m4a.stats import summarize_continuous


def run_amount_stability(con: duckdb.DuckDBPyConnection, cfg: M4AConfig) -> dict[str, Any]:
    cells: list[dict[str, Any]] = []
    for partition in cfg.development_partitions:
        for landmark in cfg.landmarks_days:
            df = con.execute(
                f"""
                WITH structured AS (
                  SELECT *
                  FROM analysis.dev_landmarks
                  WHERE temporal_partition = '{partition}'
                    AND landmark_days = {int(landmark)}
                    AND structured_comparator_eligible
                ),
                future AS (
                  SELECT
                    s.msno,
                    s.last_eligible_payment_amount_ntd,
                    s.observable_plan_list_price,
                    s.mean_eligible_payment_amount_ntd,
                    s.acquisition_episode_id,
                    p.transaction_date,
                    p.actual_amount_paid,
                    ROW_NUMBER() OVER (
                      PARTITION BY s.msno ORDER BY p.transaction_date, p.representative_source_row_number
                    ) AS pay_rank
                  FROM structured s
                  JOIN analysis.dev_payment_events p
                    ON s.msno = p.msno
                   AND p.transaction_date > s.landmark_date
                   AND p.transaction_date <= s.h180_end
                )
                SELECT * FROM future
                """
            ).df()

            # Observables availability among structured customers
            base = con.execute(
                f"""
                SELECT
                  COUNT(*) AS n,
                  SUM(CASE WHEN last_eligible_payment_amount_ntd IS NULL THEN 1 ELSE 0 END) AS n_miss_last,
                  SUM(CASE WHEN observable_plan_list_price IS NULL THEN 1 ELSE 0 END) AS n_miss_list,
                  SUM(CASE WHEN mean_eligible_payment_amount_ntd IS NULL THEN 1 ELSE 0 END) AS n_miss_mean,
                  SUM(
                    CASE WHEN observable_plan_days = 30
                          AND observable_plan_list_price IS NULL THEN 1 ELSE 0 END
                  ) AS n_plan30_missing_list_price
                FROM analysis.dev_landmarks
                WHERE temporal_partition = '{partition}'
                  AND landmark_days = {int(landmark)}
                  AND structured_comparator_eligible
                """
            ).fetchone()
            n_struct = int(base[0])

            first = df.loc[df["pay_rank"] == 1].copy() if len(df) else df
            candidates = {
                "last_eligible_payment_amount_ntd": "last_eligible_payment_amount_ntd",
                "observable_plan_list_price": "observable_plan_list_price",
                "mean_eligible_payment_amount_ntd": "mean_eligible_payment_amount_ntd",
            }
            by_qty: dict[str, Any] = {}
            for label, col in candidates.items():
                # first future payment match
                if len(first):
                    obs = first[col]
                    fut = first["actual_amount_paid"]
                    valid = obs.notna()
                    n_valid = int(valid.sum())
                    exact = int(((obs == fut) & valid).sum())
                    diff = (fut[valid] - obs[valid]).to_numpy(dtype=float)
                else:
                    n_valid = exact = 0
                    diff = np.array([])
                # all future events
                if len(df):
                    obs_e = df[col]
                    fut_e = df["actual_amount_paid"]
                    valid_e = obs_e.notna()
                    n_valid_e = int(valid_e.sum())
                    exact_e = int(((obs_e == fut_e) & valid_e).sum())
                    diff_e = (fut_e[valid_e] - obs_e[valid_e]).to_numpy(dtype=float)
                else:
                    n_valid_e = exact_e = 0
                    diff_e = np.array([])
                by_qty[label] = {
                    "first_future_payment": {
                        "n_customers_with_future_payment_and_observable": n_valid,
                        "frac_exact_match": (exact / n_valid) if n_valid else None,
                        "diff_summary": summarize_continuous(
                            diff, percentiles=[1, 5, 25, 50, 75, 90, 95, 99]
                        ),
                        "mean_signed_diff": float(np.mean(diff)) if len(diff) else None,
                        "mean_abs_diff": float(np.mean(np.abs(diff))) if len(diff) else None,
                    },
                    "all_future_events": {
                        "n_events_with_observable": n_valid_e,
                        "frac_exact_match": (exact_e / n_valid_e) if n_valid_e else None,
                        "diff_summary": summarize_continuous(
                            diff_e, percentiles=[1, 5, 25, 50, 75, 90, 95, 99]
                        ),
                        "mean_signed_diff": float(np.mean(diff_e)) if len(diff_e) else None,
                        "mean_abs_diff": float(np.mean(np.abs(diff_e))) if len(diff_e) else None,
                    },
                }

            cells.append(
                {
                    "temporal_partition": partition,
                    "landmark_days": landmark,
                    "n_structured": n_struct,
                    "observables_missingness": {
                        "frac_missing_last_payment": base[1] / n_struct if n_struct else None,
                        "frac_missing_list_price": base[2] / n_struct if n_struct else None,
                        "frac_missing_mean_payment": base[3] / n_struct if n_struct else None,
                        "n_unambiguous_plan30_missing_list_price": int(base[4]),
                        "frac_unambiguous_plan30_missing_list_price": (
                            base[4] / n_struct if n_struct else None
                        ),
                    },
                    "n_structured_with_any_future_payment": int(first["msno"].nunique())
                    if len(first)
                    else 0,
                    "by_observable_quantity": by_qty,
                }
            )

    # Reconcile with M2 plan/price change diagnostics (same definitions, report dens)
    m2_ref = {
        "source": "artifacts/m2/reactivation_monetization.json / M2 report",
        "definition": (
            "Among development structured comparator customers, share with any "
            "subsequent plan_days or list_price change after the landmark within H180 "
            "(retrospective; not a feature)."
        ),
        "documented_development_pooled": {
            "L30": {"n": 85452, "share_plan_change": 0.1655, "share_price_change": 0.2056},
            "L60": {"n": 68319, "share_plan_change": 0.1162, "share_price_change": 0.1574},
        },
        "note": (
            "M2 pooled train+validation structured denominators. M4.A reports "
            "partition-specific amount-match rates above; denominators differ."
        ),
    }

    # Recompute M2-like plan/price change by partition for reconciliation
    plan_price: list[dict[str, Any]] = []
    for partition in cfg.development_partitions:
        for landmark in cfg.landmarks_days:
            row = con.execute(
                f"""
                WITH structured AS (
                  SELECT msno, landmark_date, h180_end, observable_plan_days,
                         observable_plan_list_price
                  FROM analysis.dev_landmarks
                  WHERE temporal_partition = '{partition}'
                    AND landmark_days = {int(landmark)}
                    AND structured_comparator_eligible
                ),
                future_attrs AS (
                  SELECT
                    s.msno,
                    -- Match M2 contract: require non-null landmark and future attrs.
                    -- Absent future payments must not count as a change.
                    BOOL_OR(
                      p.payment_plan_days IS NOT NULL
                      AND s.observable_plan_days IS NOT NULL
                      AND p.payment_plan_days <> s.observable_plan_days
                    ) AS plan_change,
                    BOOL_OR(
                      p.plan_list_price IS NOT NULL
                      AND s.observable_plan_list_price IS NOT NULL
                      AND p.plan_list_price <> s.observable_plan_list_price
                    ) AS price_change
                  FROM structured s
                  LEFT JOIN analysis.dev_payment_events p
                    ON s.msno = p.msno
                   AND p.transaction_date > s.landmark_date
                   AND p.transaction_date <= s.h180_end
                  GROUP BY 1
                )
                SELECT
                  COUNT(*) AS n,
                  AVG(CASE WHEN plan_change THEN 1.0 ELSE 0.0 END) AS share_plan_change,
                  AVG(CASE WHEN price_change THEN 1.0 ELSE 0.0 END) AS share_price_change
                FROM future_attrs
                """
            ).fetchone()
            plan_price.append(
                {
                    "temporal_partition": partition,
                    "landmark_days": landmark,
                    "n_structured": int(row[0]),
                    "share_subsequent_plan_change": float(row[1]) if row[1] is not None else None,
                    "share_subsequent_price_change": float(row[2]) if row[2] is not None else None,
                }
            )

    return {
        "cells": cells,
        "m2_plan_price_change_reference": m2_ref,
        "partition_plan_price_change": plan_price,
    }
