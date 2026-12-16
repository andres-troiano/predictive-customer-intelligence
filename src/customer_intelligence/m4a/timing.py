"""Actual payment timing relative to prior entitlement expiration (defensible subset)."""

from __future__ import annotations

from typing import Any

import duckdb
import numpy as np

from customer_intelligence.m4a.config import M4AConfig
from customer_intelligence.m4a.stats import summarize_continuous


def run_timing_diagnostics(con: duckdb.DuckDBPyConnection, cfg: M4AConfig) -> dict[str, Any]:
    """Offset = payment_date - previous interval end_date within acquisition episode.

    Uses canonical entitlement intervals. Previous expire is the end_date of the
    immediately preceding interval_id in the same episode (lag within episode),
    including cancel-adjustment intervals in the lag chain. That end_date is the
    entitlement horizon claimed after the prior update — i.e. the expiration that
    was on record immediately before the matched payment update.

    Same-day multi-interval days are flagged ambiguous and excluded from the
    primary offset distribution (reported separately), because same-day ordering
    is policy-based rather than observed chronology.
    """
    ent = str(cfg.m1b_entitlement_parquet)
    # Build lag of end_date within episode for non-cancel initiating updates
    con.execute(
        f"""
        CREATE OR REPLACE TABLE analysis.interval_with_prev AS
        SELECT
          CAST(msno AS VARCHAR) AS msno,
          episode_id,
          interval_id,
          causing_event_date,
          end_date,
          causing_is_cancel,
          causing_amount,
          causing_source_file,
          causing_source_row,
          LAG(end_date) OVER (
            PARTITION BY msno, episode_id ORDER BY interval_id
          ) AS prev_end_date,
          LAG(causing_event_date) OVER (
            PARTITION BY msno, episode_id ORDER BY interval_id
          ) AS prev_causing_date
        FROM read_parquet('{ent}')
        """
    )

    results: list[dict[str, Any]] = []
    for partition in cfg.development_partitions:
        for landmark in cfg.landmarks_days:
            # Future eligible payments in acquisition episode for structured + full
            # Restrict to development landmarks; join payments that match an interval
            # causing event (payment-eligible updates: amount>0 already in payments,
            # cancel=0).
            df = con.execute(
                f"""
                WITH base AS (
                  SELECT
                    lm.msno,
                    lm.landmark_days,
                    lm.temporal_partition,
                    lm.landmark_date,
                    lm.h180_end,
                    lm.acquisition_episode_id,
                    lm.structured_comparator_eligible
                  FROM analysis.dev_landmarks lm
                  WHERE lm.temporal_partition = '{partition}'
                    AND lm.landmark_days = {int(landmark)}
                ),
                future_pays AS (
                  SELECT
                    b.*,
                    p.transaction_date AS payment_date,
                    p.actual_amount_paid,
                    p.source_file,
                    p.representative_source_row_number
                  FROM base b
                  JOIN analysis.dev_payment_events p
                    ON b.msno = p.msno
                   AND p.transaction_date > b.landmark_date
                   AND p.transaction_date <= b.h180_end
                ),
                matched AS (
                  SELECT
                    f.*,
                    i.prev_end_date,
                    i.end_date AS new_expire,
                    i.causing_is_cancel,
                    -- same-day multi intervals on payment date within episode
                    (
                      SELECT COUNT(*)
                      FROM analysis.interval_with_prev i2
                      WHERE i2.msno = f.msno
                        AND i2.episode_id = f.acquisition_episode_id
                        AND i2.causing_event_date = f.payment_date
                    ) AS n_intervals_same_day
                  FROM future_pays f
                  LEFT JOIN analysis.interval_with_prev i
                    ON f.msno = i.msno
                   AND f.acquisition_episode_id = i.episode_id
                   AND f.payment_date = i.causing_event_date
                   AND f.representative_source_row_number = i.causing_source_row
                   AND f.source_file = i.causing_source_file
                   AND i.causing_is_cancel = 0
                )
                SELECT
                  structured_comparator_eligible,
                  payment_date,
                  prev_end_date,
                  n_intervals_same_day,
                  CASE
                    WHEN acquisition_episode_id IS NULL THEN 'unresolved_no_acq_episode'
                    WHEN prev_end_date IS NULL AND new_expire IS NOT NULL THEN 'first_interval_or_unmatched_prev'
                    WHEN new_expire IS NULL THEN 'unmatched_interval'
                    WHEN n_intervals_same_day > 1 THEN 'ambiguous_same_day'
                    WHEN prev_end_date IS NOT NULL THEN 'attributable'
                    ELSE 'unresolved'
                  END AS attribution_status,
                  CASE
                    WHEN prev_end_date IS NOT NULL AND n_intervals_same_day <= 1
                    THEN date_diff('day', prev_end_date, payment_date)
                    ELSE NULL
                  END AS offset_days
                FROM matched
                """
            ).df()

            for pop_name, mask in (
                ("full_monetary", np.ones(len(df), dtype=bool)),
                (
                    "structured",
                    df["structured_comparator_eligible"].to_numpy(dtype=bool)
                    if len(df)
                    else np.array([], dtype=bool),
                ),
            ):
                sub = df.loc[mask] if len(df) else df
                n_events = int(len(sub))
                status_counts = (
                    sub["attribution_status"].value_counts().to_dict() if n_events else {}
                )
                attr = sub.loc[sub["attribution_status"] == "attributable", "offset_days"].dropna()
                offsets = attr.to_numpy(dtype=float)
                n_attr = int(len(offsets))
                early = int(np.sum(offsets < 0)) if n_attr else 0
                same = int(np.sum(offsets == 0)) if n_attr else 0
                late = int(np.sum(offsets > 0)) if n_attr else 0
                grace = int(np.sum((offsets > 0) & (offsets <= cfg.grace_period_days))) if n_attr else 0
                results.append(
                    {
                        "temporal_partition": partition,
                        "landmark_days": landmark,
                        "population": pop_name,
                        "n_future_payment_events": n_events,
                        "attribution_status_counts": {str(k): int(v) for k, v in status_counts.items()},
                        "n_attributable_events": n_attr,
                        "frac_attributable": (n_attr / n_events) if n_events else None,
                        "offset_summary": summarize_continuous(
                            offsets, percentiles=[1, 5, 10, 25, 50, 75, 90, 95, 99]
                        ),
                        "frac_early": (early / n_attr) if n_attr else None,
                        "frac_same_day": (same / n_attr) if n_attr else None,
                        "frac_late": (late / n_attr) if n_attr else None,
                        "frac_within_1": float(np.mean(np.abs(offsets) <= 1)) if n_attr else None,
                        "frac_within_3": float(np.mean(np.abs(offsets) <= 3)) if n_attr else None,
                        "frac_within_7": float(np.mean(np.abs(offsets) <= 7)) if n_attr else None,
                        "frac_grace_period_late_1_to_30": (grace / n_attr) if n_attr else None,
                    }
                )

    return {
        "method": (
            "previous_expire = LAG(end_date) within (msno, acquisition_episode_id) "
            "ordered by interval_id; match payment to interval via source row keys"
        ),
        "limitation": (
            "Payments that do not uniquely match an entitlement-valid update interval, "
            "or that share a calendar day with multiple episode intervals, are not "
            "included in the primary offset distribution."
        ),
        "cells": results,
    }
