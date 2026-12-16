"""Compare structured customers with E0=T versus E0>T."""

from __future__ import annotations

from typing import Any

import duckdb
import pandas as pd

from customer_intelligence.m4a.config import M4AConfig


def _group_metrics(g: pd.DataFrame) -> dict[str, Any]:
    n = len(g)
    if n == 0:
        return {"n_customers": 0}
    y = g["y"].to_numpy(dtype=float)
    n_rem = g["n_remaining"].to_numpy(dtype=float)
    offset = g["days_to_first_future"]
    has_pay = offset.notna()
    return {
        "n_customers": n,
        "frac_zero_y": float((y == 0).mean()),
        "mean_y": float(y.mean()),
        "mean_n_remaining": float(n_rem.mean()),
        "frac_first_future_within_1_7": float(
            ((offset >= 1) & (offset <= 7)).mean()
        ),
        "frac_first_future_within_1_30": float(
            ((offset >= 1) & (offset <= 30)).mean()
        ),
        "frac_first_future_after_30": float((offset > 30).mean()),
        "frac_no_future_payment": float((~has_pay).mean()),
        # Among those with a payment:
        "among_payers": {
            "n": int(has_pay.sum()),
            "frac_within_1_7": float(
                ((offset[has_pay] >= 1) & (offset[has_pay] <= 7)).mean()
            )
            if has_pay.any()
            else None,
            "frac_within_1_30": float(
                ((offset[has_pay] >= 1) & (offset[has_pay] <= 30)).mean()
            )
            if has_pay.any()
            else None,
            "frac_after_30": float((offset[has_pay] > 30).mean()) if has_pay.any() else None,
        },
    }


def run_expire_equals_landmark(
    con: duckdb.DuckDBPyConnection, cfg: M4AConfig
) -> dict[str, Any]:
    cells: list[dict[str, Any]] = []
    for partition in cfg.development_partitions:
        for landmark in cfg.landmarks_days:
            df = con.execute(
                f"""
                SELECT
                  lm.msno,
                  lm.landmark_date,
                  lm.expire_equals_landmark,
                  lm.remaining_entitlement_days,
                  lm.remaining_payments_ntd AS y,
                  lm.acquisition_episode_id,
                  f.n_remaining,
                  (
                    SELECT MIN(p.transaction_date)
                    FROM analysis.dev_payment_events p
                    WHERE p.msno = lm.msno
                      AND p.transaction_date > lm.landmark_date
                      AND p.transaction_date <= lm.h180_end
                  ) AS first_future_date,
                  (
                    SELECT COALESCE(SUM(p.actual_amount_paid), 0)
                    FROM analysis.dev_payment_events p
                    WHERE p.msno = lm.msno
                      AND p.transaction_date = lm.landmark_date
                  ) AS payments_on_landmark_day
                FROM analysis.dev_landmarks lm
                JOIN analysis.remaining_payment_facts f
                  ON lm.msno = f.msno
                 AND lm.landmark_days = f.landmark_days
                 AND lm.temporal_partition = f.temporal_partition
                WHERE lm.temporal_partition = '{partition}'
                  AND lm.landmark_days = {int(landmark)}
                  AND lm.structured_comparator_eligible
                """
            ).df()

            df["days_to_first_future"] = df.apply(
                lambda r: (r["first_future_date"] - r["landmark_date"]).days
                if pd.notna(r["first_future_date"])
                else None,
                axis=1,
            )
            # E0=T iff expire_equals_landmark (inclusive-active structured)
            e0_eq = df["expire_equals_landmark"].astype(bool)
            # Sanity: remaining_entitlement_days == 0 should align
            r0 = df["remaining_entitlement_days"] == 0

            ep = con.execute(
                f"""
                SELECT CAST(msno AS VARCHAR) AS msno, episode_id,
                       effective_churn_date, reactivation_date, confirmation_date
                FROM read_parquet('{cfg.m1b_episodes_parquet}')
                """
            ).df()
            ep = ep[ep["msno"].isin(df.loc[e0_eq, "msno"])] if e0_eq.any() else ep

            e0_t = df.loc[e0_eq].copy()
            attr_counts = {
                "payments_on_T_customers": int((e0_t["payments_on_landmark_day"] > 0).sum()),
                "acquisition_episode_renewal_after_T": 0,
                "subsequent_or_reactivation_after_T": 0,
                "no_future_payment": 0,
                "unresolved": 0,
            }
            for _, r in e0_t.iterrows():
                if pd.isna(r["first_future_date"]):
                    attr_counts["no_future_payment"] += 1
                    continue
                pay = r["first_future_date"]
                acq_id = r["acquisition_episode_id"]
                if pd.isna(acq_id):
                    attr_counts["unresolved"] += 1
                    continue
                cust = ep[(ep["msno"] == r["msno"]) & (ep["episode_id"] == int(acq_id))]
                if not len(cust):
                    attr_counts["unresolved"] += 1
                    continue
                row = cust.iloc[0]
                # Align with schedule attribution: reactivation starts a later episode.
                # Payments before reactivation (or with no reactivation), while still
                # on/before effective churn or within an unchurned episode, count as
                # acquisition-episode continuation (including grace renewals after E0=T).
                if pd.notna(row["reactivation_date"]) and pay >= row["reactivation_date"]:
                    attr_counts["subsequent_or_reactivation_after_T"] += 1
                elif pd.isna(row["effective_churn_date"]) or pay <= row["effective_churn_date"]:
                    attr_counts["acquisition_episode_renewal_after_T"] += 1
                elif pd.notna(row["confirmation_date"]) and pay <= row["confirmation_date"]:
                    # After effective churn date but on/before confirmation: grace window.
                    attr_counts["acquisition_episode_renewal_after_T"] += 1
                else:
                    attr_counts["subsequent_or_reactivation_after_T"] += 1

            n = len(df)
            cells.append(
                {
                    "temporal_partition": partition,
                    "landmark_days": landmark,
                    "n_structured": n,
                    "frac_e0_equals_t": float(e0_eq.mean()) if n else None,
                    "frac_remaining_entitlement_eq_0": float(r0.mean()) if n else None,
                    "e0_equals_t_aligns_with_r0": bool((e0_eq == r0).all()) if n else True,
                    "e0_equals_t": {
                        "share": float(e0_eq.mean()) if n else None,
                        **_group_metrics(df.loc[e0_eq]),
                        "first_future_attribution": attr_counts,
                    },
                    "e0_after_t": {
                        "share": float((~e0_eq).mean()) if n else None,
                        **_group_metrics(df.loc[~e0_eq]),
                    },
                    "interpretation_notes": [
                        "Payments on T are observed (not remaining).",
                        "E0=T may still renew after T within grace of the acquisition episode.",
                        "Excluding grid date T from remaining opportunities is not equivalent "
                        "to excluding post-T grace renewals.",
                    ],
                }
            )
    return {"cells": cells, "scope": "structured_comparator_eligible"}
