"""Large first-future-payment amount discrepancy diagnostics (structured)."""

from __future__ import annotations

from typing import Any

import duckdb
import numpy as np
import pandas as pd

from customer_intelligence.m4a.config import M4AConfig


def run_amount_discrepancies(
    con: duckdb.DuckDBPyConnection, cfg: M4AConfig
) -> dict[str, Any]:
    """Verify MAE denominators and characterize non-exact first-future matches."""
    cells: list[dict[str, Any]] = []
    for partition in cfg.development_partitions:
        for landmark in cfg.landmarks_days:
            df = con.execute(
                f"""
                WITH structured AS (
                  SELECT
                    msno,
                    landmark_date,
                    h180_end,
                    acquisition_episode_id,
                    last_eligible_payment_amount_ntd,
                    observable_plan_list_price,
                    mean_eligible_payment_amount_ntd,
                    observable_plan_days
                  FROM analysis.dev_landmarks
                  WHERE temporal_partition = '{partition}'
                    AND landmark_days = {int(landmark)}
                    AND structured_comparator_eligible
                ),
                ranked AS (
                  SELECT
                    s.*,
                    p.transaction_date AS first_future_date,
                    p.actual_amount_paid AS first_future_amount,
                    p.payment_plan_days AS first_future_plan_days,
                    p.plan_list_price AS first_future_list_price,
                    ROW_NUMBER() OVER (
                      PARTITION BY s.msno
                      ORDER BY p.transaction_date, p.representative_source_row_number
                    ) AS pay_rank,
                    (
                      SELECT COUNT(*)
                      FROM analysis.dev_payment_events p2
                      WHERE p2.msno = s.msno
                        AND p2.transaction_date = p.transaction_date
                        AND p2.transaction_date > s.landmark_date
                        AND p2.transaction_date <= s.h180_end
                    ) AS n_payments_on_first_future_day
                  FROM structured s
                  JOIN analysis.dev_payment_events p
                    ON s.msno = p.msno
                   AND p.transaction_date > s.landmark_date
                   AND p.transaction_date <= s.h180_end
                )
                SELECT * FROM ranked WHERE pay_rank = 1
                """
            ).df()

            # Episode attribution for first future payment
            ep = con.execute(
                f"""
                SELECT CAST(msno AS VARCHAR) AS msno, episode_id,
                       episode_start_date, effective_churn_date, reactivation_date
                FROM read_parquet('{cfg.m1b_episodes_parquet}')
                """
            ).df()
            ep = ep[ep["msno"].isin(df["msno"])] if len(df) else ep

            def _attr_row(r: pd.Series) -> str:
                acq_id = r["acquisition_episode_id"]
                pay = r["first_future_date"]
                if pd.isna(acq_id):
                    return "unresolved"
                cust = ep[ep["msno"] == r["msno"]]
                acq = cust[cust["episode_id"] == int(acq_id)]
                if not len(acq):
                    return "unresolved"
                row = acq.iloc[0]
                if pd.notna(row["reactivation_date"]) and pay >= row["reactivation_date"]:
                    return "subsequent_or_reactivation"
                if pd.isna(row["effective_churn_date"]) or pay <= row["effective_churn_date"]:
                    return "acquisition_episode"
                return "subsequent_or_reactivation"

            if len(df):
                df["episode_attr"] = df.apply(_attr_row, axis=1)
            else:
                df["episode_attr"] = []

            proxies = {
                "last_eligible_payment_amount_ntd": "last_eligible_payment_amount_ntd",
                "observable_plan_list_price": "observable_plan_list_price",
                "mean_eligible_payment_amount_ntd": "mean_eligible_payment_amount_ntd",
            }
            by_proxy: dict[str, Any] = {}
            for label, col in proxies.items():
                valid = df[col].notna() if len(df) else pd.Series([], dtype=bool)
                sub = df.loc[valid].copy()
                n_elig = int(len(sub))
                if n_elig == 0:
                    by_proxy[label] = {"n_eligible": 0}
                    continue
                obs = sub[col].to_numpy(dtype=float)
                fut = sub["first_future_amount"].to_numpy(dtype=float)
                abs_diff = np.abs(fut - obs)
                exact = np.isclose(fut, obs)
                n_exact = int(exact.sum())
                n_non = n_elig - n_exact
                overall_mae = float(np.mean(abs_diff))
                non_mae = float(np.mean(abs_diff[~exact])) if n_non else None
                # Implied: overall_mae = (1 - frac_exact) * non_mae when exact diffs are 0
                implied_non = (
                    overall_mae / (n_non / n_elig) if n_non and n_elig else None
                )
                # Transitions
                non = sub.loc[~exact]
                transitions: list[dict[str, Any]] = []
                if len(non):
                    vc = (
                        non.groupby([col, "first_future_amount"])
                        .size()
                        .reset_index(name="n")
                        .sort_values("n", ascending=False)
                        .head(12)
                    )
                    for _, tr in vc.iterrows():
                        transitions.append(
                            {
                                "observed_amount": float(tr[col]),
                                "future_amount": float(tr["first_future_amount"]),
                                "n": int(tr["n"]),
                                "share_of_non_matches": float(tr["n"] / n_non) if n_non else None,
                            }
                        )

                # Associations among non-matches
                assoc: dict[str, Any] = {}
                if n_non:
                    nm = sub.loc[~exact]
                    longer = (
                        nm["first_future_plan_days"].notna()
                        & nm["observable_plan_days"].notna()
                        & (nm["first_future_plan_days"] > nm["observable_plan_days"])
                    )
                    shorter = (
                        nm["first_future_plan_days"].notna()
                        & nm["observable_plan_days"].notna()
                        & (nm["first_future_plan_days"] < nm["observable_plan_days"])
                    )
                    same_dur = (
                        nm["first_future_plan_days"].notna()
                        & nm["observable_plan_days"].notna()
                        & (nm["first_future_plan_days"] == nm["observable_plan_days"])
                    )
                    same_dur_diff_list = same_dur & nm["first_future_list_price"].notna() & (
                        nm["first_future_list_price"] != nm["observable_plan_list_price"]
                    )
                    assoc = {
                        "frac_longer_plan_days": float(longer.mean()),
                        "frac_shorter_plan_days": float(shorter.mean()),
                        "frac_same_plan_days": float(same_dur.mean()),
                        "frac_same_plan_days_different_list_price": float(
                            same_dur_diff_list.mean()
                        ),
                        "frac_subsequent_or_reactivation": float(
                            (nm["episode_attr"] == "subsequent_or_reactivation").mean()
                        ),
                        "frac_acquisition_episode": float(
                            (nm["episode_attr"] == "acquisition_episode").mean()
                        ),
                        "frac_same_day_multi_on_first_future_day": float(
                            (nm["n_payments_on_first_future_day"] > 1).mean()
                        ),
                        "mean_abs_diff_acquisition_episode": float(
                            abs_diff[~exact][
                                (nm["episode_attr"] == "acquisition_episode").to_numpy()
                            ].mean()
                        )
                        if (nm["episode_attr"] == "acquisition_episode").any()
                        else None,
                        "mean_abs_diff_subsequent": float(
                            abs_diff[~exact][
                                (nm["episode_attr"] == "subsequent_or_reactivation").to_numpy()
                            ].mean()
                        )
                        if (nm["episode_attr"] == "subsequent_or_reactivation").any()
                        else None,
                    }

                by_proxy[label] = {
                    "denominator_definition": (
                        "Structured customers with ≥1 future eligible payment and "
                        f"non-null {col} at landmark (first future payment only)"
                    ),
                    "n_eligible": n_elig,
                    "n_exact_match": n_exact,
                    "n_non_match": n_non,
                    "frac_exact_match": n_exact / n_elig,
                    "overall_mae_including_exact_zeros": overall_mae,
                    "conditional_mae_among_non_matches": non_mae,
                    "implied_non_match_mae_from_overall": implied_non,
                    "denominator_note": (
                        "Overall MAE averages absolute differences over all eligible "
                        "comparisons, including exact matches (contribution 0). "
                        "Conditional non-match MAE = overall_mae / frac_non_match "
                        "when exact diffs are zero."
                    ),
                    "conditional_median_abs_error_non_matches": (
                        float(np.median(abs_diff[~exact])) if n_non else None
                    ),
                    "non_match_abs_error_percentiles": {
                        str(p): float(np.percentile(abs_diff[~exact], p))
                        for p in (75, 90, 95, 99)
                    }
                    if n_non
                    else {},
                    "top_observed_to_future_transitions": transitions,
                    "non_match_associations": assoc,
                }

            cells.append(
                {
                    "temporal_partition": partition,
                    "landmark_days": landmark,
                    "n_structured_with_future_payment": int(len(df)),
                    "by_proxy": by_proxy,
                }
            )
    return {
        "cells": cells,
        "review_note": (
            "Validates that previously reported ~16.5 NTD MAE at high exact-match "
            "rates implies large conditional errors among the small non-match subset."
        ),
    }
