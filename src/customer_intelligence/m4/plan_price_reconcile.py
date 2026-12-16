"""Reconcile subsequent plan/price-change diagnostic definitions (M2 / M4.A / M4.E)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import duckdb

from customer_intelligence.m4.io_util import write_json


def run_plan_price_reconciliation(
    *,
    repo_root: Path,
    landmarks_glob: str,
    out_path: Path,
) -> dict[str, Any]:
    """Compare M4.A-style and corrected M4.E-style subsequent change diagnostics."""
    db = repo_root / "data/interim/m1a/m1a.duckdb"
    con = duckdb.connect(str(db), read_only=True)

    results: dict[str, Any] = {
        "definitions": {
            "structured_subsequent_list_price_change_any_payment": {
                "aka": "M4.A / M2 structured diagnostic",
                "population": "S (structured_comparator_eligible)",
                "window": "(landmark_date, acquisition_date + 180 days]",
                "payments": "main_intermediate.int_payment_events",
                "price_compare": "plan_list_price vs observable_plan_list_price (null-safe)",
                "plan_compare": "payment_plan_days vs observable_plan_days (null-safe)",
                "no_future_payment": "counts as no change",
            },
            "full_subsequent_list_price_change_h180": {
                "aka": "Corrected M4.E full-population diagnostic",
                "population": "F (mature monetary remaining label)",
                "window": "(landmark_date, acquisition_date + 180 days]",
                "payments": "main_intermediate.int_payment_events",
                "price_compare": "plan_list_price vs observable_plan_list_price (null-safe)",
                "note": (
                    "M4.E targeted review previously used evaluation_horizon_end_date "
                    "(~30 days earlier than A+180) and transactions_raw with cancel/amount "
                    "filters — that was a diagnostic implementation error, now corrected."
                ),
            },
            "legacy_m4e_targeted_review_incorrect": {
                "population": "F",
                "window": "(landmark_date, evaluation_horizon_end_date]  # INCORRECT for H180 remaining",
                "payments": "transactions_raw with is_cancel=0 AND actual_amount_paid>0",
                "status": "superseded; retained for old→new comparison only",
            },
        },
        "by_landmark": {},
        "predictive_feature_impact": (
            "had_observable_plan_change is a past observable feature through T only. "
            "Subsequent plan/price/longer-plan flags are retrospective diagnostics and "
            "do not enter training features, selection, or operational inference."
        ),
    }

    for L in (30, 60):
        cell: dict[str, Any] = {}
        for pop, where in (
            ("F", "TRUE"),
            ("S", "structured_comparator_eligible"),
            ("F_minus_S", "NOT COALESCE(structured_comparator_eligible, FALSE)"),
            ("F_positive_remaining", "remaining_payments_ntd > 0"),
        ):
            # Correct H180 window (A+180) via int_payment_events
            row = con.execute(
                f"""
                WITH landmarks AS (
                  SELECT CAST(msno AS VARCHAR) AS msno,
                         landmark_date,
                         acquisition_date + INTERVAL 180 DAY AS h180_end,
                         observable_plan_days,
                         observable_plan_list_price
                  FROM read_parquet('{landmarks_glob}')
                  WHERE temporal_partition = 'validation'
                    AND landmark_days = {int(L)}
                    AND remaining_payments_ntd IS NOT NULL
                    AND monetary_label_mature
                    AND ({where})
                ),
                fa AS (
                  SELECT
                    s.msno,
                    BOOL_OR(
                      p.payment_plan_days IS NOT NULL
                      AND s.observable_plan_days IS NOT NULL
                      AND p.payment_plan_days <> s.observable_plan_days
                    ) AS plan_chg,
                    BOOL_OR(
                      p.plan_list_price IS NOT NULL
                      AND s.observable_plan_list_price IS NOT NULL
                      AND p.plan_list_price <> s.observable_plan_list_price
                    ) AS price_chg,
                    BOOL_OR(
                      p.payment_plan_days IS NOT NULL
                      AND s.observable_plan_days IS NOT NULL
                      AND p.payment_plan_days > s.observable_plan_days
                    ) AS longer_plan
                  FROM landmarks s
                  LEFT JOIN main_intermediate.int_payment_events p
                    ON s.msno = p.msno
                   AND p.transaction_date > s.landmark_date
                   AND p.transaction_date <= s.h180_end
                  GROUP BY 1
                )
                SELECT
                  COUNT(*) AS n,
                  SUM(CASE WHEN plan_chg THEN 1 ELSE 0 END) AS n_plan,
                  SUM(CASE WHEN price_chg THEN 1 ELSE 0 END) AS n_price,
                  SUM(CASE WHEN longer_plan THEN 1 ELSE 0 END) AS n_longer
                FROM fa
                """
            ).fetchone()
            n, n_plan, n_price, n_longer = int(row[0]), int(row[1]), int(row[2]), int(row[3])
            cell[pop] = {
                "definition": "full_subsequent_list_price_change_h180"
                if pop != "S"
                else "structured_subsequent_list_price_change_any_payment",
                "n": n,
                "subsequent_plan_change": {"numerator": n_plan, "denominator": n, "share": n_plan / n},
                "subsequent_price_change": {"numerator": n_price, "denominator": n, "share": n_price / n},
                "transition_to_longer_plan": {"numerator": n_longer, "denominator": n, "share": n_longer / n},
            }

        # Legacy incorrect M4.E window on F for old→new
        legacy = con.execute(
            f"""
            WITH landmarks AS (
              SELECT CAST(msno AS VARCHAR) AS msno,
                     landmark_date,
                     evaluation_horizon_end_date AS end_wrong,
                     observable_plan_days,
                     observable_plan_list_price
              FROM read_parquet('{landmarks_glob}')
              WHERE temporal_partition = 'validation'
                AND landmark_days = {int(L)}
                AND remaining_payments_ntd IS NOT NULL
                AND monetary_label_mature
            ),
            fa AS (
              SELECT s.msno,
                BOOL_OR(
                  p.plan_list_price IS NOT NULL
                  AND s.observable_plan_list_price IS NOT NULL
                  AND p.plan_list_price <> s.observable_plan_list_price
                ) AS price_chg
              FROM landmarks s
              LEFT JOIN main_intermediate.int_payment_events p
                ON s.msno = p.msno
               AND p.transaction_date > s.landmark_date
               AND p.transaction_date <= s.end_wrong
              GROUP BY 1
            )
            SELECT COUNT(*), SUM(CASE WHEN price_chg THEN 1 ELSE 0 END) FROM fa
            """
        ).fetchone()
        cell["legacy_incorrect_eval_horizon_F"] = {
            "n": int(legacy[0]),
            "n_price": int(legacy[1]),
            "share_price": float(legacy[1]) / float(legacy[0]),
        }
        cell["subset_checks"] = {
            "S_price_n_le_F_price_n": cell["S"]["subsequent_price_change"]["numerator"]
            <= cell["F"]["subsequent_price_change"]["numerator"],
            "S_plan_n_le_F_plan_n": cell["S"]["subsequent_plan_change"]["numerator"]
            <= cell["F"]["subsequent_plan_change"]["numerator"],
        }
        # Published M4.A targets
        published = {
            30: {"n": 56571, "share_price": 0.08196779268529812, "share_plan": 0.03254317583214014},
            60: {"n": 48208, "share_price": 0.06700132758048456, "share_plan": 0.020805675406571522},
        }[L]
        cell["matches_published_m4a_S"] = {
            "price_share": abs(cell["S"]["subsequent_price_change"]["share"] - published["share_price"]) < 1e-12,
            "plan_share": abs(cell["S"]["subsequent_plan_change"]["share"] - published["share_plan"]) < 1e-12,
            "n": cell["S"]["n"] == published["n"],
        }
        results["by_landmark"][str(L)] = cell

    results["paradox_resolution"] = {
        "cause": (
            "Incomparable quantities: M4.A reported structured (S) shares with window "
            "A+180; M4.E targeted review reported F shares with an incorrect shorter "
            "evaluation_horizon_end_date window (~A+150) and a different payment filter. "
            "Under a common A+180 / int_payment_events definition, S price-changers are "
            "a subset of F price-changers (no paradox)."
        ),
        "corrected_F_L30_price_share": results["by_landmark"]["30"]["F"]["subsequent_price_change"]["share"],
        "corrected_F_L60_price_share": results["by_landmark"]["60"]["F"]["subsequent_price_change"]["share"],
        "m4a_S_L30_price_share": results["by_landmark"]["30"]["S"]["subsequent_price_change"]["share"],
        "m4a_S_L60_price_share": results["by_landmark"]["60"]["S"]["subsequent_price_change"]["share"],
        "legacy_incorrect_F_L30_price_share": results["by_landmark"]["30"]["legacy_incorrect_eval_horizon_F"][
            "share_price"
        ],
        "legacy_incorrect_F_L60_price_share": results["by_landmark"]["60"]["legacy_incorrect_eval_horizon_F"][
            "share_price"
        ],
    }
    con.close()
    write_json(out_path, results)
    return results


def subsequent_change_flags_f(
    *,
    repo_root: Path,
    landmarks_glob: str,
    landmark_days: int,
) -> "Any":
    """Corrected F-population subsequent change flags for error attribution."""
    import pandas as pd

    db = repo_root / "data/interim/m1a/m1a.duckdb"
    con = duckdb.connect(str(db), read_only=True)
    df = con.execute(
        f"""
        WITH landmarks AS (
          SELECT CAST(msno AS VARCHAR) AS msno,
                 landmark_date,
                 acquisition_date + INTERVAL 180 DAY AS h180_end,
                 observable_plan_days AS plan0,
                 observable_plan_list_price AS price0
          FROM read_parquet('{landmarks_glob}')
          WHERE temporal_partition = 'validation'
            AND landmark_days = {int(landmark_days)}
            AND remaining_payments_ntd IS NOT NULL
            AND monetary_label_mature
        ),
        fa AS (
          SELECT
            s.msno,
            MAX(CASE WHEN p.payment_plan_days IS NOT NULL AND s.plan0 IS NOT NULL
                      AND p.payment_plan_days <> s.plan0 THEN 1 ELSE 0 END) AS plan_chg,
            MAX(CASE WHEN p.plan_list_price IS NOT NULL AND s.price0 IS NOT NULL
                      AND p.plan_list_price <> s.price0 THEN 1 ELSE 0 END) AS price_chg,
            MAX(CASE WHEN p.payment_plan_days IS NOT NULL AND s.plan0 IS NOT NULL
                      AND p.payment_plan_days > s.plan0 THEN 1 ELSE 0 END) AS longer_plan
          FROM landmarks s
          LEFT JOIN main_intermediate.int_payment_events p
            ON s.msno = p.msno
           AND p.transaction_date > s.landmark_date
           AND p.transaction_date <= s.h180_end
          GROUP BY 1
        )
        SELECT * FROM fa
        """
    ).fetchdf()
    con.close()
    df["msno"] = df["msno"].astype(str)
    return df
