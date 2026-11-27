"""Reactivation frequencies and monetization diagnostics (retrospective)."""

from __future__ import annotations

from typing import Any

import duckdb
import pandas as pd

from customer_intelligence.m2.config import M2Config


def _parts_sql(partitions: tuple[str, ...]) -> str:
    return ", ".join(f"'{p}'" for p in partitions)


def _df_records(df: pd.DataFrame) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for row in df.to_dict(orient="records"):
        clean: dict[str, Any] = {}
        for k, v in row.items():
            if pd.isna(v):
                clean[k] = None
            elif hasattr(v, "isoformat"):
                clean[k] = v.isoformat()
            elif isinstance(v, float):
                clean[k] = float(v)
            elif isinstance(v, int):
                clean[k] = int(v)
            else:
                clean[k] = v
        out.append(clean)
    return out


def reactivation_frequencies(
    con: duckdb.DuckDBPyConnection, cfg: M2Config
) -> dict[str, Any]:
    """Observed reactivation under explicit fixed-horizon denominators.

    Mature development cohorts only (H180-mature). Frequencies are not
    censoring-adjusted probabilities.
    """
    life = str(cfg.m1b_lifecycle_parquet)
    h = cfg.horizon_days
    s = cfg.survival_horizon_days
    obs = cfg.observation_end.isoformat()

    df = con.execute(
        f"""
        SELECT
          c.temporal_partition,
          COUNT(*) AS n_h180_mature,
          SUM(
            CASE
              WHEN l.first_effective_churn_date IS NOT NULL
               AND l.first_effective_churn_date
                   <= CAST(c.acquisition_date + INTERVAL {s} DAY AS DATE)
               AND l.first_confirmation_date IS NOT NULL
               AND l.first_confirmation_date <= DATE '{obs}'
              THEN 1 ELSE 0
            END
          ) AS n_h150_confirmed_churn,
          SUM(
            CASE
              WHEN l.first_effective_churn_date IS NOT NULL
               AND l.first_effective_churn_date
                   <= CAST(c.acquisition_date + INTERVAL {s} DAY AS DATE)
               AND l.first_confirmation_date IS NOT NULL
               AND l.first_confirmation_date <= DATE '{obs}'
               AND l.first_reactivation_date IS NOT NULL
               AND l.first_reactivation_date
                   <= CAST(c.acquisition_date + INTERVAL {h} DAY AS DATE)
              THEN 1 ELSE 0
            END
          ) AS n_reactivated_within_h180
        FROM analysis.dev_customers c
        JOIN read_parquet('{life}') l USING (msno)
        WHERE c.monetary_label_mature
        GROUP BY 1
        ORDER BY 1
        """
    ).df()

    records = _df_records(df)
    for r in records:
        den = r["n_h150_confirmed_churn"] or 0
        r["observed_reactivation_freq_among_h150_confirmed"] = (
            (r["n_reactivated_within_h180"] / den) if den else None
        )
        r["definition"] = (
            "n_reactivated_within_h180 / n_h150_confirmed_churn among H180-mature "
            "development customers; observed frequency only."
        )

    pooled = {
        "n_h180_mature": int(df["n_h180_mature"].sum()),
        "n_h150_confirmed_churn": int(df["n_h150_confirmed_churn"].sum()),
        "n_reactivated_within_h180": int(df["n_reactivated_within_h180"].sum()),
    }
    den = pooled["n_h150_confirmed_churn"]
    pooled["observed_reactivation_freq_among_h150_confirmed"] = (
        pooled["n_reactivated_within_h180"] / den if den else None
    )

    return {
        "scope": "H180-mature development customers",
        "by_partition": records,
        "development_pooled": pooled,
    }


def remaining_by_landmark_state(
    con: duckdb.DuckDBPyConnection, cfg: M2Config
) -> dict[str, Any]:
    parts = _parts_sql(cfg.development_partitions)
    glob = cfg.m1c_landmarks_glob
    df = con.execute(
        f"""
        SELECT
          temporal_partition,
          landmark_days,
          landmark_lifecycle_state AS state,
          COUNT(*) AS n_customers,
          SUM(remaining_payments_ntd) AS sum_remaining_ntd,
          AVG(remaining_payments_ntd) AS mean_remaining_ntd
        FROM read_parquet('{glob}')
        WHERE temporal_partition IN ({parts})
          AND monetary_label_mature
          AND remaining_payments_ntd IS NOT NULL
        GROUP BY 1, 2, 3
        ORDER BY 2, 1, 3
        """
    ).df()
    return {
        "definition": (
            "H180 remaining recorded eligible payments by observable landmark state "
            "among monetary-mature development customers."
        ),
        "rows": _df_records(df),
    }


def post_churn_payment_shares(
    con: duckdb.DuckDBPyConnection, cfg: M2Config
) -> dict[str, Any]:
    """Post-first-churn and post-confirmation payment shares at L30/L60.

    Among monetary-mature development customers. Numerators are remaining-window
    payments after effective churn / confirmation; denominators are total
    remaining payments in the analysis population (or structured subset).
    """
    parts = _parts_sql(cfg.development_partitions)
    glob = cfg.m1c_landmarks_glob
    life = str(cfg.m1b_lifecycle_parquet)
    m1a = str(cfg.m1a_duckdb)
    h = cfg.horizon_days

    try:
        con.execute(f"ATTACH '{m1a}' AS m1a (READ_ONLY)")
    except duckdb.Error:
        pass

    results: dict[str, Any] = {"landmarks": {}}
    for L in cfg.landmarks_days:
        # Full monetary population
        full = con.execute(
            f"""
            WITH base AS (
              SELECT
                lm.msno,
                lm.temporal_partition,
                lm.landmark_date,
                lm.acquisition_date,
                lm.remaining_payments_ntd,
                lm.structured_comparator_eligible,
                l.first_effective_churn_date AS eff,
                l.first_confirmation_date AS conf,
                CAST(lm.acquisition_date + INTERVAL {h} DAY AS DATE) AS h180_end
              FROM read_parquet('{glob}') lm
              JOIN read_parquet('{life}') l USING (msno)
              WHERE lm.temporal_partition IN ({parts})
                AND lm.landmark_days = {int(L)}
                AND lm.monetary_label_mature
                AND lm.remaining_payments_ntd IS NOT NULL
            ),
            pay AS (
              SELECT
                b.msno,
                b.temporal_partition,
                b.remaining_payments_ntd,
                b.structured_comparator_eligible,
                COALESCE(SUM(
                  CASE
                    WHEN b.eff IS NOT NULL
                     AND p.transaction_date > b.eff
                     AND p.transaction_date > b.landmark_date
                     AND p.transaction_date <= b.h180_end
                    THEN p.recorded_eligible_payment_amount_ntd ELSE 0
                  END
                ), 0) AS post_eff_remaining_ntd,
                COALESCE(SUM(
                  CASE
                    WHEN b.conf IS NOT NULL
                     AND p.transaction_date > b.conf
                     AND p.transaction_date > b.landmark_date
                     AND p.transaction_date <= b.h180_end
                    THEN p.recorded_eligible_payment_amount_ntd ELSE 0
                  END
                ), 0) AS post_conf_remaining_ntd
              FROM base b
              LEFT JOIN m1a.main_intermediate.int_payment_events p
                ON p.msno = b.msno
               AND p.transaction_date > b.landmark_date
               AND p.transaction_date <= b.h180_end
              GROUP BY 1, 2, 3, 4
            )
            SELECT
              'full_monetary' AS population,
              COUNT(*) AS n_customers,
              SUM(remaining_payments_ntd) AS sum_remaining_ntd,
              SUM(post_eff_remaining_ntd) AS sum_post_eff_remaining_ntd,
              SUM(post_conf_remaining_ntd) AS sum_post_conf_remaining_ntd,
              SUM(post_eff_remaining_ntd) * 1.0 / NULLIF(SUM(remaining_payments_ntd), 0)
                AS share_post_eff_of_remaining,
              SUM(post_conf_remaining_ntd) * 1.0 / NULLIF(SUM(remaining_payments_ntd), 0)
                AS share_post_conf_of_remaining
            FROM pay
            UNION ALL
            SELECT
              'structured_comparator' AS population,
              COUNT(*) AS n_customers,
              SUM(remaining_payments_ntd) AS sum_remaining_ntd,
              SUM(post_eff_remaining_ntd) AS sum_post_eff_remaining_ntd,
              SUM(post_conf_remaining_ntd) AS sum_post_conf_remaining_ntd,
              SUM(post_eff_remaining_ntd) * 1.0 / NULLIF(SUM(remaining_payments_ntd), 0)
                AS share_post_eff_of_remaining,
              SUM(post_conf_remaining_ntd) * 1.0 / NULLIF(SUM(remaining_payments_ntd), 0)
                AS share_post_conf_of_remaining
            FROM pay
            WHERE structured_comparator_eligible
            """
        ).df()

        # Subsequent plan/price changes within structured comparator (retrospective)
        plan_chg = con.execute(
            f"""
            WITH base AS (
              SELECT
                lm.msno,
                lm.landmark_date,
                lm.acquisition_date,
                lm.observable_plan_days AS plan_at_landmark,
                lm.observable_plan_list_price AS price_at_landmark,
                CAST(lm.acquisition_date + INTERVAL {h} DAY AS DATE) AS h180_end
              FROM read_parquet('{glob}') lm
              WHERE lm.temporal_partition IN ({parts})
                AND lm.landmark_days = {int(L)}
                AND lm.monetary_label_mature
                AND lm.structured_comparator_eligible
            ),
            later AS (
              SELECT
                b.msno,
                BOOL_OR(
                  p.payment_plan_days IS NOT NULL
                  AND b.plan_at_landmark IS NOT NULL
                  AND p.payment_plan_days <> b.plan_at_landmark
                ) AS plan_changed,
                BOOL_OR(
                  p.plan_list_price IS NOT NULL
                  AND b.price_at_landmark IS NOT NULL
                  AND p.plan_list_price <> b.price_at_landmark
                ) AS price_changed
              FROM base b
              LEFT JOIN m1a.main_intermediate.int_payment_events p
                ON p.msno = b.msno
               AND p.transaction_date > b.landmark_date
               AND p.transaction_date <= b.h180_end
              GROUP BY 1
            )
            SELECT
              COUNT(*) AS n_structured,
              SUM(CASE WHEN plan_changed THEN 1 ELSE 0 END) AS n_subsequent_plan_change,
              SUM(CASE WHEN price_changed THEN 1 ELSE 0 END) AS n_subsequent_price_change,
              AVG(CASE WHEN plan_changed THEN 1.0 ELSE 0.0 END) AS share_plan_change,
              AVG(CASE WHEN price_changed THEN 1.0 ELSE 0.0 END) AS share_price_change
            FROM later
            """
        ).df()

        results["landmarks"][str(L)] = {
            "payment_shares": _df_records(full),
            "subsequent_plan_price_changes_structured": _df_records(plan_chg)[0],
        }

    results["note"] = (
        "Retrospective diagnostics only — not eligibility conditions or predictive "
        "features. Omitted post-churn payments in the structured comparator are "
        "specification-error diagnostics for M4 structured CLV."
    )
    return results


def run_reactivation_analysis(
    con: duckdb.DuckDBPyConnection, cfg: M2Config
) -> dict[str, Any]:
    return {
        "reactivation_frequencies": reactivation_frequencies(con, cfg),
        "remaining_payments_by_landmark_state": remaining_by_landmark_state(con, cfg),
        "post_churn_and_structured_omission": post_churn_payment_shares(con, cfg),
    }
