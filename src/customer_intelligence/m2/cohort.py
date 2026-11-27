"""Monthly cohort acquisition, entitlement, and monetization tables."""

from __future__ import annotations

from typing import Any

import duckdb
import pandas as pd

from customer_intelligence.m2.config import M2Config


def _dev_partition_sql(partitions: tuple[str, ...]) -> str:
    return ", ".join(f"'{p}'" for p in partitions)


def build_development_roster(con: duckdb.DuckDBPyConnection, cfg: M2Config) -> None:
    """One row per development customer (partition-explicit; held-out excluded)."""
    parts = _dev_partition_sql(cfg.development_partitions)
    glob = cfg.m1c_landmarks_glob
    con.execute(
        f"""
        CREATE OR REPLACE TABLE analysis.dev_customers AS
        SELECT
          msno,
          ANY_VALUE(acquisition_date) AS acquisition_date,
          ANY_VALUE(acquisition_month) AS acquisition_month,
          ANY_VALUE(temporal_partition) AS temporal_partition,
          ANY_VALUE(CAST(acquisition_date + INTERVAL {cfg.horizon_days} DAY AS DATE))
            AS h180_end,
          BOOL_OR(monetary_label_mature) AS monetary_label_mature
        FROM read_parquet('{glob}')
        WHERE temporal_partition IN ({parts})
          AND landmark_days = 30
        GROUP BY msno
        """
    )


def cohort_acquisition_volumes(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    return con.execute(
        """
        SELECT
          acquisition_month,
          temporal_partition,
          COUNT(*) AS n_customers,
          SUM(CASE WHEN monetary_label_mature THEN 1 ELSE 0 END) AS n_h180_mature
        FROM analysis.dev_customers
        GROUP BY 1, 2
        ORDER BY 1, 2
        """
    ).df()


def cohort_active_entitlement_by_age(
    con: duckdb.DuckDBPyConnection, cfg: M2Config
) -> pd.DataFrame:
    """Share of original cohort members with active entitlement at fixed ages.

    Uses validated M1.B entitlement intervals. Denominator is the original monthly
    acquisition cohort size (includes later churned / reactivated customers).
    Ages with incomplete follow-up (acq + age > observation_end) are flagged.
    """
    ages = cfg.cohort_age_grid_days
    age_values = ", ".join(str(a) for a in ages)
    ent = str(cfg.m1b_entitlement_parquet)
    obs = cfg.observation_end.isoformat()
    return con.execute(
        f"""
        WITH ages AS (
          SELECT UNNEST([{age_values}]) AS age_days
        ),
        customer_age AS (
          SELECT
            c.msno,
            c.acquisition_month,
            c.temporal_partition,
            a.age_days,
            CAST(c.acquisition_date + INTERVAL (a.age_days) DAY AS DATE) AS as_of,
            (CAST(c.acquisition_date + INTERVAL (a.age_days) DAY AS DATE) <= DATE '{obs}')
              AS followup_complete
          FROM analysis.dev_customers c
          CROSS JOIN ages a
        ),
        active_flag AS (
          SELECT
            ca.acquisition_month,
            ca.temporal_partition,
            ca.age_days,
            ca.followup_complete,
            ca.msno,
            MAX(CASE WHEN e.msno IS NOT NULL THEN 1 ELSE 0 END) AS is_active
          FROM customer_age ca
          LEFT JOIN read_parquet('{ent}') e
            ON e.msno = ca.msno
           AND e.start_date <= ca.as_of
           AND e.end_date >= ca.as_of
           AND e.is_cancel_adjustment = FALSE
          GROUP BY 1, 2, 3, 4, 5
        )
        SELECT
          acquisition_month,
          temporal_partition,
          age_days,
          COUNT(*) AS n_original,
          SUM(CASE WHEN followup_complete THEN 1 ELSE 0 END) AS n_followup_complete,
          SUM(CASE WHEN followup_complete AND is_active = 1 THEN 1 ELSE 0 END)
            AS n_active_complete,
          CASE
            WHEN SUM(CASE WHEN followup_complete THEN 1 ELSE 0 END) > 0
            THEN SUM(CASE WHEN followup_complete AND is_active = 1 THEN 1 ELSE 0 END)
                 * 1.0 / SUM(CASE WHEN followup_complete THEN 1 ELSE 0 END)
            ELSE NULL
          END AS active_share_among_complete_followup,
          BOOL_AND(followup_complete) AS all_followup_complete
        FROM active_flag
        GROUP BY 1, 2, 3
        ORDER BY 1, 2, 3
        """
    ).df()


def cohort_cumulative_payments_by_age(
    con: duckdb.DuckDBPyConnection, cfg: M2Config
) -> pd.DataFrame:
    """Mean cumulative recorded eligible payments per original cohort member.

    Incomplete follow-up is not treated as zero: payment sums and means use only
    customers whose acq+age window is fully observed; denominators are reported.
    """
    ages = cfg.cohort_age_grid_days
    age_values = ", ".join(str(a) for a in ages)
    obs = cfg.observation_end.isoformat()
    m1a = str(cfg.m1a_duckdb)
    try:
        con.execute(f"ATTACH '{m1a}' AS m1a (READ_ONLY)")
    except duckdb.Error:
        pass
    return con.execute(
        f"""
        WITH ages AS (
          SELECT UNNEST([{age_values}]) AS age_days
        ),
        pay_age AS (
          SELECT
            c.msno,
            c.acquisition_month,
            c.temporal_partition,
            c.acquisition_date,
            date_diff('day', c.acquisition_date, p.transaction_date) AS age_at_pay,
            p.recorded_eligible_payment_amount_ntd AS amount_ntd
          FROM analysis.dev_customers c
          JOIN m1a.main_intermediate.int_payment_events p
            ON p.msno = c.msno
           AND p.transaction_date >= c.acquisition_date
           AND p.transaction_date <= CAST(
                 c.acquisition_date + INTERVAL {cfg.horizon_days} DAY AS DATE
               )
        ),
        customer_age AS (
          SELECT
            c.msno,
            c.acquisition_month,
            c.temporal_partition,
            a.age_days,
            (CAST(c.acquisition_date + INTERVAL (a.age_days) DAY AS DATE) <= DATE '{obs}')
              AS followup_complete
          FROM analysis.dev_customers c
          CROSS JOIN ages a
        ),
        cum AS (
          SELECT
            ca.acquisition_month,
            ca.temporal_partition,
            ca.age_days,
            ca.followup_complete,
            ca.msno,
            COALESCE(SUM(p.amount_ntd), 0) AS cum_pay
          FROM customer_age ca
          LEFT JOIN pay_age p
            ON p.msno = ca.msno
           AND p.age_at_pay <= ca.age_days
          GROUP BY 1, 2, 3, 4, 5
        )
        SELECT
          acquisition_month,
          temporal_partition,
          age_days,
          COUNT(*) AS n_original,
          SUM(CASE WHEN followup_complete THEN 1 ELSE 0 END) AS n_followup_complete,
          SUM(CASE WHEN followup_complete THEN cum_pay ELSE 0 END) AS sum_cum_pay_complete_ntd,
          CASE
            WHEN SUM(CASE WHEN followup_complete THEN 1 ELSE 0 END) > 0
            THEN SUM(CASE WHEN followup_complete THEN cum_pay ELSE 0 END)
                 * 1.0 / SUM(CASE WHEN followup_complete THEN 1 ELSE 0 END)
            ELSE NULL
          END AS mean_cum_pay_per_original_complete_ntd,
          BOOL_AND(followup_complete) AS all_followup_complete
        FROM cum
        GROUP BY 1, 2, 3
        ORDER BY 1, 2, 3
        """
    ).df()


def initial_plan_and_billing(con: duckdb.DuckDBPyConnection, cfg: M2Config) -> dict[str, Any]:
    """Initial plan composition and billing characteristics by partition."""
    m1a = str(cfg.m1a_duckdb)
    # ATTACH may already exist from cumulative payments
    try:
        con.execute(f"ATTACH '{m1a}' AS m1a (READ_ONLY)")
    except duckdb.Error:
        pass

    by_plan = con.execute(
        """
        SELECT
          c.temporal_partition,
          d.first_payment_plan_days AS plan_days,
          COUNT(*) AS n_customers,
          AVG(d.first_payment_amount_ntd) AS mean_first_payment_ntd,
          MEDIAN(d.first_payment_amount_ntd) AS median_first_payment_ntd,
          AVG(CASE WHEN d.first_payment_day_ambiguous THEN 1.0 ELSE 0.0 END)
            AS share_first_day_ambiguous
        FROM analysis.dev_customers c
        JOIN m1a.main_marts.dim_customers d USING (msno)
        GROUP BY 1, 2
        ORDER BY 1, n_customers DESC
        """
    ).df()

    summary = con.execute(
        """
        SELECT
          c.temporal_partition,
          COUNT(*) AS n_customers,
          AVG(CASE WHEN d.first_payment_plan_days = 30 THEN 1.0 ELSE 0.0 END)
            AS share_plan_30,
          AVG(CASE WHEN d.first_payment_plan_days = 31 THEN 1.0 ELSE 0.0 END)
            AS share_plan_31,
          AVG(CASE WHEN d.first_payment_plan_days NOT IN (30, 31) THEN 1.0 ELSE 0.0 END)
            AS share_plan_other,
          AVG(d.first_payment_amount_ntd) AS mean_first_payment_ntd,
          AVG(CASE WHEN d.first_payment_day_ambiguous THEN 1.0 ELSE 0.0 END)
            AS share_first_day_ambiguous,
          AVG(d.registration_to_acquisition_days) AS mean_reg_to_acq_days
        FROM analysis.dev_customers c
        JOIN m1a.main_marts.dim_customers d USING (msno)
        GROUP BY 1
        ORDER BY 1
        """
    ).df()

    return {
        "by_partition_summary": _df_records(summary),
        "by_partition_plan_days": _df_records(by_plan),
    }


def structured_eligibility_composition(
    con: duckdb.DuckDBPyConnection, cfg: M2Config
) -> dict[str, Any]:
    """Descriptive comparison of structured-comparator eligibility train vs validation.

    Relates observable plan composition and expiration-boundary frequencies to
    eligibility rates. Interpretations are descriptive, not causal.
    """
    parts = _dev_partition_sql(cfg.development_partitions)
    glob = cfg.m1c_landmarks_glob
    df = con.execute(
        f"""
        SELECT
          temporal_partition,
          landmark_days,
          COUNT(*) AS n_customers,
          SUM(CASE WHEN survival_risk_set_eligible THEN 1 ELSE 0 END) AS n_survival_risk,
          SUM(CASE WHEN structured_comparator_eligible THEN 1 ELSE 0 END) AS n_structured,
          SUM(CASE WHEN survival_risk_set_eligible AND expire_equals_landmark THEN 1 ELSE 0 END)
            AS n_expire_equals_landmark_in_risk,
          SUM(CASE WHEN survival_risk_set_eligible
                    AND observable_plan_days = 30
                    AND NOT COALESCE(observable_plan_ambiguous, FALSE)
               THEN 1 ELSE 0 END) AS n_risk_plan30_unambiguous,
          SUM(CASE WHEN survival_risk_set_eligible
                    AND observable_plan_days IS NULL
               THEN 1 ELSE 0 END) AS n_risk_plan_null,
          SUM(CASE WHEN survival_risk_set_eligible
                    AND observable_plan_days IS NOT NULL
                    AND observable_plan_days <> 30
               THEN 1 ELSE 0 END) AS n_risk_plan_non30,
          AVG(CASE WHEN survival_risk_set_eligible THEN remaining_entitlement_days END)
            AS mean_remaining_entitlement_in_risk,
          AVG(CASE WHEN structured_comparator_eligible THEN observable_plan_list_price END)
            AS mean_list_price_structured
        FROM read_parquet('{glob}')
        WHERE temporal_partition IN ({parts})
        GROUP BY 1, 2
        ORDER BY 2, 1
        """
    ).df()

    # Eligibility rates relative to partition size and risk set
    records = _df_records(df)
    for r in records:
        n = r["n_customers"] or 0
        n_risk = r["n_survival_risk"] or 0
        r["survival_risk_rate"] = (n_risk / n) if n else None
        r["structured_rate_of_partition"] = (
            (r["n_structured"] / n) if n else None
        )
        r["structured_rate_of_risk_set"] = (
            (r["n_structured"] / n_risk) if n_risk else None
        )
        r["expire_eq_landmark_share_of_risk"] = (
            (r["n_expire_equals_landmark_in_risk"] / n_risk) if n_risk else None
        )
        r["plan30_share_of_risk"] = (
            (r["n_risk_plan30_unambiguous"] / n_risk) if n_risk else None
        )

    return {
        "note": (
            "Structured eligibility requires inclusive-active first-episode risk-set "
            "membership and unambiguous observable 30-day plan. Differences between "
            "initial_train and validation in plan-30 share and expire-equals-landmark "
            "frequency are descriptive correlates of eligibility rates, not causal effects."
        ),
        "by_partition_landmark": records,
    }


def _df_records(df: pd.DataFrame) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for row in df.to_dict(orient="records"):
        clean: dict[str, Any] = {}
        for k, v in row.items():
            if pd.isna(v):
                clean[k] = None
            elif hasattr(v, "isoformat"):
                clean[k] = v.isoformat()
            elif isinstance(v, (float, int)):
                clean[k] = float(v) if isinstance(v, float) else int(v)
            else:
                clean[k] = v
        out.append(clean)
    return out


def run_cohort_analysis(con: duckdb.DuckDBPyConnection, cfg: M2Config) -> dict[str, Any]:
    build_development_roster(con, cfg)
    volumes = cohort_acquisition_volumes(con)
    # Entitlement-by-age can be expensive; compute on monthly cohorts via SQL
    active = cohort_active_entitlement_by_age(con, cfg)
    payments = cohort_cumulative_payments_by_age(con, cfg)
    plans = initial_plan_and_billing(con, cfg)
    structured = structured_eligibility_composition(con, cfg)

    n_dev = con.execute("SELECT COUNT(*) FROM analysis.dev_customers").fetchone()[0]
    by_part = con.execute(
        """
        SELECT temporal_partition, COUNT(*) AS n
        FROM analysis.dev_customers GROUP BY 1 ORDER BY 1
        """
    ).df()

    return {
        "population": {
            "scope": "initial_train ∪ validation (development)",
            "held_out_excluded": True,
            "n_development_customers": int(n_dev),
            "by_partition": _df_records(by_part),
        },
        "acquisition_volumes": _df_records(volumes),
        "active_entitlement_by_age": _df_records(active),
        "cumulative_payments_by_age": _df_records(payments),
        "initial_plan_billing": plans,
        "structured_eligibility_composition": structured,
    }
