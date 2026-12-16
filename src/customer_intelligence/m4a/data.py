"""Load development landmark and payment tables for M4.A (held-out excluded early)."""

from __future__ import annotations

from typing import Any

import duckdb

from customer_intelligence.m4a.config import M4AConfig


def _parts_sql(partitions: tuple[str, ...]) -> str:
    return ", ".join(f"'{p}'" for p in partitions)


def connect(cfg: M4AConfig) -> duckdb.DuckDBPyConnection:
    threads = int(cfg.resources.get("duckdb_threads", 4))
    mem = str(cfg.resources.get("duckdb_memory_limit", "12GB"))
    db_path = cfg.interim_dir / "m4a_analysis.duckdb"
    cfg.interim_dir.mkdir(parents=True, exist_ok=True)
    if db_path.exists():
        db_path.unlink()
    con = duckdb.connect(str(db_path))
    con.execute(f"PRAGMA threads={threads}")
    con.execute(f"PRAGMA memory_limit='{mem}'")
    con.execute("CREATE SCHEMA IF NOT EXISTS analysis")
    return con


def assert_inputs(cfg: M4AConfig) -> None:
    missing: list[str] = []
    if not cfg.m1a_duckdb.exists():
        missing.append(str(cfg.m1a_duckdb))
    parent = cfg.repo_root / "data/interim/m1c"
    if not list(parent.glob("landmarks_part_*.parquet")):
        missing.append(cfg.m1c_landmarks_glob)
    for p in (
        cfg.m1b_lifecycle_parquet,
        cfg.m1b_entitlement_parquet,
        cfg.m1b_episodes_parquet,
    ):
        if not p.exists():
            missing.append(str(p))
    if missing:
        raise FileNotFoundError("Missing M4.A inputs: " + ", ".join(missing))


def build_development_landmarks(con: duckdb.DuckDBPyConnection, cfg: M4AConfig) -> None:
    """Customer-landmark rows for development partitions only; mature monetary labels."""
    parts = _parts_sql(cfg.development_partitions)
    excl = _parts_sql(cfg.excluded_partitions)
    glob = cfg.m1c_landmarks_glob
    landmarks = ", ".join(str(x) for x in cfg.landmarks_days)
    con.execute(
        f"""
        CREATE OR REPLACE TABLE analysis.dev_landmarks AS
        SELECT
          CAST(msno AS VARCHAR) AS msno,
          landmark_days,
          landmark_date,
          acquisition_date,
          temporal_partition,
          monetary_label_mature,
          remaining_payments_ntd,
          observed_payments_ntd,
          total_h180_payments_ntd,
          n_remaining_payment_events_h180,
          n_observed_payment_events_h180,
          monetary_reconciliation_ok,
          survival_risk_set_eligible,
          structured_comparator_eligible,
          landmark_lifecycle_state,
          remaining_entitlement_days,
          expire_equals_landmark,
          observable_plan_days,
          observable_plan_list_price,
          observable_is_auto_renew,
          observable_plan_ambiguous,
          last_eligible_payment_amount_ntd,
          mean_eligible_payment_amount_ntd,
          cum_observed_payment_amount_ntd,
          n_observed_payments,
          n_observed_transactions,
          days_since_last_payment,
          days_since_last_transaction,
          n_cancel_events_observed,
          n_renewal_like_events_observed,
          had_observable_plan_change,
          registration_to_acquisition_days,
          acquisition_episode_id,
          CAST(acquisition_date + INTERVAL {cfg.survival_horizon_days} DAY AS DATE)
            AS h150_end,
          CAST(acquisition_date + INTERVAL {cfg.horizon_days} DAY AS DATE)
            AS h180_end
        FROM read_parquet('{glob}')
        WHERE temporal_partition IN ({parts})
          AND temporal_partition NOT IN ({excl})
          AND landmark_days IN ({landmarks})
          AND monetary_label_mature
          AND remaining_payments_ntd IS NOT NULL
        """
    )
    # Guard: no excluded partitions
    leak = con.execute(
        f"""
        SELECT COUNT(*) FROM analysis.dev_landmarks
        WHERE temporal_partition IN ({excl})
        """
    ).fetchone()[0]
    if leak:
        raise RuntimeError("Excluded partitions leaked into M4.A development landmarks")


def attach_payment_events(con: duckdb.DuckDBPyConnection, cfg: M4AConfig) -> None:
    """Eligible payment events for development customers only."""
    con.execute(f"ATTACH '{cfg.m1a_duckdb}' AS m1a (READ_ONLY)")
    con.execute(
        """
        CREATE OR REPLACE TABLE analysis.dev_customers AS
        SELECT DISTINCT msno, acquisition_date, temporal_partition
        FROM analysis.dev_landmarks
        """
    )
    con.execute(
        """
        CREATE OR REPLACE TABLE analysis.dev_payment_events AS
        SELECT
          CAST(p.msno AS VARCHAR) AS msno,
          p.transaction_date,
          p.actual_amount_paid,
          p.payment_plan_days,
          p.plan_list_price,
          p.is_auto_renew,
          p.membership_expire_date,
          p.source_file,
          p.representative_source_row_number
        FROM m1a.main_intermediate.int_payment_events p
        INNER JOIN analysis.dev_customers c ON CAST(p.msno AS VARCHAR) = c.msno
        """
    )


def build_remaining_payment_facts(con: duckdb.DuckDBPyConnection, cfg: M4AConfig) -> None:
    """Per customer-landmark remaining payment aggregates in (T, A+180]."""
    con.execute(
        f"""
        CREATE OR REPLACE TABLE analysis.remaining_payment_facts AS
        WITH rem AS (
          SELECT
            lm.msno,
            lm.landmark_days,
            lm.temporal_partition,
            lm.structured_comparator_eligible,
            lm.remaining_payments_ntd AS label_remaining,
            p.transaction_date,
            p.actual_amount_paid,
            (p.transaction_date - lm.acquisition_date) AS acquisition_age_days,
            CASE
              WHEN p.transaction_date > lm.landmark_date
               AND p.transaction_date <= lm.h150_end THEN 'early'
              WHEN p.transaction_date > lm.h150_end
               AND p.transaction_date <= lm.h180_end THEN 'tail'
              ELSE 'out'
            END AS horizon_bucket
          FROM analysis.dev_landmarks lm
          LEFT JOIN analysis.dev_payment_events p
            ON lm.msno = p.msno
           AND p.transaction_date > lm.landmark_date
           AND p.transaction_date <= lm.h180_end
        )
        SELECT
          msno,
          landmark_days,
          temporal_partition,
          structured_comparator_eligible,
          ANY_VALUE(label_remaining) AS label_remaining,
          COALESCE(SUM(actual_amount_paid), 0) AS y_remaining,
          COALESCE(SUM(CASE WHEN horizon_bucket = 'early' THEN actual_amount_paid ELSE 0 END), 0)
            AS y_early,
          COALESCE(SUM(CASE WHEN horizon_bucket = 'tail' THEN actual_amount_paid ELSE 0 END), 0)
            AS y_tail,
          COALESCE(SUM(CASE WHEN acquisition_age_days = {cfg.survival_horizon_days}
                            THEN actual_amount_paid ELSE 0 END), 0) AS y_exact_age_150,
          COALESCE(SUM(CASE WHEN acquisition_age_days = {cfg.horizon_days}
                            THEN actual_amount_paid ELSE 0 END), 0) AS y_exact_age_180,
          COUNT(actual_amount_paid) AS n_remaining,
          COUNT(DISTINCT transaction_date) AS n_remaining_days,
          COUNT(CASE WHEN horizon_bucket = 'tail' THEN 1 END) AS n_tail_events,
          MAX(actual_amount_paid) AS max_remaining_payment,
          AVG(actual_amount_paid) AS mean_remaining_payment
        FROM rem
        GROUP BY 1, 2, 3, 4
        """
    )
    # Same-day multiplicity among remaining payments
    con.execute(
        """
        CREATE OR REPLACE TABLE analysis.remaining_same_day AS
        SELECT
          lm.msno,
          lm.landmark_days,
          lm.temporal_partition,
          lm.structured_comparator_eligible,
          MAX(day_n) > 1 AS has_same_day_multi_payment,
          MAX(day_n) AS max_payments_on_one_day
        FROM analysis.dev_landmarks lm
        LEFT JOIN (
          SELECT
            lm2.msno,
            lm2.landmark_days,
            p.transaction_date,
            COUNT(*) AS day_n
          FROM analysis.dev_landmarks lm2
          JOIN analysis.dev_payment_events p
            ON lm2.msno = p.msno
           AND p.transaction_date > lm2.landmark_date
           AND p.transaction_date <= lm2.h180_end
          GROUP BY 1, 2, 3
        ) d ON lm.msno = d.msno AND lm.landmark_days = d.landmark_days
        GROUP BY 1, 2, 3, 4
        """
    )


def reconcile_populations(con: duckdb.DuckDBPyConnection, cfg: M4AConfig) -> dict[str, Any]:
    """Reconcile cell counts and L30/L60 customer identity within partitions."""
    counts = con.execute(
        """
        SELECT
          temporal_partition,
          landmark_days,
          COUNT(*) AS n_full,
          SUM(CASE WHEN structured_comparator_eligible THEN 1 ELSE 0 END) AS n_structured,
          SUM(CASE WHEN remaining_payments_ntd IS NULL THEN 1 ELSE 0 END) AS n_missing_target
        FROM analysis.dev_landmarks
        GROUP BY 1, 2
        ORDER BY 1, 2
        """
    ).df()
    identity = con.execute(
        """
        WITH l30 AS (
          SELECT temporal_partition, msno FROM analysis.dev_landmarks WHERE landmark_days = 30
        ),
        l60 AS (
          SELECT temporal_partition, msno FROM analysis.dev_landmarks WHERE landmark_days = 60
        )
        SELECT
          COALESCE(a.temporal_partition, b.temporal_partition) AS temporal_partition,
          COUNT(a.msno) AS n_l30,
          COUNT(b.msno) AS n_l60,
          COUNT(CASE WHEN a.msno IS NOT NULL AND b.msno IS NOT NULL THEN 1 END) AS n_both,
          COUNT(CASE WHEN a.msno IS NOT NULL AND b.msno IS NULL THEN 1 END) AS only_l30,
          COUNT(CASE WHEN a.msno IS NULL AND b.msno IS NOT NULL THEN 1 END) AS only_l60
        FROM l30 a
        FULL OUTER JOIN l60 b
          ON a.temporal_partition = b.temporal_partition AND a.msno = b.msno
        GROUP BY 1
        ORDER BY 1
        """
    ).df()
    money_recon = con.execute(
        """
        SELECT
          COUNT(*) AS n_facts,
          SUM(CASE WHEN y_remaining != label_remaining THEN 1 ELSE 0 END) AS n_label_mismatch,
          SUM(CASE WHEN y_early + y_tail != y_remaining THEN 1 ELSE 0 END) AS n_horizon_mismatch
        FROM analysis.remaining_payment_facts
        """
    ).fetchone()

    expected = cfg.expected_counts
    cell_checks: list[dict[str, Any]] = []
    all_ok = True
    for _, row in counts.iterrows():
        part = str(row["temporal_partition"])
        L = str(int(row["landmark_days"]))
        exp = expected.get(part, {}).get(L, {})
        full_ok = int(row["n_full"]) == int(exp.get("full_monetary", -1))
        struct_ok = int(row["n_structured"]) == int(exp.get("structured", -1))
        all_ok = all_ok and full_ok and struct_ok
        cell_checks.append(
            {
                "temporal_partition": part,
                "landmark_days": int(L),
                "n_full": int(row["n_full"]),
                "n_structured": int(row["n_structured"]),
                "expected_full": exp.get("full_monetary"),
                "expected_structured": exp.get("structured"),
                "full_ok": full_ok,
                "structured_ok": struct_ok,
                "n_missing_target": int(row["n_missing_target"]),
            }
        )

    identity_ok = bool(
        (identity["only_l30"] == 0).all() and (identity["only_l60"] == 0).all()
    )
    return {
        "cells": cell_checks,
        "all_expected_counts_match": all_ok,
        "l30_l60_identity_by_partition": identity.to_dict(orient="records"),
        "l30_l60_identical_within_partition": identity_ok,
        "payment_reconstruction": {
            "n_facts": int(money_recon[0]),
            "n_label_mismatch": int(money_recon[1]),
            "n_horizon_mismatch": int(money_recon[2]),
            "label_reconciles": int(money_recon[1]) == 0,
            "horizon_reconciles": int(money_recon[2]) == 0,
        },
        "held_out_excluded": True,
        "outside_primary_excluded": True,
    }
