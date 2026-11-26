"""M1.A reconciliation diagnostics against contracts and M0 findings."""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd

from customer_intelligence.data.config import M1AConfig, load_m1a_config


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=str) + "\n", encoding="utf-8")


def _write_csv(path: Path, df: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def run_reconciliation(cfg: M1AConfig | None = None) -> dict[str, Any]:
    """Query built dbt relations and emit aggregate reconciliation artifacts."""
    cfg = cfg or load_m1a_config()
    db_path = cfg.duckdb_path
    if not db_path.exists():
        raise FileNotFoundError(f"DuckDB database not found: {db_path}")

    obs_start = cfg.provenance["documented_observation_start"]
    obs_end = cfg.provenance["documented_observation_end"]

    t0 = time.perf_counter()
    con = duckdb.connect(str(db_path), read_only=True)
    try:
        source_counts = con.execute(
            """
            SELECT
              source_file,
              COUNT(*) AS n_rows,
              COUNT(DISTINCT msno) AS n_customers
            FROM main_staging.stg_transactions
            GROUP BY 1
            ORDER BY 1
            """
        ).df()

        staging_totals = con.execute(
            """
            SELECT
              COUNT(*) AS n_stg_transactions,
              SUM(CASE WHEN transaction_date_parse_failed THEN 1 ELSE 0 END)
                AS n_txn_date_parse_failed,
              SUM(CASE WHEN membership_expire_date_parse_failed THEN 1 ELSE 0 END)
                AS n_expire_date_parse_failed,
              SUM(CASE WHEN expire_before_transaction THEN 1 ELSE 0 END)
                AS n_expire_before_txn,
              SUM(CASE WHEN actual_amount_paid < 0 THEN 1 ELSE 0 END)
                AS n_negative_amount,
              SUM(CASE WHEN actual_amount_paid = 0 THEN 1 ELSE 0 END) AS n_zero_amount,
              SUM(CASE WHEN is_cancel = 1 THEN 1 ELSE 0 END) AS n_cancel,
              SUM(CASE WHEN actual_amount_paid > 0 AND is_cancel = 0
                       THEN actual_amount_paid ELSE 0 END)
                AS sum_payment_candidate_raw_staged
            FROM main_staging.stg_transactions
            """
        ).df().to_dict(orient="records")[0]

        members_summary = con.execute(
            """
            SELECT
              COUNT(*) AS n_rows,
              COUNT(DISTINCT msno) AS n_distinct_msno,
              SUM(CASE WHEN registration_init_time_parse_failed THEN 1 ELSE 0 END)
                AS n_registration_parse_failed,
              MIN(registration_init_time) AS min_registration,
              MAX(registration_init_time) AS max_registration
            FROM main_staging.stg_members
            """
        ).df().to_dict(orient="records")[0]
        members_summary["msno_unique"] = (
            int(members_summary["n_rows"]) == int(members_summary["n_distinct_msno"])
        )

        dedupe_by_source = con.execute(
            """
            WITH raw AS (
              SELECT source_file, COUNT(*) AS n_raw
              FROM main_staging.stg_transactions
              GROUP BY 1
            ),
            ded AS (
              SELECT
                source_file,
                COUNT(*) AS n_deduped,
                SUM(duplicate_count - 1) AS n_rows_removed,
                SUM(CASE WHEN duplicate_count > 1 THEN 1 ELSE 0 END)
                  AS n_duplicate_groups
              FROM main_intermediate.int_transactions_deduplicated
              GROUP BY 1
            )
            SELECT
              r.source_file,
              r.n_raw,
              d.n_deduped,
              d.n_rows_removed,
              d.n_duplicate_groups
            FROM raw r
            JOIN ded d USING (source_file)
            ORDER BY 1
            """
        ).df()

        dedupe_totals = con.execute(
            """
            SELECT
              COUNT(*) AS n_deduplicated_rows,
              SUM(duplicate_count - 1) AS n_exact_duplicate_rows_removed,
              SUM(CASE WHEN duplicate_count > 1 THEN 1 ELSE 0 END)
                AS n_exact_duplicate_groups,
              SUM(CASE WHEN actual_amount_paid > 0 AND is_cancel = 0
                       THEN actual_amount_paid ELSE 0 END)
                AS sum_payment_candidate_after_dedupe
            FROM main_intermediate.int_transactions_deduplicated
            """
        ).df().to_dict(orient="records")[0]

        cross_file = con.execute(
            """
            WITH v1 AS (
              SELECT
                msno, payment_method_id, payment_plan_days, plan_list_price,
                actual_amount_paid, is_auto_renew, transaction_date_raw,
                membership_expire_date_raw, is_cancel
              FROM main_intermediate.int_transactions_deduplicated
              WHERE source_file = 'transactions.csv'
            ),
            v2 AS (
              SELECT
                msno, payment_method_id, payment_plan_days, plan_list_price,
                actual_amount_paid, is_auto_renew, transaction_date_raw,
                membership_expire_date_raw, is_cancel
              FROM main_intermediate.int_transactions_deduplicated
              WHERE source_file = 'transactions_v2.csv'
            )
            SELECT COUNT(*) AS n_exact_payload_overlap_v1_v2
            FROM (
              SELECT * FROM v1
              INTERSECT
              SELECT * FROM v2
            )
            """
        ).fetchone()[0]

        same_day = con.execute(
            """
            WITH multi AS (
              SELECT msno, transaction_date, COUNT(*) AS n_rows
              FROM main_intermediate.int_transactions_deduplicated
              WHERE transaction_date IS NOT NULL
              GROUP BY 1, 2
              HAVING COUNT(*) > 1
            ),
            multi_pay AS (
              SELECT
                p.msno,
                p.transaction_date,
                COUNT(*) AS n_payment_events
              FROM main_intermediate.int_payment_events p
              INNER JOIN multi m USING (msno, transaction_date)
              GROUP BY 1, 2
            )
            SELECT
              (SELECT COUNT(*) FROM multi) AS n_customer_days_multi_txn,
              (SELECT COUNT(*) FROM multi_pay WHERE n_payment_events > 1)
                AS n_customer_days_multi_eligible_payment,
              (SELECT SUM(n_payment_events) FROM multi_pay WHERE n_payment_events > 1)
                AS n_eligible_payments_on_multi_payment_days
            """
        ).df().to_dict(orient="records")[0]

        payments = con.execute(
            """
            SELECT
              COUNT(*) AS n_recorded_eligible_payments,
              COUNT(DISTINCT msno) AS n_customers_with_eligible_payment,
              SUM(actual_amount_paid) AS sum_recorded_eligible_payments_ntd,
              MIN(transaction_date) AS min_payment_date,
              MAX(transaction_date) AS max_payment_date,
              SUM(CASE WHEN membership_expire_date_parse_failed
                         OR expire_before_transaction
                         OR expire_anomaly_flag THEN 1 ELSE 0 END)
                AS n_eligible_payments_with_expire_anomaly
            FROM main_intermediate.int_payment_events
            """
        ).df().to_dict(orient="records")[0]

        quarantine = con.execute(
            """
            SELECT
              COUNT(*) AS n_negative_amount_rows,
              COALESCE(SUM(actual_amount_paid), 0) AS sum_negative_amounts
            FROM main_intermediate.int_negative_amount_quarantine
            """
        ).df().to_dict(orient="records")[0]

        acquisition = con.execute(
            """
            SELECT
              COUNT(*) AS n_customers_with_first_eligible_payment,
              MIN(first_eligible_payment_date) AS min_acq,
              MAX(first_eligible_payment_date) AS max_acq,
              SUM(CASE WHEN first_payment_day_ambiguous THEN 1 ELSE 0 END)
                AS n_ambiguous_first_payment_day
            FROM main_intermediate.int_customer_acquisition
            """
        ).df().to_dict(orient="records")[0]

        population = con.execute(
            """
            SELECT
              COUNT(*) AS n_population_c,
              MIN(acquisition_date) AS min_acq,
              MAX(acquisition_date) AS max_acq,
              SUM(CASE WHEN first_payment_day_ambiguous THEN 1 ELSE 0 END)
                AS n_ambiguous_first_payment_day
            FROM main_marts.dim_customers
            """
        ).df().to_dict(orient="records")[0]

        exclusions = con.execute(
            f"""
            WITH first_pay AS (
              SELECT * FROM main_intermediate.int_customer_acquisition
            ),
            members AS (
              SELECT * FROM main_staging.stg_members
            ),
            obs AS (
              SELECT
                DATE '{obs_start}' AS obs_start,
                DATE '{obs_end}' AS obs_end
            ),
            joined AS (
              SELECT
                f.msno,
                f.first_eligible_payment_date,
                m.msno AS member_msno,
                m.registration_init_time,
                m.registration_init_time_parse_failed
              FROM first_pay f
              LEFT JOIN members m USING (msno)
            )
            SELECT
              COUNT(*) AS n_first_pay_customers,
              SUM(CASE WHEN member_msno IS NULL THEN 1 ELSE 0 END)
                AS n_missing_membership,
              SUM(CASE WHEN member_msno IS NOT NULL
                        AND registration_init_time_parse_failed THEN 1 ELSE 0 END)
                AS n_invalid_registration,
              SUM(CASE WHEN member_msno IS NOT NULL
                        AND NOT registration_init_time_parse_failed
                        AND (registration_init_time < (SELECT obs_start FROM obs)
                             OR registration_init_time > (SELECT obs_end FROM obs))
                       THEN 1 ELSE 0 END) AS n_registration_outside_coverage,
              SUM(CASE WHEN member_msno IS NOT NULL
                        AND NOT registration_init_time_parse_failed
                        AND registration_init_time >= (SELECT obs_start FROM obs)
                        AND registration_init_time <= (SELECT obs_end FROM obs)
                        AND first_eligible_payment_date < registration_init_time
                       THEN 1 ELSE 0 END) AS n_first_pay_before_registration,
              SUM(CASE WHEN member_msno IS NOT NULL
                        AND NOT registration_init_time_parse_failed
                        AND registration_init_time >= (SELECT obs_start FROM obs)
                        AND registration_init_time <= (SELECT obs_end FROM obs)
                        AND first_eligible_payment_date >= registration_init_time
                       THEN 1 ELSE 0 END) AS n_population_c
            FROM joined
            """
        ).df().to_dict(orient="records")[0]

        monthly = con.execute(
            """
            SELECT
              acquisition_month,
              COUNT(*) AS n_customers
            FROM main_marts.dim_customers
            GROUP BY 1
            ORDER BY 1
            """
        ).df()

        join_multiplicity = con.execute(
            """
            SELECT
              MAX(c) AS max_member_rows_per_msno,
              SUM(CASE WHEN c > 1 THEN 1 ELSE 0 END) AS n_msno_with_duplicate_members
            FROM (
              SELECT msno, COUNT(*) AS c
              FROM main_staging.stg_members
              GROUP BY 1
            )
            """
        ).df().to_dict(orient="records")[0]

    finally:
        con.close()

    targets = cfg.m0_reconciliation_targets
    monetary = {
        "sum_recorded_eligible_payments_ntd": payments["sum_recorded_eligible_payments_ntd"],
        "m0_sum_payment_candidate_after_within_file_dedupe": targets[
            "sum_payment_candidate_after_within_file_dedupe"
        ],
        "delta_vs_m0_within_file_dedupe": (
            float(payments["sum_recorded_eligible_payments_ntd"])
            - float(targets["sum_payment_candidate_after_within_file_dedupe"])
        ),
        "sum_payment_candidate_raw_staged": staging_totals[
            "sum_payment_candidate_raw_staged"
        ],
        "m0_sum_payment_candidate_raw": targets["sum_payment_candidate_raw"],
        "currency": "NTD",
        "terminology": "recorded eligible payments",
        "not_claimed_as": [
            "verified cash receipts",
            "recognized revenue",
            "profit",
        ],
    }

    population_delta = {
        "m1a_population_c": population["n_population_c"],
        "m0_population_c_provisional": targets["population_c_customers_m0_provisional"],
        "delta_m1a_minus_m0": int(population["n_population_c"])
        - int(targets["population_c_customers_m0_provisional"]),
        "explanation": targets["note"],
    }

    summary = {
        "generated_at_utc": _utc_now(),
        "wall_seconds": round(time.perf_counter() - t0, 3),
        "source_counts": source_counts.to_dict(orient="records"),
        "staging_totals": staging_totals,
        "members_summary": members_summary,
        "dedupe_by_source": dedupe_by_source.to_dict(orient="records"),
        "dedupe_totals": dedupe_totals,
        "cross_file_exact_overlap": {
            "n_exact_payload_overlap_v1_v2": int(cross_file),
            "m0_expected": targets["n_exact_payload_overlap_v1_v2"],
            "match": int(cross_file) == int(targets["n_exact_payload_overlap_v1_v2"]),
        },
        "same_day": same_day,
        "payments": payments,
        "negative_amount_quarantine": quarantine,
        "acquisition": acquisition,
        "population_c": population,
        "population_c_exclusions": exclusions,
        "population_c_vs_m0": population_delta,
        "monetary_reconciliation": monetary,
        "join_multiplicity": join_multiplicity,
        "contracts": cfg.contracts,
    }

    art = cfg.artifacts_dir
    _write_json(art / "reconciliation_summary.json", summary)
    _write_csv(art / "source_counts.csv", source_counts)
    _write_csv(art / "dedupe_by_source.csv", dedupe_by_source)
    _write_csv(art / "monthly_acquisition_population_c.csv", monthly)
    _write_json(art / "population_c_exclusions.json", exclusions)
    _write_json(art / "monetary_reconciliation.json", monetary)

    return summary
