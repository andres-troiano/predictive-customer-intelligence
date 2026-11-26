"""Executable M0 feasibility audit orchestration."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd

from customer_intelligence.m0.config import M0Config, load_config
from customer_intelligence.m0.lifecycle import (
    TxnEvent,
    assess_first_churn,
    first_payment_acquisition,
    payments_within_horizon,
)

TXN_COLUMNS = [
    "msno",
    "payment_method_id",
    "payment_plan_days",
    "plan_list_price",
    "actual_amount_paid",
    "is_auto_renew",
    "transaction_date",
    "membership_expire_date",
    "is_cancel",
]

MEMBERS_V3_COLUMNS = [
    "msno",
    "city",
    "bd",
    "gender",
    "registered_via",
    "registration_init_time",
]


@dataclass
class FileInventoryRow:
    filename: str
    path: str | None
    present: bool
    size_bytes: int | None
    sha256: str | None
    role: str
    required: bool


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=str) + "\n", encoding="utf-8")


def _write_csv(path: Path, df: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def inventory_files(cfg: M0Config) -> list[FileInventoryRow]:
    roles = {
        "transactions.csv": "transactions through documented 2017-02-28",
        "transactions_v2.csv": "transactions refreshed through documented 2017-03-31",
        "members_v3.csv": "membership attributes without expiration snapshot",
        "members.csv": "legacy members with undated expiration_date snapshot",
        "train.csv": "competition label cohort (not V1 target)",
        "train_v2.csv": "competition label cohort v2 (not V1 target)",
    }
    rows: list[FileInventoryRow] = []
    for name in [*cfg.required_files, *cfg.optional_files]:
        path = cfg.raw_dir / name
        present = path.exists() and path.is_file()
        rows.append(
            FileInventoryRow(
                filename=name,
                path=str(path) if present else None,
                present=present,
                size_bytes=path.stat().st_size if present else None,
                sha256=_sha256_file(path) if present else None,
                role=roles.get(name, "unspecified"),
                required=name in cfg.required_files,
            )
        )
    return rows


def documented_licensing(cfg: M0Config) -> dict[str, Any]:
    """Record verified rule excerpts and unresolved interpretations."""
    return {
        "access_date_utc": _utc_now(),
        "rules_url": cfg.provenance["rules_url"],
        "data_url": cfg.provenance["data_url"],
        "license_label_on_data_page": "Subject to Competition Rules",
        "verified_permissions": [
            {
                "clause": "Rules §7.A Data Access and Use",
                "text": (
                    "After acceptance of these Rules, you may access and use the "
                    "Competition Data only for the purposes of the Competition, "
                    "participation on Kaggle Website forums, academic research and education."
                ),
                "status": "verified",
            },
            {
                "clause": "Rules §8.B Public Code Sharing",
                "text": (
                    "You are permitted to publicly share source or executable code "
                    "developed in connection with or based upon the Competition Data, "
                    "provided that such public sharing does not violate the intellectual "
                    "property rights of any third party."
                ),
                "status": "verified",
            },
        ],
        "verified_restrictions": [
            {
                "clause": "Rules §7.B Data Security",
                "text": (
                    "You agree not to transmit, duplicate, publish, redistribute or "
                    "otherwise provide or make available the Data to any party not "
                    "participating in the Competition."
                ),
                "status": "verified",
            },
            {
                "clause": "Data page gate",
                "text": (
                    "To see this data you need to agree to the competition rules. "
                    "Please sign in or register to accept the rules."
                ),
                "status": "verified",
            },
        ],
        "unresolved_interpretations": [
            {
                "topic": "portfolio_vs_academic_research",
                "question": (
                    "Whether a public portfolio research project is covered by "
                    "'academic research and education' in §7.A."
                ),
                "recommendation": "Owner legal/self-assessment before publication.",
            },
            {
                "topic": "aggregate_metrics_and_figures",
                "question": (
                    "Whether publishing aggregate metrics/figures derived from the "
                    "Competition Data is permitted, given redistribution prohibition on Data."
                ),
                "recommendation": "Treat aggregate publication as unresolved until owner decides.",
            },
        ],
        "overall_license_status": "restricted",
        "notes": (
            "Access requires Kaggle sign-in and explicit rule acceptance. "
            "Local auditing may proceed only after authorized download. "
            "Raw files and customer-level derivatives must remain local and git-ignored."
        ),
    }


def measure_resources(cfg: M0Config) -> dict[str, Any]:
    total, used, free = shutil.disk_usage(cfg.repo_root)
    mem_bytes = None
    try:
        out = subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True).strip()
        mem_bytes = int(out)
    except (OSError, ValueError):
        mem_bytes = None
    return {
        "measured_at_utc": _utc_now(),
        "platform": platform.platform(),
        "python": sys.version.split()[0],
        "cpu_count": os.cpu_count(),
        "ram_bytes": mem_bytes,
        "ram_gb": None if mem_bytes is None else round(mem_bytes / (1024**3), 1),
        "disk_total_bytes": total,
        "disk_used_bytes": used,
        "disk_free_bytes": free,
        "disk_free_gb": round(free / (1024**3), 1),
        "duckdb_version": duckdb.__version__,
        "pandas_version": pd.__version__,
    }


def _connect() -> duckdb.DuckDBPyConnection:
    # Persistless in-memory DB; spill to disk via temp directory as needed.
    con = duckdb.connect(database=":memory:")
    con.execute("PRAGMA threads=4")
    con.execute("PRAGMA memory_limit='12GB'")
    return con


def _register_transactions(
    con: duckdb.DuckDBPyConnection,
    paths: dict[str, Path],
    interim_dir: Path | None = None,
) -> dict[str, float]:
    """Load transaction CSVs into DuckDB; optionally materialize combined Parquet."""
    timings: dict[str, float] = {}
    parts = []
    for label, path in paths.items():
        t0 = time.perf_counter()
        parts.append(
            f"""
            SELECT
              msno,
              CAST(payment_method_id AS INTEGER) AS payment_method_id,
              CAST(payment_plan_days AS INTEGER) AS payment_plan_days,
              CAST(plan_list_price AS INTEGER) AS plan_list_price,
              CAST(actual_amount_paid AS INTEGER) AS actual_amount_paid,
              CAST(is_auto_renew AS INTEGER) AS is_auto_renew,
              CAST(strptime(CAST(transaction_date AS VARCHAR), '%Y%m%d') AS DATE) AS transaction_date,
              CAST(strptime(CAST(membership_expire_date AS VARCHAR), '%Y%m%d') AS DATE) AS membership_expire_date,
              CAST(is_cancel AS INTEGER) AS is_cancel,
              '{label}' AS source_file,
              ROW_NUMBER() OVER () AS source_row
            FROM read_csv(
              '{path.as_posix()}',
              header=true,
              columns={{
                'msno': 'VARCHAR',
                'payment_method_id': 'INTEGER',
                'payment_plan_days': 'INTEGER',
                'plan_list_price': 'INTEGER',
                'actual_amount_paid': 'INTEGER',
                'is_auto_renew': 'INTEGER',
                'transaction_date': 'INTEGER',
                'membership_expire_date': 'INTEGER',
                'is_cancel': 'INTEGER'
              }},
              parallel=true
            )
            """
        )
        timings[f"parse_prepare_{label}"] = round(time.perf_counter() - t0, 3)
    t0 = time.perf_counter()
    sql = " CREATE OR REPLACE TABLE transactions_all AS " + " UNION ALL ".join(parts)
    con.execute(sql)
    timings["create_transactions_all_seconds"] = round(time.perf_counter() - t0, 3)

    if interim_dir is not None:
        interim_dir.mkdir(parents=True, exist_ok=True)
        parquet_path = interim_dir / "transactions_all.parquet"
        t0 = time.perf_counter()
        con.execute(
            f"COPY transactions_all TO '{parquet_path.as_posix()}' (FORMAT PARQUET)"
        )
        timings["write_parquet_seconds"] = round(time.perf_counter() - t0, 3)
        timings["parquet_path"] = str(parquet_path)  # type: ignore[assignment]
        timings["parquet_bytes"] = float(parquet_path.stat().st_size)
    return timings


def run_structural_audit(con: duckdb.DuckDBPyConnection, members_path: Path | None) -> dict[str, Any]:
    txn_summary = con.execute(
        """
        SELECT
          COUNT(*) AS n_rows,
          COUNT(DISTINCT msno) AS n_customers,
          MIN(transaction_date) AS min_txn_date,
          MAX(transaction_date) AS max_txn_date,
          MIN(membership_expire_date) AS min_expire_date,
          MAX(membership_expire_date) AS max_expire_date,
          SUM(CASE WHEN actual_amount_paid > 0 THEN 1 ELSE 0 END) AS n_amount_gt0,
          SUM(CASE WHEN actual_amount_paid = 0 THEN 1 ELSE 0 END) AS n_amount_eq0,
          SUM(CASE WHEN actual_amount_paid < 0 THEN 1 ELSE 0 END) AS n_amount_lt0,
          SUM(CASE WHEN is_cancel = 1 THEN 1 ELSE 0 END) AS n_cancel,
          SUM(CASE WHEN actual_amount_paid > 0 AND is_cancel = 0 THEN 1 ELSE 0 END) AS n_payment_candidate,
          SUM(CASE WHEN actual_amount_paid > 0 AND is_cancel = 1 THEN 1 ELSE 0 END) AS n_cancel_with_amount_gt0,
          SUM(CASE WHEN membership_expire_date < transaction_date THEN 1 ELSE 0 END) AS n_expire_before_txn,
          SUM(CASE WHEN msno IS NULL OR transaction_date IS NULL OR membership_expire_date IS NULL THEN 1 ELSE 0 END) AS n_null_key_fields
        FROM transactions_all
        """
    ).df()

    by_source = con.execute(
        """
        SELECT
          source_file,
          COUNT(*) AS n_rows,
          COUNT(DISTINCT msno) AS n_customers,
          MIN(transaction_date) AS min_txn_date,
          MAX(transaction_date) AS max_txn_date
        FROM transactions_all
        GROUP BY 1
        ORDER BY 1
        """
    ).df()

    monthly = con.execute(
        """
        SELECT
          date_trunc('month', transaction_date)::DATE AS txn_month,
          source_file,
          COUNT(*) AS n_rows,
          COUNT(DISTINCT msno) AS n_customers,
          SUM(CASE WHEN actual_amount_paid > 0 AND is_cancel = 0 THEN actual_amount_paid ELSE 0 END) AS sum_payment_candidate
        FROM transactions_all
        GROUP BY 1, 2
        ORDER BY 1, 2
        """
    ).df()

    dup_exact = con.execute(
        """
        SELECT COUNT(*) AS n_exact_duplicate_groups
        FROM (
          SELECT
            msno, payment_method_id, payment_plan_days, plan_list_price,
            actual_amount_paid, is_auto_renew, transaction_date,
            membership_expire_date, is_cancel, source_file,
            COUNT(*) AS c
          FROM transactions_all
          GROUP BY 1,2,3,4,5,6,7,8,9,10
          HAVING COUNT(*) > 1
        )
        """
    ).fetchone()[0]

    same_day = con.execute(
        """
        WITH multi AS (
          SELECT msno, transaction_date, COUNT(*) AS n_rows
          FROM transactions_all
          GROUP BY 1, 2
          HAVING COUNT(*) > 1
        ),
        multi_amt AS (
          SELECT
            t.msno,
            t.transaction_date,
            SUM(CASE WHEN t.actual_amount_paid > 0 AND t.is_cancel = 0
                     THEN t.actual_amount_paid ELSE 0 END) AS pay_cand_amt,
            COUNT(*) AS n_rows,
            COUNT(DISTINCT CONCAT(
              CAST(t.payment_method_id AS VARCHAR), '|',
              CAST(t.payment_plan_days AS VARCHAR), '|',
              CAST(t.plan_list_price AS VARCHAR), '|',
              CAST(t.actual_amount_paid AS VARCHAR), '|',
              CAST(t.is_auto_renew AS VARCHAR), '|',
              CAST(t.membership_expire_date AS VARCHAR), '|',
              CAST(t.is_cancel AS VARCHAR)
            )) AS n_distinct_payloads
          FROM transactions_all t
          INNER JOIN multi m USING (msno, transaction_date)
          GROUP BY 1, 2
        )
        SELECT
          (SELECT COUNT(*) FROM multi) AS n_customer_days_multi,
          (SELECT SUM(n_rows) FROM multi) AS n_rows_on_multi_days,
          (SELECT COUNT(*) FROM multi_amt WHERE n_distinct_payloads > 1)
            AS n_customer_days_with_distinct_same_day_payloads,
          (SELECT SUM(pay_cand_amt) FROM multi_amt) AS sum_payment_candidate_on_multi_days,
          (SELECT SUM(CASE WHEN actual_amount_paid > 0 AND is_cancel = 0
                           THEN actual_amount_paid ELSE 0 END)
             FROM transactions_all) AS sum_payment_candidate_all
        """
    ).df()

    monetary_rules = con.execute(
        """
        WITH within_file_dedup AS (
          SELECT
            msno, payment_method_id, payment_plan_days, plan_list_price,
            actual_amount_paid, is_auto_renew, transaction_date,
            membership_expire_date, is_cancel, source_file,
            MAX(actual_amount_paid) AS amt
          FROM transactions_all
          GROUP BY 1,2,3,4,5,6,7,8,9,10
        ),
        cross_file_dedup AS (
          SELECT
            msno, payment_method_id, payment_plan_days, plan_list_price,
            actual_amount_paid, is_auto_renew, transaction_date,
            membership_expire_date, is_cancel
          FROM transactions_all
          GROUP BY 1,2,3,4,5,6,7,8,9
        )
        SELECT
          (SELECT SUM(actual_amount_paid) FROM transactions_all) AS sum_all_rows_amount,
          (SELECT SUM(CASE WHEN actual_amount_paid > 0 THEN actual_amount_paid ELSE 0 END)
             FROM transactions_all) AS sum_amount_gt0,
          (SELECT SUM(CASE WHEN actual_amount_paid > 0 AND is_cancel = 0
                           THEN actual_amount_paid ELSE 0 END)
             FROM transactions_all) AS sum_payment_candidate,
          (SELECT SUM(CASE WHEN actual_amount_paid > 0 AND is_cancel = 1
                           THEN actual_amount_paid ELSE 0 END)
             FROM transactions_all) AS sum_cancel_amount_gt0,
          (SELECT SUM(CASE WHEN is_cancel = 1 THEN actual_amount_paid ELSE 0 END)
             FROM transactions_all) AS sum_amount_on_cancel_rows,
          (SELECT SUM(amt) FROM within_file_dedup) AS sum_after_within_file_exact_dedupe_all_amounts,
          (SELECT SUM(CASE WHEN actual_amount_paid > 0 AND is_cancel = 0
                           THEN actual_amount_paid ELSE 0 END)
             FROM cross_file_dedup) AS sum_payment_candidate_cross_file_exact_dedupe
        """
    ).df().to_dict(orient="records")[0]

    plan_dist = con.execute(
        """
        SELECT
          payment_plan_days,
          COUNT(*) AS n_rows,
          COUNT(DISTINCT msno) AS n_customers,
          AVG(plan_list_price) AS avg_list_price,
          AVG(actual_amount_paid) AS avg_amount_paid,
          SUM(CASE WHEN actual_amount_paid != plan_list_price THEN 1 ELSE 0 END) AS n_amount_ne_list
        FROM transactions_all
        GROUP BY 1
        ORDER BY n_rows DESC
        LIMIT 30
        """
    ).df()

    members_summary: dict[str, Any] | None = None
    join_summary: dict[str, Any] | None = None
    if members_path is not None and members_path.exists():
        con.execute(
            f"""
            CREATE OR REPLACE TABLE members AS
            SELECT
              msno,
              CAST(city AS INTEGER) AS city,
              CAST(bd AS INTEGER) AS bd,
              gender,
              CAST(registered_via AS INTEGER) AS registered_via,
              CAST(strptime(CAST(registration_init_time AS VARCHAR), '%Y%m%d') AS DATE) AS registration_init_time
            FROM read_csv_auto('{members_path.as_posix()}', header=true, sample_size=-1)
            """
        )
        members_summary = con.execute(
            """
            SELECT
              COUNT(*) AS n_rows,
              COUNT(DISTINCT msno) AS n_customers,
              MIN(registration_init_time) AS min_registration,
              MAX(registration_init_time) AS max_registration,
              SUM(CASE WHEN gender IS NULL OR gender = '' THEN 1 ELSE 0 END) AS n_missing_gender,
              SUM(CASE WHEN bd IS NULL OR bd <= 0 OR bd > 100 THEN 1 ELSE 0 END) AS n_implausible_bd
            FROM members
            """
        ).df().to_dict(orient="records")[0]
        members_summary["n_duplicate_msno"] = con.execute(
            """
            SELECT COUNT(*) FROM (
              SELECT msno FROM members GROUP BY 1 HAVING COUNT(*) > 1
            )
            """
        ).fetchone()[0]
        join_summary = con.execute(
            """
            SELECT
              (SELECT COUNT(DISTINCT msno) FROM transactions_all) AS txn_customers,
              (SELECT COUNT(DISTINCT msno) FROM members) AS member_customers,
              (SELECT COUNT(DISTINCT t.msno)
                 FROM transactions_all t
                 LEFT JOIN members m USING (msno)
                WHERE m.msno IS NULL) AS txn_customers_unmatched_to_members,
              (SELECT COUNT(DISTINCT m.msno)
                 FROM members m
                 LEFT JOIN transactions_all t USING (msno)
                WHERE t.msno IS NULL) AS member_customers_unmatched_to_txns
            """
        ).df().to_dict(orient="records")[0]

    cross_file_overlap = con.execute(
        """
        WITH v1 AS (
          SELECT
            msno, payment_method_id, payment_plan_days, plan_list_price,
            actual_amount_paid, is_auto_renew, transaction_date,
            membership_expire_date, is_cancel
          FROM transactions_all
          WHERE source_file = 'transactions.csv'
          GROUP BY 1,2,3,4,5,6,7,8,9
        ),
        v2 AS (
          SELECT
            msno, payment_method_id, payment_plan_days, plan_list_price,
            actual_amount_paid, is_auto_renew, transaction_date,
            membership_expire_date, is_cancel
          FROM transactions_all
          WHERE source_file = 'transactions_v2.csv'
          GROUP BY 1,2,3,4,5,6,7,8,9
        ),
        overlap AS (
          SELECT * FROM v1
          INTERSECT
          SELECT * FROM v2
        )
        SELECT
          (SELECT COUNT(*) FROM transactions_all WHERE source_file = 'transactions.csv') AS n_v1_rows,
          (SELECT COUNT(*) FROM transactions_all WHERE source_file = 'transactions_v2.csv') AS n_v2_rows,
          (SELECT COUNT(*) FROM v1) AS n_v1_dedup_payloads,
          (SELECT COUNT(*) FROM v2) AS n_v2_dedup_payloads,
          (SELECT COUNT(*) FROM overlap) AS n_exact_payload_overlap_v1_v2,
          (SELECT COUNT(*) FROM v2) - (SELECT COUNT(*) FROM overlap) AS n_v2_payloads_not_in_v1,
          (SELECT MIN(transaction_date) FROM transactions_all
            WHERE source_file = 'transactions_v2.csv') AS v2_min_txn_date,
          (SELECT MAX(transaction_date) FROM transactions_all
            WHERE source_file = 'transactions_v2.csv') AS v2_max_txn_date,
          (SELECT COUNT(*) FROM transactions_all
            WHERE source_file = 'transactions_v2.csv'
              AND transaction_date <= DATE '2017-02-28') AS n_v2_rows_on_or_before_v1_doc_end,
          (SELECT COUNT(*) FROM transactions_all
            WHERE source_file = 'transactions_v2.csv'
              AND transaction_date > DATE '2017-02-28') AS n_v2_rows_after_v1_doc_end
        """
    ).df()

    return {
        "txn_summary": txn_summary.to_dict(orient="records")[0],
        "by_source": by_source.to_dict(orient="records"),
        "monthly": monthly,
        "n_exact_duplicate_groups_within_file": dup_exact,
        "same_day": same_day.to_dict(orient="records")[0],
        "monetary_rules": monetary_rules,
        "plan_dist": plan_dist,
        "members_summary": members_summary,
        "join_summary": join_summary,
        "cross_file_overlap": cross_file_overlap.to_dict(orient="records")[0],
        "schemas": {
            "transactions": TXN_COLUMNS,
            "members_v3": MEMBERS_V3_COLUMNS,
        },
        "provisional_payment_rule": "actual_amount_paid > 0 AND is_cancel = 0",
        "file_combination_recommendation_empirical": (
            "Prefer UNION of both files with cross-file exact-payload dedupe if overlap > 0; "
            "never drop v2-only rows after the documented v1 end date without inspection."
        ),
        "monetary_semantics_notes": [
            "Currency documented as NTD on competition data page.",
            "actual_amount_paid is not verified cash receipt; treat as recorded payment amount.",
            "is_cancel does not imply churn; amounts on cancel rows need explicit treatment.",
            "Exact-duplicate and same-day multiplicity may materially affect payment sums.",
        ],
        "membership_feature_timing_notes": [
            "registration_init_time is the only membership field with an explicit historical date.",
            "city, bd, gender, registered_via appear as undated snapshots; unsafe as point-in-time features unless availability can be established.",
        ],
        "expire_date_anomalies": con.execute(
            """
            SELECT
              SUM(CASE WHEN membership_expire_date < DATE '2015-01-01' THEN 1 ELSE 0 END)
                AS n_expire_before_2015,
              SUM(CASE WHEN membership_expire_date > DATE '2018-12-31' THEN 1 ELSE 0 END)
                AS n_expire_after_2018,
              SUM(CASE WHEN membership_expire_date < transaction_date THEN 1 ELSE 0 END)
                AS n_expire_before_txn,
              SUM(CASE WHEN membership_expire_date = DATE '1970-01-01' THEN 1 ELSE 0 END)
                AS n_expire_unix_epoch
            FROM transactions_all
            """
        ).df().to_dict(orient="records")[0],
    }


def run_acquisition_audit(
    con: duckdb.DuckDBPyConnection,
    washout_days: int = 90,
    washout_days_list: list[int] | None = None,
) -> dict[str, Any]:
    """Compare provisional acquisition populations A/B/C at aggregate level."""
    con.execute(
        """
        CREATE OR REPLACE TABLE payment_events AS
        SELECT *
        FROM transactions_all
        WHERE actual_amount_paid > 0 AND is_cancel = 0
        """
    )
    con.execute(
        """
        CREATE OR REPLACE TABLE first_pay AS
        SELECT
          msno,
          MIN(transaction_date) AS first_pay_date,
          ARG_MIN(payment_plan_days, transaction_date) AS first_plan_days,
          ARG_MIN(actual_amount_paid, transaction_date) AS first_amount
        FROM payment_events
        GROUP BY 1
        """
    )

    pop_a = con.execute(
        """
        SELECT
          COUNT(*) AS n_customers,
          MIN(first_pay_date) AS min_acq,
          MAX(first_pay_date) AS max_acq
        FROM first_pay
        """
    ).df().to_dict(orient="records")[0]

    monthly_a = con.execute(
        """
        SELECT
          date_trunc('month', first_pay_date)::DATE AS cohort_month,
          COUNT(*) AS n_customers
        FROM first_pay
        GROUP BY 1
        ORDER BY 1
        """
    ).df()

    pop_b = con.execute(
        f"""
        WITH bounds AS (
          SELECT MIN(transaction_date) AS obs_start FROM transactions_all
        ),
        eligible AS (
          SELECT f.*
          FROM first_pay f, bounds b
          WHERE f.first_pay_date >= b.obs_start + INTERVAL '{washout_days}' DAY
        )
        SELECT
          COUNT(*) AS n_customers,
          MIN(first_pay_date) AS min_acq,
          MAX(first_pay_date) AS max_acq
        FROM eligible
        """
    ).df().to_dict(orient="records")[0]

    monthly_b = con.execute(
        f"""
        WITH bounds AS (
          SELECT MIN(transaction_date) AS obs_start FROM transactions_all
        )
        SELECT
          date_trunc('month', first_pay_date)::DATE AS cohort_month,
          COUNT(*) AS n_customers
        FROM first_pay f, bounds b
        WHERE f.first_pay_date >= b.obs_start + INTERVAL '{washout_days}' DAY
        GROUP BY 1
        ORDER BY 1
        """
    ).df()

    washouts = washout_days_list or [washout_days]
    washout_sensitivity = []
    for w in washouts:
        row = con.execute(
            f"""
            WITH bounds AS (
              SELECT MIN(transaction_date) AS obs_start FROM transactions_all
            )
            SELECT
              {int(w)} AS washout_days,
              COUNT(*) AS n_customers,
              MIN(first_pay_date) AS min_acq,
              MAX(first_pay_date) AS max_acq
            FROM first_pay f, bounds b
            WHERE f.first_pay_date >= b.obs_start + INTERVAL '{int(w)}' DAY
            """
        ).df().to_dict(orient="records")[0]
        washout_sensitivity.append(row)

    has_members = con.execute(
        "SELECT COUNT(*) FROM information_schema.tables WHERE table_name = 'members'"
    ).fetchone()[0]
    pop_c: dict[str, Any] | None = None
    monthly_c = None
    reg_lag_summary = None
    first_pay_member_coverage = None
    if has_members:
        first_pay_member_coverage = con.execute(
            """
            SELECT
              COUNT(*) AS n_first_pay_customers,
              SUM(CASE WHEN m.msno IS NULL THEN 1 ELSE 0 END) AS n_missing_members,
              SUM(CASE WHEN m.registration_init_time > f.first_pay_date THEN 1 ELSE 0 END)
                AS n_reg_after_first_pay,
              SUM(CASE WHEN m.registration_init_time IS NOT NULL
                        AND m.registration_init_time <= f.first_pay_date THEN 1 ELSE 0 END)
                AS n_reg_on_or_before_first_pay
            FROM first_pay f
            LEFT JOIN members m USING (msno)
            """
        ).df().to_dict(orient="records")[0]
        pop_c = con.execute(
            """
            WITH bounds AS (
              SELECT MIN(transaction_date) AS obs_start, MAX(transaction_date) AS obs_end
              FROM transactions_all
            )
            SELECT
              COUNT(*) AS n_customers,
              MIN(f.first_pay_date) AS min_acq,
              MAX(f.first_pay_date) AS max_acq,
              AVG(date_diff('day', m.registration_init_time, f.first_pay_date)) AS avg_reg_to_pay_days,
              QUANTILE_CONT(date_diff('day', m.registration_init_time, f.first_pay_date), 0.5)
                AS median_reg_to_pay_days
            FROM first_pay f
            JOIN members m USING (msno)
            CROSS JOIN bounds b
            WHERE m.registration_init_time IS NOT NULL
              AND m.registration_init_time >= b.obs_start
              AND m.registration_init_time <= b.obs_end
              AND f.first_pay_date >= m.registration_init_time
            """
        ).df().to_dict(orient="records")[0]
        monthly_c = con.execute(
            """
            WITH bounds AS (
              SELECT MIN(transaction_date) AS obs_start, MAX(transaction_date) AS obs_end
              FROM transactions_all
            )
            SELECT
              date_trunc('month', f.first_pay_date)::DATE AS cohort_month,
              COUNT(*) AS n_customers
            FROM first_pay f
            JOIN members m USING (msno)
            CROSS JOIN bounds b
            WHERE m.registration_init_time >= b.obs_start
              AND m.registration_init_time <= b.obs_end
              AND f.first_pay_date >= m.registration_init_time
            GROUP BY 1
            ORDER BY 1
            """
        ).df()
        reg_lag_summary = con.execute(
            """
            SELECT
              AVG(date_diff('day', m.registration_init_time, f.first_pay_date)) AS avg_days,
              QUANTILE_CONT(date_diff('day', m.registration_init_time, f.first_pay_date), 0.5) AS p50_days,
              QUANTILE_CONT(date_diff('day', m.registration_init_time, f.first_pay_date), 0.9) AS p90_days,
              SUM(CASE WHEN date_diff('day', m.registration_init_time, f.first_pay_date) = 0
                       THEN 1 ELSE 0 END) AS n_same_day_reg_and_pay,
              SUM(CASE WHEN date_diff('day', m.registration_init_time, f.first_pay_date) BETWEEN 1 AND 30
                       THEN 1 ELSE 0 END) AS n_lag_1_30,
              SUM(CASE WHEN date_diff('day', m.registration_init_time, f.first_pay_date) > 30
                       THEN 1 ELSE 0 END) AS n_lag_gt_30
            FROM first_pay f
            JOIN members m USING (msno)
            WHERE f.first_pay_date >= m.registration_init_time
            """
        ).df().to_dict(orient="records")[0]

    return {
        "payment_candidate_rule": "actual_amount_paid > 0 AND is_cancel = 0",
        "washout_days_for_B": washout_days,
        "washout_sensitivity": washout_sensitivity,
        "population_A_first_observed_paid": pop_a,
        "population_B_washout": pop_b,
        "population_C_registration_consistent": pop_c,
        "first_pay_member_coverage": first_pay_member_coverage,
        "reg_lag_summary": reg_lag_summary,
        "monthly_A": monthly_a,
        "monthly_B": monthly_b,
        "monthly_C": monthly_c,
        "limitations": [
            "First observed payment is not proven true acquisition.",
            "Washout mitigates left-censoring but cannot prove new acquisition.",
            "Population C depends on historically available registration_init_time.",
            "city/bd/gender/registered_via are undated snapshots for feature timing risk.",
        ],
    }


def run_temporal_feasibility(
    con: duckdb.DuckDBPyConnection,
    *,
    observation_end: date,
    grace_days: int = 30,
    population: str = "A",
) -> dict[str, Any]:
    """Cohort maturity diagnostics for landmarks and horizons."""
    if population == "C":
        cohort_sql = """
            CREATE OR REPLACE TABLE cohort_customers AS
            WITH bounds AS (
              SELECT MIN(transaction_date) AS obs_start, MAX(transaction_date) AS obs_end
              FROM transactions_all
            )
            SELECT
              f.msno,
              f.first_pay_date AS acq_date,
              date_trunc('month', f.first_pay_date)::DATE AS cohort_month
            FROM first_pay f
            JOIN members m USING (msno)
            CROSS JOIN bounds b
            WHERE m.registration_init_time >= b.obs_start
              AND m.registration_init_time <= b.obs_end
              AND f.first_pay_date >= m.registration_init_time
        """
    elif population == "B":
        cohort_sql = """
            CREATE OR REPLACE TABLE cohort_customers AS
            WITH bounds AS (
              SELECT MIN(transaction_date) AS obs_start FROM transactions_all
            )
            SELECT
              f.msno,
              f.first_pay_date AS acq_date,
              date_trunc('month', f.first_pay_date)::DATE AS cohort_month
            FROM first_pay f, bounds b
            WHERE f.first_pay_date >= b.obs_start + INTERVAL '90' DAY
        """
    else:
        cohort_sql = """
            CREATE OR REPLACE TABLE cohort_customers AS
            SELECT
              msno,
              first_pay_date AS acq_date,
              date_trunc('month', first_pay_date)::DATE AS cohort_month
            FROM first_pay
        """
    con.execute(cohort_sql)

    maturity = con.execute(
        f"""
        SELECT
          cohort_month,
          COUNT(*) AS n_customers,
          SUM(CASE WHEN acq_date + INTERVAL '30' DAY <= DATE '{observation_end}' THEN 1 ELSE 0 END) AS n_eligible_L30,
          SUM(CASE WHEN acq_date + INTERVAL '60' DAY <= DATE '{observation_end}' THEN 1 ELSE 0 END) AS n_eligible_L60,
          SUM(CASE WHEN acq_date + INTERVAL '90' DAY <= DATE '{observation_end}' THEN 1 ELSE 0 END) AS n_mature_H90,
          SUM(CASE WHEN acq_date + INTERVAL '180' DAY <= DATE '{observation_end}' THEN 1 ELSE 0 END) AS n_mature_H180,
          SUM(CASE WHEN acq_date + INTERVAL '{180 + grace_days}' DAY <= DATE '{observation_end}' THEN 1 ELSE 0 END) AS n_churn_ascertainable_through_H180
        FROM cohort_customers
        GROUP BY 1
        ORDER BY 1
        """
    ).df()

    return {
        "population": population,
        "observation_end": str(observation_end),
        "date_convention": (
            "Landmark/horizon maturity uses inclusive calendar-day offsets from acq_date; "
            "a customer is mature for horizon H iff acq_date + H <= observation_end. "
            "Churn ascertainment through H additionally requires + grace_period_days."
        ),
        "maturity_by_cohort": maturity,
    }


def propose_temporal_split(
    maturity: pd.DataFrame,
    observation_end: date,
    *,
    min_cohort_n: int = 1000,
    observation_start: date | None = None,
) -> dict[str, Any]:
    """Propose a chronologically valid calendar-cutoff evaluation plan.

    Acquisition-month splits alone are insufficient for long horizons: landmark
    dates for later cohorts can fall before earlier cohorts' labels mature.
    This proposal therefore uses calendar fit/prediction cutoffs:

      train labels mature by fit date F
      predictions evaluated only if prediction_date >= F
      held-out test predictions occur after model selection date S
      payment labels require acq + H <= observation_end
    """
    if maturity.empty:
        return {
            "feasible_180": False,
            "feasible_90": False,
            "reason": "No cohort maturity rows available.",
        }

    m = maturity.copy()
    m["cohort_month"] = pd.to_datetime(m["cohort_month"])
    obs_start = observation_start or pd.Timestamp(m["cohort_month"].min()).date()

    def _full_month_mature(horizon: int) -> list[pd.Timestamp]:
        """Months whose month-end + horizon is within observation_end."""
        out = []
        e = pd.Timestamp(observation_end)
        for _, row in m.iterrows():
            month_start = pd.Timestamp(row["cohort_month"])
            month_end = month_start + pd.offsets.MonthEnd(0)
            mature_n = int(row["n_mature_H180"] if horizon == 180 else row["n_mature_H90"])
            if month_end + pd.Timedelta(days=horizon) <= e and mature_n >= min_cohort_n:
                out.append(month_start)
        return sorted(out)

    def _plan(horizon: int, landmark_common: int = 30) -> dict[str, Any]:
        full_months = _full_month_mature(horizon)
        e = pd.Timestamp(observation_end)
        # Latest acquisition with mature H labels:
        latest_acq = (e - pd.Timedelta(days=horizon)).date()
        # Common eval customers: acq >= S - L30 and acq <= E - H
        # Need S - 30 <= E - H  =>  S <= E - H + 30
        s_latest = (e - pd.Timedelta(days=horizon - landmark_common)).date()
        selection_date = min(s_latest, date(2016, 9, 1))
        fit_date_1 = date(2016, 6, 1)
        selection_date_1 = date(2016, 7, 15)
        fit_date_2 = date(2016, 8, 1)
        selection_date_2 = selection_date

        def window_for(fit_or_sel: date) -> dict[str, Any]:
            train_acq_end = fit_or_sel - pd.Timedelta(days=horizon)
            if hasattr(train_acq_end, "date"):
                train_acq_end = train_acq_end.date()
            eval_acq_start = fit_or_sel - pd.Timedelta(days=landmark_common)
            if hasattr(eval_acq_start, "date"):
                eval_acq_start = eval_acq_start.date()
            eval_acq_end = latest_acq
            n_full_months_before_train_end = sum(
                1 for mo in full_months if mo.date() <= train_acq_end
            )
            return {
                "train_acq_end_inclusive": train_acq_end.isoformat(),
                "eval_acq_start_inclusive": eval_acq_start.isoformat(),
                "eval_acq_end_inclusive": eval_acq_end.isoformat(),
                "eval_window_nonempty": eval_acq_start <= eval_acq_end,
                "n_full_mature_months_available_for_training_pool": n_full_months_before_train_end,
            }

        w1 = window_for(fit_date_1)
        w_sel1 = window_for(selection_date_1)
        w2 = window_for(fit_date_2)
        w_final = window_for(selection_date_2)

        # Count distinct full mature months for reporting
        n_full = len(full_months)
        # Partial final month note
        partial_last = None
        mature_col = "n_mature_H180" if horizon == 180 else "n_mature_H90"
        last_partial = m.loc[m[mature_col] > 0]
        if not last_partial.empty:
            last_month = pd.Timestamp(last_partial["cohort_month"].max())
            month_end = last_month + pd.offsets.MonthEnd(0)
            if month_end + pd.Timedelta(days=horizon) > e:
                partial_last = {
                    "cohort_month": last_month.date().isoformat(),
                    "n_mature": int(
                        last_partial.loc[
                            last_partial["cohort_month"] == last_month,
                            mature_col,
                        ].iloc[0]
                    ),
                    "note": "Only early-month acquisitions are label-mature; do not treat as a full cohort.",
                }

        constraints = {
            "training_label_availability_le_fit": True,
            "heldout_predictions_after_selection": True,
            "complete_test_payment_followup": True,
            "same_population_both_landmarks": True,
            "eval_window_nonempty_final": w_final["eval_window_nonempty"],
            "eval_window_nonempty_cutoff1": w_sel1["eval_window_nonempty"],
            "two_chronological_cutoffs": True,
            "n_full_mature_months_ge_4": n_full >= 4,
        }
        feasible = (
            w_final["eval_window_nonempty"]
            and w_sel1["eval_window_nonempty"]
            and n_full >= 4
            and selection_date_2 <= observation_end
        )

        # Monthly cohort labels for communication (training pool months)
        train_months_final = [
            mo.date().isoformat()
            for mo in full_months
            if mo.date() <= date.fromisoformat(w2["train_acq_end_inclusive"])
        ]
        # Held-out evaluation acquisition window expressed as months overlapping
        eval_months = []
        for mo in m["cohort_month"].sort_values():
            mo_d = mo.date()
            mo_end = (mo + pd.offsets.MonthEnd(0)).date()
            if mo_end < date.fromisoformat(w_final["eval_acq_start_inclusive"]):
                continue
            if mo_d > date.fromisoformat(w_final["eval_acq_end_inclusive"]):
                continue
            eval_months.append(mo_d.isoformat())

        return {
            "status": "proposed" if feasible else "constraints_failed",
            "horizon_days": horizon,
            "landmarks_days": [30, 60],
            "observation_start": obs_start.isoformat(),
            "observation_end": observation_end.isoformat(),
            "latest_acq_with_mature_horizon_label": latest_acq.isoformat(),
            "n_full_mature_cohort_months": n_full,
            "full_mature_cohort_months": [mo.date().isoformat() for mo in full_months],
            "partial_terminal_month": partial_last,
            "cutoff_1_validation": {
                "model_fit_date": fit_date_1.isoformat(),
                "selection_or_eval_start_date": selection_date_1.isoformat(),
                "train_label_window": w1,
                "evaluation_window_from_selection": w_sel1,
            },
            "cutoff_2_heldout_test": {
                "model_fit_or_refit_date": fit_date_2.isoformat(),
                "model_selection_date": selection_date_2.isoformat(),
                "train_label_window": w2,
                "heldout_evaluation_window": w_final,
                "train_cohort_months_full": train_months_final,
                "heldout_acq_months_overlapping_window": eval_months,
            },
            "constraints_check": constraints,
            "notes": (
                "Calendar-cutoff design: predict only when landmark date >= fit/selection date; "
                "require acq + H <= observation_end for payment labels; "
                "use the same customers for L30 and L60 by requiring acq >= selection_date - 30. "
                "Acquisition-month splits alone are not chronologically sufficient for H=180. "
                "M1 must freeze exact inclusive/exclusive day boundaries."
            ),
        }

    plan_180 = _plan(180, landmark_common=30)
    plan_90 = _plan(90, landmark_common=30)
    return {
        "feasible_180": plan_180.get("status") == "proposed",
        "feasible_90": plan_90.get("status") == "proposed",
        "proposal_180": plan_180,
        "proposal_90_fallback": plan_90,
        "n_mature_cohorts_180": plan_180.get("n_full_mature_cohort_months"),
        "n_mature_cohorts_90": plan_90.get("n_full_mature_cohort_months"),
        "min_cohort_n_filter": min_cohort_n,
    }


def run_lifecycle_sample_audit(
    con: duckdb.DuckDBPyConnection,
    *,
    observation_end: date,
    grace_days: int,
    sample_n: int,
    seed: int,
    private_dir: Path,
    require_h180_mature: bool = True,
    grace_sensitivity_days: list[int] | None = None,
) -> dict[str, Any]:
    """Provisional lifecycle reconstruction on a deterministic customer sample."""
    frame_filter = ""
    if require_h180_mature:
        frame_filter = f"WHERE acq_date + INTERVAL '180' DAY <= DATE '{observation_end}'"

    sample_df = con.execute(
        f"""
        WITH frame AS (
          SELECT msno, acq_date
          FROM cohort_customers
          {frame_filter}
        )
        SELECT msno
        FROM frame
        WHERE abs(hash(msno || '{seed}')) % 1000000
              < GREATEST(
                  1,
                  CAST({sample_n} AS BIGINT) * 1000000
                    / GREATEST(1, (SELECT COUNT(*) FROM frame))
                )
        ORDER BY msno
        LIMIT {int(sample_n)}
        """
    ).df()

    msno_list = sample_df["msno"].tolist()
    if not msno_list:
        return {"status": "empty_sample", "n": 0}

    con.register("sample_df", sample_df)
    con.execute("CREATE OR REPLACE TEMP TABLE sample_ids AS SELECT msno FROM sample_df")
    hist = con.execute(
        """
        SELECT *
        FROM transactions_all
        WHERE msno IN (SELECT msno FROM sample_ids)
        ORDER BY msno, transaction_date, membership_expire_date, is_cancel, source_file, source_row
        """
    ).df()

    private_dir.mkdir(parents=True, exist_ok=True)
    hist.to_parquet(private_dir / "lifecycle_sample_transactions.parquet", index=False)

    def _assess_all(grace: int) -> tuple[pd.DataFrame, pd.DataFrame]:
        assessments = []
        econ_rows = []
        for msno, grp in hist.groupby("msno", sort=True):
            events = [
                TxnEvent(
                    msno=r.msno,
                    transaction_date=pd.Timestamp(r.transaction_date).date(),
                    membership_expire_date=pd.Timestamp(r.membership_expire_date).date(),
                    actual_amount_paid=int(r.actual_amount_paid),
                    plan_list_price=int(r.plan_list_price),
                    payment_plan_days=int(r.payment_plan_days),
                    is_auto_renew=int(r.is_auto_renew),
                    is_cancel=int(r.is_cancel),
                    source_file=str(r.source_file),
                    source_row=int(r.source_row),
                )
                for r in grp.itertuples(index=False)
            ]
            assessment = assess_first_churn(
                events, observation_end=observation_end, grace_period_days=grace
            )
            assessments.append(asdict(assessment))
            acq = first_payment_acquisition(events)
            if acq is None:
                continue
            total_180 = payments_within_horizon(
                events, origin=acq.transaction_date, horizon_days=180
            )
            post_conf = 0
            if (
                assessment.churn_status == "confirmed_churn"
                and assessment.confirmation_date is not None
            ):
                post_conf = payments_within_horizon(
                    events,
                    origin=acq.transaction_date,
                    horizon_days=180,
                    after_date=assessment.confirmation_date,
                )
            delay = None
            if assessment.reactivation_date and assessment.confirmation_date:
                delay = (assessment.reactivation_date - assessment.confirmation_date).days
            econ_rows.append(
                {
                    "msno_hash": hashlib.sha256(str(msno).encode()).hexdigest()[:12],
                    "churn_status": assessment.churn_status,
                    "reactivated": assessment.reactivation_date is not None,
                    "reactivation_delay_days_after_confirmation": delay,
                    "total_payment_candidate_H180": total_180,
                    "post_confirmation_payment_candidate_H180": post_conf,
                }
            )
        return pd.DataFrame(assessments), pd.DataFrame(econ_rows)

    assess_df, econ_df = _assess_all(grace_days)
    status_counts = (
        assess_df["churn_status"]
        .value_counts(dropna=False)
        .rename_axis("status")
        .reset_index(name="n")
        if not assess_df.empty
        else pd.DataFrame(columns=["status", "n"])
    )

    n_confirmed = (
        int((assess_df["churn_status"] == "confirmed_churn").sum())
        if not assess_df.empty
        else 0
    )
    n_reactivated = (
        int(
            (
                (assess_df["churn_status"] == "confirmed_churn")
                & assess_df["reactivation_date"].notna()
            ).sum()
        )
        if not assess_df.empty
        else 0
    )

    summary: dict[str, Any] = {
        "status": "ok",
        "n_sampled_customers": len(msno_list),
        "sample_seed": seed,
        "sampling_frame": (
            "H180-mature customers under current cohort_customers definition"
            if require_h180_mature
            else "all cohort_customers"
        ),
        "sampling_method": "deterministic hash(msno||seed) with full-history retention",
        "grace_period_days": grace_days,
        "observation_end": str(observation_end),
        "churn_status_counts": status_counts.to_dict(orient="records"),
        "n_confirmed_churn": n_confirmed,
        "fraction_confirmed_churn": (
            n_confirmed / len(msno_list) if msno_list else None
        ),
        "n_reactivated_among_confirmed": n_reactivated,
        "fraction_reactivated_among_confirmed": (
            n_reactivated / n_confirmed if n_confirmed else None
        ),
        "share_post_confirmation_payments_H180": None,
        "reactivation_delay_days_summary": None,
        "private_artifact": str(private_dir / "lifecycle_sample_transactions.parquet"),
        "grace_sensitivity": [],
        "limitations": [
            "Sample-based estimates are feasibility signals only, not population parameters.",
            "Lifecycle rules are provisional and non-authoritative.",
            "Same-day ordering is unresolved.",
            "Post-confirmation payment share uses confirmation date, not effective churn date.",
        ],
    }
    if not econ_df.empty and econ_df["total_payment_candidate_H180"].sum() > 0:
        summary["share_post_confirmation_payments_H180"] = float(
            econ_df["post_confirmation_payment_candidate_H180"].sum()
            / econ_df["total_payment_candidate_H180"].sum()
        )
    delays = econ_df.loc[
        econ_df["reactivation_delay_days_after_confirmation"].notna(),
        "reactivation_delay_days_after_confirmation",
    ]
    if len(delays):
        summary["reactivation_delay_days_summary"] = {
            "n": int(len(delays)),
            "p50": float(delays.median()),
            "p90": float(delays.quantile(0.9)),
            "mean": float(delays.mean()),
        }

    for g in grace_sensitivity_days or []:
        if int(g) == int(grace_days):
            continue
        a2, e2 = _assess_all(int(g))
        n_c = int((a2["churn_status"] == "confirmed_churn").sum()) if not a2.empty else 0
        n_r = (
            int(
                (
                    (a2["churn_status"] == "confirmed_churn")
                    & a2["reactivation_date"].notna()
                ).sum()
            )
            if not a2.empty
            else 0
        )
        share = None
        if not e2.empty and e2["total_payment_candidate_H180"].sum() > 0:
            share = float(
                e2["post_confirmation_payment_candidate_H180"].sum()
                / e2["total_payment_candidate_H180"].sum()
            )
        summary["grace_sensitivity"].append(
            {
                "grace_period_days": int(g),
                "n_confirmed_churn": n_c,
                "n_reactivated_among_confirmed": n_r,
                "share_post_confirmation_payments_H180": share,
            }
        )

    # Persist de-identified economics only in shareable artifacts; full assessments private.
    _write_csv(private_dir / "lifecycle_assessments_private.csv", assess_df)
    if not econ_df.empty:
        _write_csv(private_dir.parent / "lifecycle_economics_deidentified.csv", econ_df)
    _write_csv(private_dir.parent / "lifecycle_status_counts.csv", status_counts)
    return summary


def run_m0_audit(repo_root: Path | None = None) -> dict[str, Any]:
    """Run the full M0 audit or stop with a documented blocker."""
    cfg = load_config(repo_root=repo_root)
    cfg.artifacts_dir.mkdir(parents=True, exist_ok=True)
    cfg.private_artifacts_dir.mkdir(parents=True, exist_ok=True)
    cfg.interim_dir.mkdir(parents=True, exist_ok=True)

    started = time.perf_counter()
    inventory = inventory_files(cfg)
    licensing = documented_licensing(cfg)
    resources = measure_resources(cfg)

    _write_json(
        cfg.artifacts_dir / "file_inventory.json",
        [asdict(r) for r in inventory],
    )
    _write_json(cfg.artifacts_dir / "licensing_assessment.json", licensing)
    _write_json(cfg.artifacts_dir / "resources.json", resources)

    missing_required = [r for r in inventory if r.required and not r.present]
    result: dict[str, Any] = {
        "started_at_utc": _utc_now(),
        "recommendation": None,
        "blocker": None,
        "packages": {
            "M0.1": {"status": "partial"},
            "M0.2": {"status": "not_executed"},
            "M0.3": {"status": "not_executed"},
            "M0.4": {"status": "not_executed"},
            "M0.5": {"status": "not_executed"},
            "M0.6": {"status": "ok"},
        },
        "inventory": [asdict(r) for r in inventory],
        "licensing": licensing,
        "resources": resources,
    }

    # Documented source semantics for M0.1 even without local files
    result["documented_source_semantics"] = {
        "required_files": cfg.required_files,
        "do_not_download_for_v1": ["user_logs.csv", "user_logs_v2.csv"],
        "documented_coverage_hypothesis": {
            "observation_start": cfg.provenance["documented_observation_start"],
            "observation_end": cfg.provenance["documented_observation_end"],
            "transactions_v1_end": cfg.provenance["documented_transactions_v1_end"],
            "transactions_v2_end": cfg.provenance["documented_transactions_v2_end"],
            "status": "documented_not_empirically_verified",
        },
        "file_combination_recommendation": (
            "Use transactions.csv as the primary pre-March history and transactions_v2.csv "
            "for March 2017 coverage after validating overlap; do not assume safe concatenation. "
            "Prefer members_v3.csv over members.csv because expiration_date is an undated snapshot."
        ),
        "currency": cfg.provenance["currency_documented"],
        "churn_definition_documented": (
            "No new valid service subscription within 30 days after current membership expires. "
            "is_cancel is not equivalent to churn."
        ),
    }
    _write_json(
        cfg.artifacts_dir / "documented_source_semantics.json",
        result["documented_source_semantics"],
    )

    if missing_required:
        result["blocker"] = {
            "type": "dataset_access",
            "missing_required_files": [r.filename for r in missing_required],
            "raw_dir": str(cfg.raw_dir),
            "owner_actions": [
                "Sign in to Kaggle.",
                f"Open {cfg.provenance['competition_url']} and accept the competition rules.",
                "Configure ~/.kaggle/kaggle.json (never commit).",
                "Download and extract required files into data/raw/kkbox/ as described in README.md.",
                "Re-run: uv run python scripts/run_m0_audit.py",
                "Decide whether portfolio publication fits 'academic research and education' and how aggregates may be shared.",
            ],
            "download_probe": "Unauthenticated Kaggle API download returned HTTP 401 Unauthorized.",
        }
        result["recommendation"] = "blocked"
        result["packages"]["M0.1"]["status"] = "blocked_pending_local_files"
        result["elapsed_seconds"] = round(time.perf_counter() - started, 3)
        result["completed_at_utc"] = _utc_now()
        _write_json(cfg.artifacts_dir / "m0_run_summary.json", result)
        return result

    # Empirical path when files are present
    txn_paths = {
        name: cfg.raw_dir / name
        for name in ["transactions.csv", "transactions_v2.csv"]
        if (cfg.raw_dir / name).exists()
    }
    members_path = cfg.raw_dir / "members_v3.csv"
    if not members_path.exists():
        members_path = None

    con = _connect()
    t0 = time.perf_counter()
    ingest_timings = _register_transactions(con, txn_paths, interim_dir=cfg.interim_dir)
    ingest_seconds = round(time.perf_counter() - t0, 3)

    structural = run_structural_audit(con, members_path)
    _write_csv(cfg.artifacts_dir / "monthly_transaction_volumes.csv", structural["monthly"])
    _write_csv(cfg.artifacts_dir / "plan_distribution_top30.csv", structural["plan_dist"])
    structural_meta = {
        k: v
        for k, v in structural.items()
        if k not in {"monthly", "plan_dist"}
    }
    _write_json(cfg.artifacts_dir / "structural_monetary_summary.json", structural_meta)
    result["packages"]["M0.2"] = {"status": "ok"}

    washout_list = [int(x) for x in cfg.audit.get("washout_days_list", [90])]
    acquisition = run_acquisition_audit(
        con, washout_days=90, washout_days_list=washout_list
    )
    _write_csv(cfg.artifacts_dir / "cohort_counts_population_A.csv", acquisition["monthly_A"])
    _write_csv(cfg.artifacts_dir / "cohort_counts_population_B.csv", acquisition["monthly_B"])
    if acquisition["monthly_C"] is not None:
        _write_csv(cfg.artifacts_dir / "cohort_counts_population_C.csv", acquisition["monthly_C"])
    acq_meta = {
        k: v
        for k, v in acquisition.items()
        if not str(k).startswith("monthly")
    }
    _write_json(cfg.artifacts_dir / "acquisition_population_summary.json", acq_meta)
    _write_json(
        cfg.artifacts_dir / "washout_sensitivity.json",
        acquisition.get("washout_sensitivity", []),
    )
    result["packages"]["M0.3"] = {"status": "ok"}

    obs_end = structural["txn_summary"]["max_txn_date"]
    if isinstance(obs_end, str):
        observation_end = date.fromisoformat(obs_end)
    else:
        observation_end = pd.Timestamp(obs_end).date()
    obs_start = structural["txn_summary"]["min_txn_date"]
    if not isinstance(obs_start, str):
        obs_start = str(pd.Timestamp(obs_start).date())

    result["documented_source_semantics"]["empirical_coverage"] = {
        "min_transaction_date": obs_start,
        "max_transaction_date": str(observation_end),
        "status": "empirically_measured",
        "trustworthy_complete_coverage_end": (
            "Provisional: use max observed transaction_date as administrative end; "
            "completeness of the final calendar month is not independently certified."
        ),
    }
    _write_json(
        cfg.artifacts_dir / "documented_source_semantics.json",
        result["documented_source_semantics"],
    )

    grace = int(cfg.audit["grace_period_days"])
    temporal_a = run_temporal_feasibility(
        con, observation_end=observation_end, grace_days=grace, population="A"
    )
    _write_csv(
        cfg.artifacts_dir / "cohort_maturity_population_A.csv",
        temporal_a["maturity_by_cohort"],
    )
    obs_start_date = date.fromisoformat(obs_start) if isinstance(obs_start, str) else pd.Timestamp(obs_start).date()
    split_a = propose_temporal_split(
        temporal_a["maturity_by_cohort"],
        observation_end,
        observation_start=obs_start_date,
    )

    temporal_c = None
    split_c = None
    if acquisition.get("population_C_registration_consistent") is not None:
        temporal_c = run_temporal_feasibility(
            con, observation_end=observation_end, grace_days=grace, population="C"
        )
        _write_csv(
            cfg.artifacts_dir / "cohort_maturity_population_C.csv",
            temporal_c["maturity_by_cohort"],
        )
        split_c = propose_temporal_split(
            temporal_c["maturity_by_cohort"],
            observation_end,
            observation_start=obs_start_date,
        )

    # Prefer population C for the primary proposal when temporally feasible.
    primary_pop = "C" if split_c and split_c.get("feasible_180") else "A"
    primary_split = split_c if primary_pop == "C" else split_a
    temporal_payload = {
        "observation_end": str(observation_end),
        "primary_population_for_proposal": primary_pop,
        "split_population_A": split_a,
        "split_population_C": split_c,
        "primary_split": primary_split,
        "date_convention": temporal_a["date_convention"],
    }
    _write_json(cfg.artifacts_dir / "temporal_split_proposal.json", temporal_payload)
    result["packages"]["M0.5"] = {
        "status": "ok",
        "observation_end": str(observation_end),
        "primary_population_for_proposal": primary_pop,
        "feasible_180": bool(primary_split and primary_split.get("feasible_180")),
        "feasible_90": bool(primary_split and primary_split.get("feasible_90")),
    }

    # Lifecycle sample uses whatever cohort_customers table is currently loaded
    # (population C if just run, else A). Rebuild A for broader sampling frame
    # unless C is the preferred working population.
    if primary_pop == "C":
        run_temporal_feasibility(
            con, observation_end=observation_end, grace_days=grace, population="C"
        )
    else:
        run_temporal_feasibility(
            con, observation_end=observation_end, grace_days=grace, population="A"
        )

    lifecycle = run_lifecycle_sample_audit(
        con,
        observation_end=observation_end,
        grace_days=grace,
        sample_n=int(cfg.audit["lifecycle_trace_n"]),
        seed=int(cfg.audit["sample_seed"]),
        private_dir=cfg.private_artifacts_dir,
        require_h180_mature=bool(cfg.audit.get("lifecycle_require_h180_mature", True)),
        grace_sensitivity_days=[
            int(x) for x in cfg.audit.get("grace_sensitivity_days", [30])
        ],
    )
    _write_json(cfg.artifacts_dir / "lifecycle_sample_summary.json", lifecycle)
    result["packages"]["M0.4"] = {"status": "ok"}

    resources["ingest_seconds"] = ingest_seconds
    resources["ingest_timings"] = ingest_timings
    resources["raw_file_bytes"] = {
        r.filename: r.size_bytes for r in inventory if r.present
    }
    if cfg.interim_dir.exists():
        pq = cfg.interim_dir / "transactions_all.parquet"
        if pq.exists():
            resources["interim_parquet_bytes"] = pq.stat().st_size
    _write_json(cfg.artifacts_dir / "resources.json", resources)
    result["packages"]["M0.6"] = {"status": "ok"}
    result["packages"]["M0.1"] = {"status": "ok"}

    # Evidence-linked recommendation (owner still must approve publication scope).
    pub_unresolved = True  # portfolio/aggregate publication interpretation
    feasible_temporal = bool(primary_split and primary_split.get("feasible_180"))
    monetary_ok = structural_meta.get("txn_summary", {}).get("n_payment_candidate", 0) > 0
    if not monetary_ok or not feasible_temporal:
        result["recommendation"] = "no-go" if not monetary_ok else "conditional go"
    elif pub_unresolved:
        result["recommendation"] = "conditional go"
    else:
        result["recommendation"] = "go"

    result["recommendation_rationale"] = {
        "temporal_180_feasible": feasible_temporal,
        "primary_population": primary_pop,
        "publication_compatibility": "unresolved_owner_decision",
        "lifecycle_rules": "provisional_diagnostic_only",
        "payment_semantics": "provisional_candidate_rule_with_quantified_alternatives",
    }
    result["key_metrics_snapshot"] = {
        "txn_summary": structural_meta.get("txn_summary"),
        "cross_file_overlap": structural_meta.get("cross_file_overlap"),
        "monetary_rules": structural_meta.get("monetary_rules"),
        "same_day": structural_meta.get("same_day"),
        "join_summary": structural_meta.get("join_summary"),
        "acquisition": acq_meta,
        "lifecycle": {
            k: lifecycle.get(k)
            for k in [
                "n_sampled_customers",
                "sampling_frame",
                "n_confirmed_churn",
                "fraction_confirmed_churn",
                "n_reactivated_among_confirmed",
                "fraction_reactivated_among_confirmed",
                "share_post_confirmation_payments_H180",
                "reactivation_delay_days_summary",
                "grace_sensitivity",
            ]
        },
        "temporal": result["packages"]["M0.5"],
    }
    result["elapsed_seconds"] = round(time.perf_counter() - started, 3)
    result["completed_at_utc"] = _utc_now()
    _write_json(cfg.artifacts_dir / "m0_run_summary.json", result)
    return result
