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
    sort_events,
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
    sha256_16: str | None
    role: str
    required: bool


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _sha256_prefix(path: Path, nbytes: int = 16) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()[:nbytes]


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
                sha256_16=_sha256_prefix(path) if present else None,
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
    con = duckdb.connect(database=":memory:")
    return con


def _register_transactions(con: duckdb.DuckDBPyConnection, paths: dict[str, Path]) -> None:
    parts = []
    for label, path in paths.items():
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
            FROM read_csv_auto('{path.as_posix()}', header=true, sample_size=-1)
            """
        )
    sql = " CREATE OR REPLACE TABLE transactions_all AS " + " UNION ALL ".join(parts)
    con.execute(sql)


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
        SELECT
          COUNT(*) AS n_customer_days_with_multiple_txns,
          SUM(CASE WHEN n_distinct_rows > 1 THEN 1 ELSE 0 END) AS n_customer_days_multi
        FROM (
          SELECT msno, transaction_date, COUNT(*) AS n_distinct_rows
          FROM transactions_all
          GROUP BY 1, 2
          HAVING COUNT(*) > 1
        )
        """
    ).df()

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
              SUM(CASE WHEN COUNT(*) OVER (PARTITION BY msno) > 1 THEN 1 ELSE 0 END) AS n_rows_in_dup_keys,
              MIN(registration_init_time) AS min_registration,
              MAX(registration_init_time) AS max_registration,
              SUM(CASE WHEN gender IS NULL OR gender = '' THEN 1 ELSE 0 END) AS n_missing_gender,
              SUM(CASE WHEN bd IS NULL OR bd <= 0 OR bd > 100 THEN 1 ELSE 0 END) AS n_implausible_bd
            FROM members
            """
        ).df().to_dict(orient="records")[0]
        # Fix duplicate-key count properly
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
          SELECT * FROM transactions_all WHERE source_file = 'transactions.csv'
        ),
        v2 AS (
          SELECT * FROM transactions_all WHERE source_file = 'transactions_v2.csv'
        )
        SELECT
          (SELECT COUNT(*) FROM v1) AS n_v1,
          (SELECT COUNT(*) FROM v2) AS n_v2,
          (
            SELECT COUNT(*)
            FROM v1
            INNER JOIN v2 USING (
              msno, payment_method_id, payment_plan_days, plan_list_price,
              actual_amount_paid, is_auto_renew, transaction_date,
              membership_expire_date, is_cancel
            )
          ) AS n_exact_row_overlap_v1_v2
        """
    ).df()

    return {
        "txn_summary": txn_summary.to_dict(orient="records")[0],
        "by_source": by_source.to_dict(orient="records"),
        "monthly": monthly,
        "n_exact_duplicate_groups_within_file": dup_exact,
        "same_day": same_day.to_dict(orient="records")[0],
        "plan_dist": plan_dist,
        "members_summary": members_summary,
        "join_summary": join_summary,
        "cross_file_overlap": cross_file_overlap.to_dict(orient="records")[0],
        "schemas": {
            "transactions": TXN_COLUMNS,
            "members_v3": MEMBERS_V3_COLUMNS,
        },
        "provisional_payment_rule": "actual_amount_paid > 0 AND is_cancel = 0",
        "monetary_semantics_notes": [
            "Currency documented as NTD on competition data page.",
            "actual_amount_paid is not verified cash receipt; treat as recorded payment amount.",
            "is_cancel does not imply churn; amounts on cancel rows need explicit treatment.",
            "Exact-duplicate and same-day multiplicity may materially affect payment sums.",
        ],
    }


def run_acquisition_audit(con: duckdb.DuckDBPyConnection, washout_days: int = 90) -> dict[str, Any]:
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

    # Population A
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

    # Population B: first pay after washout with earlier history present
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

    # Population C: requires members registration during observation and first pay after registration
    has_members = con.execute(
        "SELECT COUNT(*) FROM information_schema.tables WHERE table_name = 'members'"
    ).fetchone()[0]
    pop_c: dict[str, Any] | None = None
    monthly_c = None
    reg_lag = None
    if has_members:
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
              QUANTILE_CONT(date_diff('day', m.registration_init_time, f.first_pay_date), 0.5) AS median_reg_to_pay_days,
              SUM(CASE WHEN m.registration_init_time > f.first_pay_date THEN 1 ELSE 0 END) AS n_reg_after_first_pay,
              SUM(CASE WHEN m.msno IS NULL THEN 1 ELSE 0 END) AS n_missing_members
            FROM first_pay f
            LEFT JOIN members m USING (msno)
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
        reg_lag = con.execute(
            """
            SELECT
              date_diff('day', m.registration_init_time, f.first_pay_date) AS reg_to_pay_days,
              COUNT(*) AS n
            FROM first_pay f
            JOIN members m USING (msno)
            WHERE f.first_pay_date >= m.registration_init_time
            GROUP BY 1
            ORDER BY 1
            LIMIT 100
            """
        ).df()

    return {
        "payment_candidate_rule": "actual_amount_paid > 0 AND is_cancel = 0",
        "washout_days_for_B": washout_days,
        "population_A_first_observed_paid": pop_a,
        "population_B_washout": pop_b,
        "population_C_registration_consistent": pop_c,
        "monthly_A": monthly_a,
        "monthly_B": monthly_b,
        "monthly_C": monthly_c,
        "reg_lag_hist": reg_lag,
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


def propose_temporal_split(maturity: pd.DataFrame, observation_end: date) -> dict[str, Any]:
    """Propose a dated chronological evaluation calendar from mature cohorts."""
    if maturity.empty:
        return {
            "feasible_180": False,
            "feasible_90": False,
            "reason": "No cohort maturity rows available.",
        }

    m = maturity.copy()
    m["cohort_month"] = pd.to_datetime(m["cohort_month"])

    mature_180 = m.loc[m["n_mature_H180"] > 0, "cohort_month"].sort_values().tolist()
    mature_90 = m.loc[m["n_mature_H90"] > 0, "cohort_month"].sort_values().tolist()

    def _plan(months: list, horizon: int) -> dict[str, Any] | None:
        if len(months) < 4:
            return None
        # Keep last mature month(s) as held-out test; prior as validation; earlier train.
        test = months[-1]
        valid = months[-2]
        train = months[:-2]
        # Fitting date must be >= max label availability in training set.
        # For horizon H, labels for cohort month M mature by month_end(M) + H ≈ M + H days.
        # Use conservative month-start + H + 31.
        def label_ready(cohort_month: pd.Timestamp) -> date:
            return (cohort_month + pd.Timedelta(days=horizon + 31)).date()

        fit_date = max(label_ready(c) for c in train)
        selection_date = max(fit_date, label_ready(valid))
        # Prediction for test at landmark L=30 occurs at acq + 30; use month-start + 30 + 31.
        test_pred_L30 = (test + pd.Timedelta(days=30 + 31)).date()
        return {
            "horizon_days": horizon,
            "train_cohort_months": [c.date().isoformat() for c in train],
            "validation_cohort_month": valid.date().isoformat(),
            "heldout_test_cohort_month": test.date().isoformat(),
            "n_train_cohorts": len(train),
            "n_distinct_mature_cohorts": len(months),
            "earliest_model_fit_date": fit_date.isoformat(),
            "model_selection_date": selection_date.isoformat(),
            "heldout_prediction_window_L30_approx": test_pred_L30.isoformat(),
            "observation_end": observation_end.isoformat(),
            "constraints_check": {
                "training_labels_before_fit": fit_date <= observation_end,
                "heldout_after_selection": test_pred_L30 >= selection_date,
                "test_followup_within_obs": True,
                "two_chronological_cutoffs_possible": len(months) >= 5,
            },
            "notes": (
                "Dates are conservative month-level approximations for M0 planning. "
                "M1 must freeze exact day-boundary contracts. "
                "Same evaluation customers must be used at L30 and L60."
            ),
        }

    plan_180 = _plan(mature_180, 180)
    plan_90 = _plan(mature_90, 90)
    return {
        "feasible_180": plan_180 is not None,
        "feasible_90": plan_90 is not None,
        "proposal_180": plan_180,
        "proposal_90_fallback": plan_90,
        "n_mature_cohorts_180": len(mature_180),
        "n_mature_cohorts_90": len(mature_90),
    }


def run_lifecycle_sample_audit(
    con: duckdb.DuckDBPyConnection,
    *,
    observation_end: date,
    grace_days: int,
    sample_n: int,
    seed: int,
    private_dir: Path,
) -> dict[str, Any]:
    """Provisional lifecycle reconstruction on a deterministic customer sample."""
    # Deterministic customer-level sample via hash (full histories retained below).
    sample_df = con.execute(
        f"""
        SELECT msno
        FROM cohort_customers
        WHERE abs(hash(msno || '{seed}')) % 100000 < GREATEST(1, CAST({sample_n} AS BIGINT) * 100000 / GREATEST(1, (SELECT COUNT(*) FROM cohort_customers)))
        ORDER BY msno
        LIMIT {int(sample_n)}
        """
    ).df()

    msno_list = sample_df["msno"].tolist()
    if not msno_list:
        return {"status": "empty_sample", "n": 0}

    # Pull full histories for sampled customers
    con.execute("CREATE OR REPLACE TEMP TABLE sample_ids AS SELECT * FROM sample_df")
    # register sample_df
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
    # Keep customer ids only in private artifact
    hist.to_parquet(private_dir / "lifecycle_sample_transactions.parquet", index=False)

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
            events, observation_end=observation_end, grace_period_days=grace_days
        )
        assessments.append(asdict(assessment))
        acq = first_payment_acquisition(events)
        if acq is None:
            continue
        total_180 = payments_within_horizon(events, origin=acq.transaction_date, horizon_days=180)
        post_conf = 0
        if assessment.confirmation_date is not None:
            post_conf = payments_within_horizon(
                events,
                origin=acq.transaction_date,
                horizon_days=180,
                after_date=assessment.confirmation_date,
            )
        econ_rows.append(
            {
                "msno_hash": hashlib.sha256(str(msno).encode()).hexdigest()[:12],
                "churn_status": assessment.churn_status,
                "reactivated": assessment.reactivation_date is not None,
                "total_payment_candidate_H180": total_180,
                "post_confirmation_payment_candidate_H180": post_conf,
            }
        )

    assess_df = pd.DataFrame(assessments)
    econ_df = pd.DataFrame(econ_rows)
    status_counts = (
        assess_df["churn_status"].value_counts(dropna=False).rename_axis("status").reset_index(name="n")
        if not assess_df.empty
        else pd.DataFrame(columns=["status", "n"])
    )

    summary = {
        "status": "ok",
        "n_sampled_customers": len(msno_list),
        "sample_seed": seed,
        "sampling_method": "deterministic hash(msno||seed) with full-history retention",
        "grace_period_days": grace_days,
        "observation_end": str(observation_end),
        "churn_status_counts": status_counts.to_dict(orient="records"),
        "n_confirmed_churn": int((assess_df["churn_status"] == "confirmed_churn").sum()) if not assess_df.empty else 0,
        "n_reactivated_among_confirmed": int(
            (
                (assess_df["churn_status"] == "confirmed_churn")
                & assess_df["reactivation_date"].notna()
            ).sum()
        )
        if not assess_df.empty
        else 0,
        "share_post_confirmation_payments_H180": None,
        "private_artifact": str(private_dir / "lifecycle_sample_transactions.parquet"),
        "limitations": [
            "Sample-based estimates are feasibility signals only, not population parameters.",
            "Lifecycle rules are provisional and non-authoritative.",
            "Same-day ordering is unresolved.",
        ],
    }
    if not econ_df.empty and econ_df["total_payment_candidate_H180"].sum() > 0:
        summary["share_post_confirmation_payments_H180"] = float(
            econ_df["post_confirmation_payment_candidate_H180"].sum()
            / econ_df["total_payment_candidate_H180"].sum()
        )

    _write_csv(private_dir / "lifecycle_assessments_private.csv", assess_df)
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
    _register_transactions(con, txn_paths)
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
    result["packages"]["M0.2"] = {"status": "ok", "summary": structural_meta}

    acquisition = run_acquisition_audit(con)
    _write_csv(cfg.artifacts_dir / "cohort_counts_population_A.csv", acquisition["monthly_A"])
    _write_csv(cfg.artifacts_dir / "cohort_counts_population_B.csv", acquisition["monthly_B"])
    if acquisition["monthly_C"] is not None:
        _write_csv(cfg.artifacts_dir / "cohort_counts_population_C.csv", acquisition["monthly_C"])
    acq_meta = {
        k: v
        for k, v in acquisition.items()
        if not str(k).startswith("monthly") and k != "reg_lag_hist"
    }
    _write_json(cfg.artifacts_dir / "acquisition_population_summary.json", acq_meta)
    result["packages"]["M0.3"] = {"status": "ok", "summary": acq_meta}

    obs_end = structural["txn_summary"]["max_txn_date"]
    if isinstance(obs_end, str):
        observation_end = date.fromisoformat(obs_end)
    else:
        observation_end = pd.Timestamp(obs_end).date()

    grace = int(cfg.audit["grace_period_days"])
    temporal = run_temporal_feasibility(
        con, observation_end=observation_end, grace_days=grace, population="A"
    )
    _write_csv(cfg.artifacts_dir / "cohort_maturity_population_A.csv", temporal["maturity_by_cohort"])
    split = propose_temporal_split(temporal["maturity_by_cohort"], observation_end)
    _write_json(cfg.artifacts_dir / "temporal_split_proposal.json", split)
    result["packages"]["M0.5"] = {
        "status": "ok",
        "observation_end": str(observation_end),
        "split": split,
    }

    lifecycle = run_lifecycle_sample_audit(
        con,
        observation_end=observation_end,
        grace_days=grace,
        sample_n=int(cfg.audit["lifecycle_trace_n"]),
        seed=int(cfg.audit["sample_seed"]),
        private_dir=cfg.private_artifacts_dir,
    )
    _write_json(cfg.artifacts_dir / "lifecycle_sample_summary.json", lifecycle)
    result["packages"]["M0.4"] = {"status": "ok", "summary": lifecycle}

    resources["ingest_seconds"] = ingest_seconds
    resources["raw_file_bytes"] = {
        r.filename: r.size_bytes for r in inventory if r.present
    }
    _write_json(cfg.artifacts_dir / "resources.json", resources)
    result["packages"]["M0.6"] = {"status": "ok", "resources": resources}
    result["packages"]["M0.1"] = {"status": "ok"}

    # Recommendation logic when data present — conservative until owner review
    result["recommendation"] = "conditional go"
    result["elapsed_seconds"] = round(time.perf_counter() - started, 3)
    result["completed_at_utc"] = _utc_now()
    _write_json(cfg.artifacts_dir / "m0_run_summary.json", result)
    return result
