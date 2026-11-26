"""Synthetic-data tests for M1.A contracts (no restricted source data)."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import duckdb
import pytest

from customer_intelligence.data.config import load_m1a_config
from customer_intelligence.m0.config import find_repo_root

FIXTURES = find_repo_root() / "tests" / "fixtures" / "m1a"
DBT_DIR = find_repo_root() / "dbt"


def _ingest_fixture_parquets(raw_dir: Path, interim_dir: Path) -> dict[str, Path]:
    interim_dir.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(database=":memory:")
    parts = []
    for name in ["transactions.csv", "transactions_v2.csv"]:
        path = raw_dir / name
        parts.append(
            f"""
            SELECT
              msno,
              payment_method_id,
              payment_plan_days,
              plan_list_price,
              actual_amount_paid,
              is_auto_renew,
              transaction_date,
              membership_expire_date,
              is_cancel,
              '{name}' AS source_file,
              CAST(row_number() OVER () AS BIGINT) AS source_row_number
            FROM read_csv(
              '{path.as_posix()}',
              header=true,
              parallel=false,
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
              }}
            )
            """
        )
    con.execute("CREATE TABLE transactions_raw AS " + " UNION ALL ".join(parts))
    txn_path = interim_dir / "transactions_raw.parquet"
    con.execute(f"COPY transactions_raw TO '{txn_path.as_posix()}' (FORMAT PARQUET)")

    members_path_csv = raw_dir / "members_v3.csv"
    con.execute(
        f"""
        CREATE TABLE members_raw AS
        SELECT
          msno, city, bd, gender, registered_via, registration_init_time,
          'members_v3.csv' AS source_file,
          CAST(row_number() OVER () AS BIGINT) AS source_row_number
        FROM read_csv(
          '{members_path_csv.as_posix()}',
          header=true,
          parallel=false,
          columns={{
            'msno': 'VARCHAR',
            'city': 'INTEGER',
            'bd': 'INTEGER',
            'gender': 'VARCHAR',
            'registered_via': 'INTEGER',
            'registration_init_time': 'INTEGER'
          }}
        )
        """
    )
    members_path = interim_dir / "members_raw.parquet"
    con.execute(f"COPY members_raw TO '{members_path.as_posix()}' (FORMAT PARQUET)")
    con.close()
    return {"transactions": txn_path, "members": members_path}


def _run_dbt(duckdb_path: Path, txn_parquet: Path, members_parquet: Path) -> None:
    if duckdb_path.exists():
        duckdb_path.unlink()
    env = os.environ.copy()
    env["M1A_DUCKDB_PATH"] = str(duckdb_path.resolve())
    env["M1A_TRANSACTIONS_PARQUET"] = str(txn_parquet.resolve())
    env["M1A_MEMBERS_PARQUET"] = str(members_parquet.resolve())
    env["DBT_PROFILES_DIR"] = str(DBT_DIR.resolve())
    repo = find_repo_root()
    dbt_bin = shutil.which("dbt") or str(repo / ".venv" / "bin" / "dbt")
    cmd = [
        dbt_bin,
        "build",
        "--project-dir",
        str(DBT_DIR),
        "--profiles-dir",
        str(DBT_DIR),
        "--target",
        "ci",
    ]
    proc = subprocess.run(
        cmd, cwd=str(DBT_DIR), env=env, capture_output=True, text=True, check=False
    )
    if proc.returncode != 0:
        raise AssertionError(
            f"dbt build failed\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )


@pytest.fixture(scope="module")
def m1a_synthetic_db(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("m1a_synth")
    raw = root / "raw"
    raw.mkdir()
    for name in ["transactions.csv", "transactions_v2.csv", "members_v3.csv"]:
        shutil.copy(FIXTURES / name, raw / name)
    interim = root / "interim"
    paths = _ingest_fixture_parquets(raw, interim)
    duckdb_path = root / "m1a.duckdb"
    _run_dbt(duckdb_path, paths["transactions"], paths["members"])
    return duckdb_path


def test_source_row_provenance_contiguous(m1a_synthetic_db: Path):
    con = duckdb.connect(str(m1a_synthetic_db), read_only=True)
    rows = con.execute(
        """
        SELECT source_file, COUNT(*) AS n, MIN(source_row_number) AS mn, MAX(source_row_number) AS mx
        FROM main_staging.stg_transactions
        GROUP BY 1
        ORDER BY 1
        """
    ).fetchall()
    con.close()
    by_file = {r[0]: r for r in rows}
    assert by_file["transactions.csv"][1:] == (11, 1, 11)
    assert by_file["transactions_v2.csv"][1:] == (2, 1, 2)


def test_exact_within_file_dedupe_and_no_cross_file_collapse(m1a_synthetic_db: Path):
    con = duckdb.connect(str(m1a_synthetic_db), read_only=True)
    n_raw = con.execute("SELECT COUNT(*) FROM main_staging.stg_transactions").fetchone()[0]
    ded = con.execute(
        """
        SELECT COUNT(*) AS n_deduped, SUM(duplicate_count - 1) AS removed,
               SUM(CASE WHEN duplicate_count > 1 THEN 1 ELSE 0 END) AS n_groups
        FROM main_intermediate.int_transactions_deduplicated
        """
    ).fetchone()
    # cust_a first payment duplicated once in v1
    assert n_raw == 13
    assert ded[0] == 12
    assert ded[1] == 1
    assert ded[2] == 1
    # v2 March payment for cust_a retained as distinct source_file payload
    n_cust_a = con.execute(
        """
        SELECT COUNT(*) FROM main_intermediate.int_transactions_deduplicated
        WHERE msno = 'cust_a'
        """
    ).fetchone()[0]
    assert n_cust_a == 3
    con.close()


def test_distinct_same_day_payments_preserved(m1a_synthetic_db: Path):
    con = duckdb.connect(str(m1a_synthetic_db), read_only=True)
    n = con.execute(
        """
        SELECT COUNT(*) FROM main_intermediate.int_payment_events
        WHERE msno = 'cust_b' AND transaction_date = DATE '2015-03-01'
        """
    ).fetchone()[0]
    assert n == 2
    ambiguous = con.execute(
        """
        SELECT first_payment_day_ambiguous, first_payment_plan_days
        FROM main_intermediate.int_customer_acquisition
        WHERE msno = 'cust_b'
        """
    ).fetchone()
    assert ambiguous[0] is True
    assert ambiguous[1] is None
    con.close()


def test_payment_eligibility_excludes_cancel_zero_negative(m1a_synthetic_db: Path):
    con = duckdb.connect(str(m1a_synthetic_db), read_only=True)
    pays = set(
        con.execute(
            "SELECT msno FROM main_intermediate.int_payment_events"
        ).fetchdf()["msno"]
    )
    assert "cust_e" not in pays  # negative only
    # cancel row for cust_c excluded; non-cancel kept
    n_c = con.execute(
        "SELECT COUNT(*) FROM main_intermediate.int_payment_events WHERE msno = 'cust_c'"
    ).fetchone()[0]
    assert n_c == 1
    # zero-amount row for cust_b excluded
    amounts_b = con.execute(
        """
        SELECT actual_amount_paid FROM main_intermediate.int_payment_events
        WHERE msno = 'cust_b' ORDER BY 1
        """
    ).fetchall()
    assert amounts_b == [(149,), (149,)]
    n_neg = con.execute(
        "SELECT COUNT(*) FROM main_intermediate.int_negative_amount_quarantine"
    ).fetchone()[0]
    assert n_neg == 1
    con.close()


def test_invalid_expiration_does_not_block_payment(m1a_synthetic_db: Path):
    con = duckdb.connect(str(m1a_synthetic_db), read_only=True)
    row = con.execute(
        """
        SELECT actual_amount_paid, expire_anomaly_flag, membership_expire_date
        FROM main_intermediate.int_payment_events
        WHERE msno = 'cust_d'
        """
    ).fetchone()
    assert row[0] == 149
    assert row[1] is True
    assert str(row[2]) == "1970-01-01"
    con.close()


def test_population_c_exclusions_and_uniqueness(m1a_synthetic_db: Path):
    con = duckdb.connect(str(m1a_synthetic_db), read_only=True)
    pop = set(
        con.execute("SELECT msno FROM main_marts.dim_customers").fetchdf()["msno"]
    )
    # cust_f first pay before registration → excluded
    assert "cust_f" not in pop
    # cust_e has no eligible payment → absent
    assert "cust_e" not in pop
    # cust_h membership only → absent
    assert "cust_h" not in pop
    # eligible
    assert {"cust_a", "cust_b", "cust_c", "cust_d", "cust_g"}.issubset(pop)
    n = con.execute("SELECT COUNT(*), COUNT(DISTINCT msno) FROM main_marts.dim_customers").fetchone()
    assert n[0] == n[1]
    # acquisition after computing first payment across full history for cust_f still exists upstream
    first_f = con.execute(
        """
        SELECT first_eligible_payment_date
        FROM main_intermediate.int_customer_acquisition
        WHERE msno = 'cust_f'
        """
    ).fetchone()[0]
    assert str(first_f) == "2015-01-10"
    con.close()


def test_membership_key_uniqueness(m1a_synthetic_db: Path):
    con = duckdb.connect(str(m1a_synthetic_db), read_only=True)
    dup = con.execute(
        """
        SELECT COUNT(*) FROM (
          SELECT msno FROM main_staging.stg_members GROUP BY 1 HAVING COUNT(*) > 1
        )
        """
    ).fetchone()[0]
    assert dup == 0
    con.close()


def test_monthly_acquisition_counts(m1a_synthetic_db: Path):
    con = duckdb.connect(str(m1a_synthetic_db), read_only=True)
    months = con.execute(
        """
        SELECT acquisition_month::VARCHAR, COUNT(*)
        FROM main_marts.dim_customers
        GROUP BY 1
        ORDER BY 1
        """
    ).fetchall()
    con.close()
    as_dict = {m[0]: m[1] for m in months}
    assert as_dict["2015-01-01"] == 1  # cust_a
    assert as_dict["2015-03-01"] == 1  # cust_b
    assert as_dict["2015-04-01"] == 1  # cust_c
    assert as_dict["2015-06-01"] == 1  # cust_d
    assert as_dict["2016-01-01"] == 1  # cust_g


def test_load_m1a_config():
    cfg = load_m1a_config(repo_root=find_repo_root())
    assert cfg.contracts["population"] == "C"
    assert "transactions.csv" in cfg.required_files
    assert cfg.m0_reconciliation_targets["n_exact_payload_overlap_v1_v2"] == 0
