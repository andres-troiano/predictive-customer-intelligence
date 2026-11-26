"""Reproducible M1.A source ingestion to Parquet with row provenance."""

from __future__ import annotations

import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import duckdb

from customer_intelligence.data.config import M1AConfig, load_m1a_config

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

MEMBERS_COLUMNS = [
    "msno",
    "city",
    "bd",
    "gender",
    "registered_via",
    "registration_init_time",
]


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_source_identity(cfg: M1AConfig) -> list[dict[str, Any]]:
    """Verify pinned source files against the M0 inventory identity."""
    rows: list[dict[str, Any]] = []
    for name in cfg.required_files:
        path = cfg.raw_dir / name
        expected = cfg.expected_source_identity[name]
        present = path.exists() and path.is_file()
        size_bytes = path.stat().st_size if present else None
        digest = sha256_file(path) if present else None
        row = {
            "filename": name,
            "path": str(path) if present else None,
            "present": present,
            "size_bytes": size_bytes,
            "sha256": digest,
            "expected_size_bytes": expected["size_bytes"],
            "expected_sha256": expected["sha256"],
            "expected_data_rows": expected["expected_data_rows"],
            "size_match": present and size_bytes == expected["size_bytes"],
            "sha256_match": present and digest == expected["sha256"],
        }
        rows.append(row)
    return rows


def _connect(cfg: M1AConfig) -> duckdb.DuckDBPyConnection:
    con = duckdb.connect(database=":memory:")
    threads = cfg.resources.get("duckdb_threads") or 4
    mem = cfg.resources.get("duckdb_memory_limit") or "12GB"
    con.execute(f"PRAGMA threads={int(threads)}")
    con.execute(f"PRAGMA memory_limit='{mem}'")
    return con


def _ingest_transactions(con: duckdb.DuckDBPyConnection, cfg: M1AConfig) -> dict[str, Any]:
    """Load both transaction CSVs with UNION ALL and assign deterministic source_row_number.

    Row numbers are 1-based positions within each source file after the header.
    parallel=false keeps read order stable for provenance.
    """
    parts: list[str] = []
    per_file: dict[str, Any] = {}
    for name in ["transactions.csv", "transactions_v2.csv"]:
        path = cfg.raw_dir / name
        t0 = time.perf_counter()
        # Preserve raw payload fields as typed integers/varchars matching the CSV schema.
        # source_row_number is the reproducible mapping to the original file line (header=line 1).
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
        per_file[name] = {"parse_prepare_seconds": round(time.perf_counter() - t0, 3)}

    t0 = time.perf_counter()
    con.execute(
        "CREATE OR REPLACE TABLE transactions_raw AS "
        + " UNION ALL ".join(parts)
    )
    create_seconds = round(time.perf_counter() - t0, 3)

    counts = con.execute(
        """
        SELECT
          source_file,
          COUNT(*) AS n_rows,
          MIN(source_row_number) AS min_row,
          MAX(source_row_number) AS max_row
        FROM transactions_raw
        GROUP BY 1
        ORDER BY 1
        """
    ).df()

    out = cfg.transactions_parquet
    out.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    con.execute(f"COPY transactions_raw TO '{out.as_posix()}' (FORMAT PARQUET)")
    write_seconds = round(time.perf_counter() - t0, 3)

    by_source = counts.to_dict(orient="records")
    for row in by_source:
        expected = cfg.expected_source_identity[row["source_file"]]["expected_data_rows"]
        row["expected_data_rows"] = expected
        row["row_count_match"] = int(row["n_rows"]) == int(expected)
        row["row_number_contiguous"] = (
            int(row["min_row"]) == 1 and int(row["max_row"]) == int(row["n_rows"])
        )
        per_file[row["source_file"]].update(row)

    return {
        "parquet_path": str(out),
        "parquet_bytes": out.stat().st_size,
        "create_seconds": create_seconds,
        "write_seconds": write_seconds,
        "n_rows_total": int(sum(r["n_rows"] for r in by_source)),
        "by_source": per_file,
    }


def _ingest_members(con: duckdb.DuckDBPyConnection, cfg: M1AConfig) -> dict[str, Any]:
    path = cfg.raw_dir / "members_v3.csv"
    t0 = time.perf_counter()
    con.execute(
        f"""
        CREATE OR REPLACE TABLE members_raw AS
        SELECT
          msno,
          city,
          bd,
          gender,
          registered_via,
          registration_init_time,
          'members_v3.csv' AS source_file,
          CAST(row_number() OVER () AS BIGINT) AS source_row_number
        FROM read_csv(
          '{path.as_posix()}',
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
    create_seconds = round(time.perf_counter() - t0, 3)
    n_rows = con.execute("SELECT COUNT(*) FROM members_raw").fetchone()[0]
    out = cfg.members_parquet
    t0 = time.perf_counter()
    con.execute(f"COPY members_raw TO '{out.as_posix()}' (FORMAT PARQUET)")
    write_seconds = round(time.perf_counter() - t0, 3)
    expected = cfg.expected_source_identity["members_v3.csv"]["expected_data_rows"]
    return {
        "parquet_path": str(out),
        "parquet_bytes": out.stat().st_size,
        "create_seconds": create_seconds,
        "write_seconds": write_seconds,
        "n_rows": int(n_rows),
        "expected_data_rows": expected,
        "row_count_match": int(n_rows) == int(expected),
    }


def ingest_sources(cfg: M1AConfig | None = None) -> dict[str, Any]:
    """Verify identity, ingest to Parquet, and write a source manifest."""
    cfg = cfg or load_m1a_config()
    cfg.interim_dir.mkdir(parents=True, exist_ok=True)
    cfg.artifacts_dir.mkdir(parents=True, exist_ok=True)
    cfg.private_artifacts_dir.mkdir(parents=True, exist_ok=True)

    started = _utc_now()
    t_wall = time.perf_counter()
    identity = verify_source_identity(cfg)
    missing = [r for r in identity if not r["present"]]
    if missing:
        raise FileNotFoundError(
            "Missing required source files: "
            + ", ".join(r["filename"] for r in missing)
        )
    identity_failures = [
        r for r in identity if not (r["size_match"] and r["sha256_match"])
    ]
    if identity_failures:
        raise ValueError(
            "Source identity mismatch vs pinned M0 inventory: "
            + ", ".join(r["filename"] for r in identity_failures)
        )

    con = _connect(cfg)
    try:
        txn = _ingest_transactions(con, cfg)
        members = _ingest_members(con, cfg)
    finally:
        con.close()

    manifest = {
        "started_at_utc": started,
        "finished_at_utc": _utc_now(),
        "wall_seconds": round(time.perf_counter() - t_wall, 3),
        "source_identity": identity,
        "transactions": txn,
        "members": members,
        "columns": {
            "transactions": TXN_COLUMNS + ["source_file", "source_row_number"],
            "members": MEMBERS_COLUMNS + ["source_file", "source_row_number"],
        },
        "notes": [
            "Original CSV files are not modified.",
            "source_row_number is 1-based within each source_file after the header.",
            "Transaction files are combined with UNION ALL; v2 historical rows are retained.",
            "Listening logs are not ingested.",
        ],
    }
    cfg.source_manifest_path.write_text(
        json.dumps(manifest, indent=2, default=str) + "\n", encoding="utf-8"
    )
    return manifest
