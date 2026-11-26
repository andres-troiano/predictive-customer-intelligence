"""Orchestrate M1.B lifecycle reconstruction and diagnostics."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from collections import Counter, defaultdict
from dataclasses import asdict
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterator

import duckdb
import pandas as pd

from customer_intelligence.lifecycle.config import M1BConfig, load_m1b_config
from customer_intelligence.lifecycle.reconstruct import (
    SameDayPolicy,
    SubscriptionEvent,
    reconstruct_customer,
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=str) + "\n", encoding="utf-8")


def ensure_subscription_events(cfg: M1BConfig) -> dict[str, Any]:
    """Build int_subscription_events into the M1.A duckdb via dbt."""
    if not cfg.m1a_duckdb.exists():
        raise FileNotFoundError(
            f"M1.A duckdb not found at {cfg.m1a_duckdb}. Run scripts/run_m1a.py first."
        )

    # Read parquet paths from M1.A interim
    txn_parquet = cfg.repo_root / "data/interim/m1a/transactions_raw.parquet"
    members_parquet = cfg.repo_root / "data/interim/m1a/members_raw.parquet"
    env = os.environ.copy()
    env["M1A_DUCKDB_PATH"] = str(cfg.m1a_duckdb.resolve())
    env["M1A_TRANSACTIONS_PARQUET"] = str(txn_parquet.resolve())
    env["M1A_MEMBERS_PARQUET"] = str(members_parquet.resolve())
    env["DBT_PROFILES_DIR"] = str(cfg.dbt_project_dir.resolve())

    dbt_bin = shutil.which("dbt") or str(cfg.repo_root / ".venv" / "bin" / "dbt")
    cmd = [
        dbt_bin,
        "run",
        "--project-dir",
        str(cfg.dbt_project_dir),
        "--profiles-dir",
        str(cfg.dbt_project_dir),
        "--select",
        "int_subscription_events",
        "--full-refresh",
    ]
    t0 = time.perf_counter()
    proc = subprocess.run(
        cmd, cwd=str(cfg.dbt_project_dir), env=env, capture_output=True, text=True
    )
    log_path = cfg.private_artifacts_dir / "dbt_subscription_events_log.txt"
    cfg.private_artifacts_dir.mkdir(parents=True, exist_ok=True)
    log_path.write_text(proc.stdout + "\n" + proc.stderr, encoding="utf-8")
    if proc.returncode != 0:
        raise RuntimeError(f"dbt run failed; see {log_path}")
    return {"seconds": round(time.perf_counter() - t0, 3), "log_path": str(log_path)}


def _row_to_event(r: Any, expire_min: date, expire_max: date) -> SubscriptionEvent:
    expire = r.membership_expire_date
    if expire is not None and not isinstance(expire, date):
        expire = pd.Timestamp(expire).date()
    txn = r.transaction_date
    if not isinstance(txn, date):
        txn = pd.Timestamp(txn).date()
    expire_before = bool(getattr(r, "expire_before_transaction", False))
    parse_failed = bool(getattr(r, "membership_expire_date_parse_failed", False))
    out_of_bounds = False
    if expire is not None and not parse_failed:
        out_of_bounds = expire < expire_min or expire > expire_max
    return SubscriptionEvent(
        msno=str(r.msno),
        transaction_date=txn,
        membership_expire_date=expire,
        actual_amount_paid=int(r.actual_amount_paid),
        plan_list_price=int(r.plan_list_price),
        payment_plan_days=int(r.payment_plan_days),
        is_auto_renew=int(r.is_auto_renew),
        is_cancel=int(r.is_cancel),
        source_file=str(r.source_file),
        representative_source_row_number=int(r.representative_source_row_number),
        is_payment_eligible=bool(r.is_payment_eligible),
        expire_parse_failed=parse_failed,
        expire_before_transaction=expire_before,
        expire_out_of_bounds=out_of_bounds,
    )


def _iter_population_c_events(
    con: duckdb.DuckDBPyConnection,
    *,
    expire_min: date,
    expire_max: date,
) -> Iterator[tuple[str, date, list[SubscriptionEvent]]]:
    """Yield (msno, acquisition_date, events) for Population C customers."""
    # Stream ordered by msno for groupby without loading all into pandas at once.
    rel = con.execute(
        """
        SELECT
          e.msno,
          c.acquisition_date,
          e.transaction_date,
          e.membership_expire_date,
          e.actual_amount_paid,
          e.plan_list_price,
          e.payment_plan_days,
          e.is_auto_renew,
          e.is_cancel,
          e.source_file,
          e.representative_source_row_number,
          e.is_payment_eligible,
          e.membership_expire_date_parse_failed,
          e.expire_before_transaction
        FROM main_intermediate.int_subscription_events e
        INNER JOIN main_marts.dim_customers c USING (msno)
        ORDER BY e.msno, e.transaction_date, e.is_cancel, e.representative_source_row_number
        """
    )
    current_msno: str | None = None
    current_acq: date | None = None
    bucket: list[SubscriptionEvent] = []

    def flush() -> tuple[str, date, list[SubscriptionEvent]] | None:
        nonlocal current_msno, current_acq, bucket
        if current_msno is None or current_acq is None:
            return None
        out = (current_msno, current_acq, bucket)
        bucket = []
        return out

    while True:
        chunk = rel.fetchmany(50_000)
        if not chunk:
            break
        # Convert via description
        cols = [d[0] for d in rel.description]
        for tup in chunk:
            r = pd.Series(dict(zip(cols, tup)))
            msno = str(r.msno)
            acq = r.acquisition_date
            if not isinstance(acq, date):
                acq = pd.Timestamp(acq).date()
            if current_msno is None:
                current_msno = msno
                current_acq = acq
            elif msno != current_msno:
                flushed = flush()
                if flushed is not None:
                    yield flushed
                current_msno = msno
                current_acq = acq
            bucket.append(_row_to_event(r, expire_min, expire_max))

    flushed = flush()
    if flushed is not None:
        yield flushed


def run_reconstruction(cfg: M1BConfig) -> dict[str, Any]:
    cfg.interim_dir.mkdir(parents=True, exist_ok=True)
    cfg.artifacts_dir.mkdir(parents=True, exist_ok=True)
    cfg.private_artifacts_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    src = duckdb.connect(str(cfg.m1a_duckdb), read_only=True)

    # Verify M1.A invariants before mutating anything.
    invariants = {
        "population_c": src.execute(
            "SELECT COUNT(*) FROM main_marts.dim_customers"
        ).fetchone()[0],
        "sum_payments": src.execute(
            "SELECT SUM(actual_amount_paid) FROM main_intermediate.int_payment_events"
        ).fetchone()[0],
        "n_deduped": src.execute(
            "SELECT COUNT(*) FROM main_intermediate.int_transactions_deduplicated"
        ).fetchone()[0],
    }
    expected = cfg.m1a_invariants
    if int(invariants["population_c"]) != int(expected["population_c_customers"]):
        raise RuntimeError(
            f"Population C changed: {invariants['population_c']} vs "
            f"{expected['population_c_customers']}"
        )
    if int(invariants["sum_payments"]) != int(
        expected["sum_recorded_eligible_payments_ntd"]
    ):
        raise RuntimeError("Recorded eligible payment total diverged from M1.A")
    if int(invariants["n_deduped"]) != int(expected["n_deduplicated_transactions"]):
        raise RuntimeError("Deduplicated transaction count diverged from M1.A")

    episode_rows: list[dict[str, Any]] = []
    customer_rows: list[dict[str, Any]] = []
    interval_batch: list[dict[str, Any]] = []
    interval_paths: list[Path] = []
    sensitivity_changed = 0
    sensitivity_checked = 0
    status_counter: Counter[str] = Counter()
    episodes_per_customer: Counter[int] = Counter()
    n_intervals = 0

    def flush_intervals() -> None:
        nonlocal interval_batch, n_intervals
        if not interval_batch:
            return
        part = cfg.interim_dir / f"intervals_part_{len(interval_paths):04d}.parquet"
        pd.DataFrame(interval_batch).to_parquet(part, index=False)
        interval_paths.append(part)
        n_intervals += len(interval_batch)
        interval_batch = []

    # Landmark / H180 diagnostics accumulators (aggregate only).
    landmark_state = {
        L: Counter() for L in cfg.landmarks_days
    }
    h180 = {
        "n_customers": 0,
        "n_confirmed_churn_within_h180": 0,
        "n_reactivated_within_h180_among_confirmed": 0,
        "n_reactivated_any_among_confirmed_h180": 0,
        "sum_payments_h180": 0,
        "sum_payments_after_effective_churn_h180": 0,
        "sum_payments_after_confirmation_h180": 0,
        "remaining_after_L": {L: 0 for L in cfg.landmarks_days},
        "post_conf_remaining_after_L": {L: 0 for L in cfg.landmarks_days},
        "landmark_remaining_by_state": {
            L: defaultdict(int) for L in cfg.landmarks_days
        },
    }

    n_customers = 0
    n_unresolved = 0
    unresolved_reasons: Counter[str] = Counter()

    expire_min = cfg.expire_valid_min
    expire_max = cfg.expire_valid_max
    obs_end = cfg.observation_end
    grace = cfg.grace_period_days
    horizon = cfg.horizon_days

    for msno, acq, events in _iter_population_c_events(
        src, expire_min=expire_min, expire_max=expire_max
    ):
        n_customers += 1
        # Sensitivity only when same-day multi-events exist (bounded).
        day_counts: Counter[date] = Counter(e.transaction_date for e in events)
        has_same_day = any(c > 1 for c in day_counts.values())
        result = reconstruct_customer(
            events,
            observation_end=obs_end,
            grace_period_days=grace,
            same_day_policy=SameDayPolicy.CANCEL_BEFORE_RENEW,
            acquisition_date=acq,
            landmark_offsets=cfg.landmarks_days,
            store_intervals=True,
        )
        if has_same_day:
            sensitivity_checked += 1
            alt = reconstruct_customer(
                events,
                observation_end=obs_end,
                grace_period_days=grace,
                same_day_policy=SameDayPolicy.RENEW_BEFORE_CANCEL,
                acquisition_date=acq,
                store_intervals=False,
            )
            changed = [
                (
                    ep.episode_start_date,
                    ep.last_expire_date,
                    ep.effective_churn_date,
                    ep.confirmation_date,
                    ep.status,
                )
                for ep in result.episodes
            ] != [
                (
                    ep.episode_start_date,
                    ep.last_expire_date,
                    ep.effective_churn_date,
                    ep.confirmation_date,
                    ep.status,
                )
                for ep in alt.episodes
            ]
            if changed:
                sensitivity_changed += 1
            result.customer.ordering_sensitive_flag = changed

        customer_rows.append(asdict(result.customer))
        if result.customer.unresolved:
            n_unresolved += 1
            unresolved_reasons[result.customer.unresolved_reason or "unknown"] += 1

        episodes_per_customer[result.customer.n_episodes] += 1
        for ep in result.episodes:
            episode_rows.append(asdict(ep))
            status_counter[ep.status] += 1
        for iv in result.intervals:
            interval_batch.append(asdict(iv))
        if len(interval_batch) >= 100_000:
            flush_intervals()

        # Payment sums within H180 from eligible payment events among `events`.
        h_end = acq + timedelta(days=horizon)
        pays = [
            e
            for e in events
            if e.is_payment_eligible and acq <= e.transaction_date <= h_end
        ]
        sum_h = sum(e.actual_amount_paid for e in pays)
        h180["n_customers"] += 1
        h180["sum_payments_h180"] += sum_h

        eff = result.customer.first_effective_churn_date
        conf = result.customer.first_confirmation_date
        reac = result.customer.first_reactivation_date

        confirmed_within = (
            eff is not None and conf is not None and eff <= h_end and conf <= obs_end
        )
        if confirmed_within:
            h180["n_confirmed_churn_within_h180"] += 1
            if reac is not None and reac <= h_end:
                h180["n_reactivated_within_h180_among_confirmed"] += 1
            if reac is not None and reac <= obs_end:
                h180["n_reactivated_any_among_confirmed_h180"] += 1
            post_eff = sum(
                e.actual_amount_paid for e in pays if e.transaction_date > eff
            )
            post_conf = sum(
                e.actual_amount_paid for e in pays if e.transaction_date > conf
            )
            h180["sum_payments_after_effective_churn_h180"] += post_eff
            h180["sum_payments_after_confirmation_h180"] += post_conf

        for L in cfg.landmarks_days:
            as_of = acq + timedelta(days=L)
            if as_of > obs_end:
                landmark_state[L]["beyond_observation_end"] += 1
                continue
            state = (result.landmark_states or {}).get(int(L), "no_episode")
            landmark_state[L][state] += 1

            remaining = sum(
                e.actual_amount_paid for e in pays if e.transaction_date > as_of
            )
            h180["remaining_after_L"][L] += remaining
            h180["landmark_remaining_by_state"][L][state] += remaining
            if conf is not None:
                post_conf_rem = sum(
                    e.actual_amount_paid
                    for e in pays
                    if e.transaction_date > as_of and e.transaction_date > conf
                )
                h180["post_conf_remaining_after_L"][L] += post_conf_rem

    src.close()
    flush_intervals()

    # Persist analytical outputs.
    out_db = cfg.duckdb_path
    if out_db.exists():
        out_db.unlink()
    dst = duckdb.connect(str(out_db))
    dst.execute("CREATE SCHEMA IF NOT EXISTS lifecycle")

    cust_df = pd.DataFrame(customer_rows)
    ep_df = pd.DataFrame(episode_rows)
    cust_path = cfg.interim_dir / "int_customer_lifecycle.parquet"
    ep_path = cfg.interim_dir / "int_subscription_episodes.parquet"
    iv_path = cfg.interim_dir / "int_entitlement_intervals.parquet"
    cust_df.to_parquet(cust_path, index=False)
    ep_df.to_parquet(ep_path, index=False)

    dst.register("cust_df", cust_df)
    dst.register("ep_df", ep_df)
    dst.execute(
        "CREATE OR REPLACE TABLE lifecycle.int_customer_lifecycle AS SELECT * FROM cust_df"
    )
    dst.execute(
        "CREATE OR REPLACE TABLE lifecycle.int_subscription_episodes AS SELECT * FROM ep_df"
    )
    if interval_paths:
        # Combine interval parts into one parquet + duckdb table.
        parts_sql = ", ".join(f"'{p.as_posix()}'" for p in interval_paths)
        dst.execute(
            f"""
            COPY (
              SELECT * FROM read_parquet([{parts_sql}])
            ) TO '{iv_path.as_posix()}' (FORMAT PARQUET)
            """
        )
        dst.execute(
            f"""
            CREATE OR REPLACE TABLE lifecycle.int_entitlement_intervals AS
            SELECT * FROM read_parquet('{iv_path.as_posix()}')
            """
        )
        for p in interval_paths:
            p.unlink(missing_ok=True)
    else:
        dst.execute(
            """
            CREATE OR REPLACE TABLE lifecycle.int_entitlement_intervals AS
            SELECT * FROM cust_df LIMIT 0
            """
        )
    dst.close()

    share_post_eff = (
        h180["sum_payments_after_effective_churn_h180"] / h180["sum_payments_h180"]
        if h180["sum_payments_h180"]
        else None
    )
    share_post_conf = (
        h180["sum_payments_after_confirmation_h180"] / h180["sum_payments_h180"]
        if h180["sum_payments_h180"]
        else None
    )

    landmark_remaining_share = {}
    for L in cfg.landmarks_days:
        rem = h180["remaining_after_L"][L]
        post = h180["post_conf_remaining_after_L"][L]
        landmark_remaining_share[str(L)] = {
            "aggregate_post_confirmation_over_remaining": (post / rem) if rem else None,
            "remaining_total_ntd": rem,
            "post_confirmation_remaining_ntd": post,
            "remaining_by_observable_state": dict(
                h180["landmark_remaining_by_state"][L]
            ),
        }

    summary = {
        "generated_at_utc": _utc_now(),
        "wall_seconds": round(time.perf_counter() - t0, 3),
        "n_population_c_customers": n_customers,
        "m1a_invariants_verified": invariants,
        "n_episodes": len(episode_rows),
        "n_entitlement_intervals": n_intervals,
        "episode_status_counts": dict(status_counter),
        "episodes_per_customer": {
            str(k): v for k, v in sorted(episodes_per_customer.items())
        },
        "n_unresolved_customers": n_unresolved,
        "unresolved_reasons": dict(unresolved_reasons),
        "same_day_sensitivity": {
            "policy_primary": SameDayPolicy.CANCEL_BEFORE_RENEW.value,
            "policy_alternative": SameDayPolicy.RENEW_BEFORE_CANCEL.value,
            "n_customers_with_same_day_multi_events": sensitivity_checked,
            "n_customers_with_changed_episode_signature": sensitivity_changed,
            "share_changed_among_same_day_multi": (
                sensitivity_changed / sensitivity_checked if sensitivity_checked else 0.0
            ),
        },
        "first_episode_status_among_customers": dict(
            Counter(
                r["first_episode_status"]
                for r in customer_rows
                if r.get("first_episode_status") is not None
            )
        ),
        "h180_diagnostics": {
            "n_customers": h180["n_customers"],
            "n_confirmed_first_churn_within_h180": h180[
                "n_confirmed_churn_within_h180"
            ],
            "share_confirmed_first_churn_within_h180": (
                h180["n_confirmed_churn_within_h180"] / h180["n_customers"]
                if h180["n_customers"]
                else None
            ),
            "reactivation_within_h180_among_confirmed": h180[
                "n_reactivated_within_h180_among_confirmed"
            ],
            "share_reactivation_within_h180_among_confirmed": (
                h180["n_reactivated_within_h180_among_confirmed"]
                / h180["n_confirmed_churn_within_h180"]
                if h180["n_confirmed_churn_within_h180"]
                else None
            ),
            "reactivation_any_followup_among_confirmed_h180": h180[
                "n_reactivated_any_among_confirmed_h180"
            ],
            "share_post_effective_churn_payments_h180": share_post_eff,
            "share_post_confirmation_payments_h180": share_post_conf,
            "ascertainment_note": (
                "H180 payment maturity does not imply complete H180+grace churn "
                "ascertainment for all customers."
            ),
        },
        "landmark_observable_state_counts": {
            str(L): dict(landmark_state[L]) for L in cfg.landmarks_days
        },
        "landmark_remaining_value": landmark_remaining_share,
        "output_paths": {
            "duckdb": str(out_db),
            "customer_lifecycle_parquet": str(cust_path),
            "episodes_parquet": str(ep_path),
            "intervals_parquet": str(iv_path),
        },
    }
    _write_json(cfg.artifacts_dir / "lifecycle_summary.json", summary)
    _write_json(
        cfg.artifacts_dir / "same_day_sensitivity.json", summary["same_day_sensitivity"]
    )
    _write_json(cfg.artifacts_dir / "h180_diagnostics.json", summary["h180_diagnostics"])
    _write_json(
        cfg.artifacts_dir / "landmark_diagnostics.json",
        {
            "observable_state_counts": summary["landmark_observable_state_counts"],
            "remaining_value": summary["landmark_remaining_value"],
        },
    )
    return summary


def run_m1b(cfg: M1BConfig | None = None) -> dict[str, Any]:
    cfg = cfg or load_m1b_config()
    started = _utc_now()
    t_wall = time.perf_counter()
    dbt_meta = ensure_subscription_events(cfg)
    recon = run_reconstruction(cfg)
    summary = {
        "started_at_utc": started,
        "finished_at_utc": _utc_now(),
        "wall_seconds": round(time.perf_counter() - t_wall, 3),
        "dbt": dbt_meta,
        "reconstruction": {
            "n_population_c_customers": recon["n_population_c_customers"],
            "n_episodes": recon["n_episodes"],
            "same_day_sensitivity": recon["same_day_sensitivity"],
            "h180_diagnostics": recon["h180_diagnostics"],
            "wall_seconds": recon["wall_seconds"],
        },
        "artifact_dir": str(cfg.artifacts_dir),
    }
    _write_json(cfg.artifacts_dir / "m1b_run_summary.json", summary)
    return summary
