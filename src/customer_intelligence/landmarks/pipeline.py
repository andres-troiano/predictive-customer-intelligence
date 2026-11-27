"""Orchestrate M1.C landmark dataset construction and aggregate diagnostics."""

from __future__ import annotations

import json
import time
from collections import Counter, defaultdict
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Iterator

import duckdb
import pandas as pd

from customer_intelligence.landmarks.config import M1CConfig, load_m1c_config
from customer_intelligence.landmarks.construct import build_customer_landmark_records
from customer_intelligence.landmarks.features import FEATURE_CATALOG
from customer_intelligence.landmarks.protocol import (
    TemporalPartition,
    frozen_protocol,
)
from customer_intelligence.lifecycle.reconstruct import (
    SameDayPolicy,
    SubscriptionEvent,
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=str) + "\n", encoding="utf-8")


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


def _iter_population_c(
    con: duckdb.DuckDBPyConnection,
    *,
    expire_min: date,
    expire_max: date,
) -> Iterator[tuple[str, date, int | None, list[SubscriptionEvent]]]:
    rel = con.execute(
        """
        SELECT
          e.msno,
          c.acquisition_date,
          c.registration_to_acquisition_days,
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
    current_reg: int | None = None
    bucket: list[SubscriptionEvent] = []

    def flush():
        nonlocal current_msno, current_acq, current_reg, bucket
        if current_msno is None or current_acq is None:
            return None
        out = (current_msno, current_acq, current_reg, bucket)
        bucket = []
        return out

    while True:
        chunk = rel.fetchmany(50_000)
        if not chunk:
            break
        cols = [d[0] for d in rel.description]
        for tup in chunk:
            r = pd.Series(dict(zip(cols, tup)))
            msno = str(r.msno)
            acq = r.acquisition_date
            if not isinstance(acq, date):
                acq = pd.Timestamp(acq).date()
            reg = r.registration_to_acquisition_days
            reg_i = int(reg) if reg is not None and not pd.isna(reg) else None
            if current_msno is None:
                current_msno = msno
                current_acq = acq
                current_reg = reg_i
            elif msno != current_msno:
                flushed = flush()
                if flushed is not None:
                    yield flushed
                current_msno = msno
                current_acq = acq
                current_reg = reg_i
            bucket.append(_row_to_event(r, expire_min, expire_max))

    flushed = flush()
    if flushed is not None:
        yield flushed


def _verify_invariants(src: duckdb.DuckDBPyConnection, cfg: M1CConfig) -> dict[str, Any]:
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
        raise RuntimeError("Population C diverged from M1.A")
    if int(invariants["sum_payments"]) != int(
        expected["sum_recorded_eligible_payments_ntd"]
    ):
        raise RuntimeError("Payment total diverged from M1.A")
    if int(invariants["n_deduped"]) != int(expected["n_deduplicated_transactions"]):
        raise RuntimeError("Deduplicated transaction count diverged from M1.A")
    return invariants


FEATURE_COLUMNS = [
    "registration_to_acquisition_days",
    "cum_observed_payment_amount_ntd",
    "n_observed_payments",
    "n_observed_transactions",
    "last_eligible_payment_amount_ntd",
    "mean_eligible_payment_amount_ntd",
    "days_since_last_payment",
    "days_since_last_transaction",
    "observable_plan_days",
    "observable_plan_list_price",
    "observable_is_auto_renew",
    "observable_plan_ambiguous",
    "n_cancel_events_observed",
    "n_renewal_like_events_observed",
    "had_observable_plan_change",
    "landmark_lifecycle_state",
    "remaining_entitlement_days",
    "n_historical_episodes_before_acquisition",
    "prefix_n_same_day_multi_event_days",
    "prefix_n_ignored_invalid_events",
    "prefix_acquisition_anchor_unresolved",
]

CLV_LABEL_COLUMNS = [
    "observed_payments_ntd",
    "remaining_payments_ntd",
    "total_h180_payments_ntd",
    "monetary_label_mature",
    "n_observed_payment_events_h180",
    "n_remaining_payment_events_h180",
    "monetary_reconciliation_ok",
    "monetary_label_available_at_initial_fit",
    "monetary_label_available_at_selection",
]

SURVIVAL_COLUMNS = [
    "survival_risk_set_eligible",
    "expire_equals_landmark",
    "excluded_expire_exactly_on_landmark",
    "survival_origin_date",
    "observed_residual_duration_days",
    "effective_churn_event_indicator",
    "effective_event_date",
    "confirmation_date",
    "observation_cutoff_date",
    "effective_event_cutoff_date",
    "administrative_cutoff_date",
    "ascertainment_cutoff_date",
    "evaluation_horizon_end_date",
    "censoring_reason",
    "outcome_quality",
    "unconfirmed_effective_churn_flag",
    "unresolved_outcome_history_flag",
    "incomplete_grace_at_observation_end",
    "zero_calendar_duration_event",
    "survival_label_available_at_initial_fit",
    "survival_label_available_at_selection",
]


def run_m1c(cfg: M1CConfig | None = None) -> dict[str, Any]:
    cfg = cfg or load_m1c_config()
    cfg.interim_dir.mkdir(parents=True, exist_ok=True)
    cfg.artifacts_dir.mkdir(parents=True, exist_ok=True)
    cfg.private_artifacts_dir.mkdir(parents=True, exist_ok=True)

    started = _utc_now()
    t0 = time.perf_counter()

    proto = frozen_protocol(
        observation_end=cfg.observation_end,
        grace_days=cfg.grace_period_days,
        horizon_days=cfg.horizon_days,
        survival_horizon_days=cfg.survival_horizon_days,
        landmarks=tuple(cfg.landmarks_days),
        name=str(cfg.temporal.get("name", "h180_acquisition_cohort_calendar_v1")),
    )

    src = duckdb.connect(str(cfg.m1a_duckdb), read_only=True)
    threads = int(cfg.resources.get("duckdb_threads", 4))
    mem = str(cfg.resources.get("duckdb_memory_limit", "12GB"))
    src.execute(f"PRAGMA threads={threads}")
    src.execute(f"PRAGMA memory_limit='{mem}'")
    m1a_inv = _verify_invariants(src, cfg)

    flush_n = int(cfg.resources.get("parquet_flush_rows", 100_000))
    batch: list[dict[str, Any]] = []
    part_paths: list[Path] = []

    def flush_batch() -> None:
        nonlocal batch
        if not batch:
            return
        part = cfg.interim_dir / f"landmarks_part_{len(part_paths):04d}.parquet"
        pd.DataFrame(batch).to_parquet(part, index=False)
        part_paths.append(part)
        batch = []

    # Diagnostics accumulators
    n_customers = 0
    n_rows = 0
    by_landmark_state: dict[int, Counter] = {L: Counter() for L in cfg.landmarks_days}
    elig = {
        L: Counter(
            observable=0,
            monetary_mature=0,
            survival_risk=0,
            structured=0,
            expire_equals_landmark_in_risk_set=0,
            beyond_obs=0,
        )
        for L in cfg.landmarks_days
    }
    partition_counts: Counter = Counter()
    partition_landmark: dict[str, Counter] = defaultdict(Counter)
    monetary_eval_customers: dict[int, set[str]] = {L: set() for L in cfg.landmarks_days}
    remaining_by_state_dev: dict[int, Counter] = {
        L: Counter() for L in cfg.landmarks_days
    }
    remaining_n_by_state_dev: dict[int, Counter] = {
        L: Counter() for L in cfg.landmarks_days
    }
    survival_outcome_quality: dict[int, Counter] = {
        L: Counter() for L in cfg.landmarks_days
    }
    feature_nulls: dict[str, Counter] = defaultdict(Counter)
    recon_money_fail = 0
    n_churned_kept_in_money = 0
    same_day_l_elig_changed = {L: 0 for L in cfg.landmarks_days}
    same_day_checked = 0

    expire_min = cfg.expire_valid_min
    expire_max = cfg.expire_valid_max

    for msno, acq, reg_days, events in _iter_population_c(
        src, expire_min=expire_min, expire_max=expire_max
    ):
        n_customers += 1
        rows = build_customer_landmark_records(
            msno=msno,
            acquisition_date=acq,
            events=events,
            registration_to_acquisition_days=reg_days,
            proto=proto,
            grace_period_days=cfg.grace_period_days,
            same_day_policy=SameDayPolicy.CANCEL_BEFORE_RENEW,
            landmarks_days=cfg.landmarks_days,
        )

        # Bounded same-day eligibility sensitivity (existing two policies only).
        day_counts: Counter = Counter(e.transaction_date for e in events)
        if any(c > 1 for c in day_counts.values()):
            same_day_checked += 1
            alt_rows = build_customer_landmark_records(
                msno=msno,
                acquisition_date=acq,
                events=events,
                registration_to_acquisition_days=reg_days,
                proto=proto,
                grace_period_days=cfg.grace_period_days,
                same_day_policy=SameDayPolicy.RENEW_BEFORE_CANCEL,
                landmarks_days=cfg.landmarks_days,
            )
            by_L_alt = {r["landmark_days"]: r for r in alt_rows}
            for r in rows:
                L = r["landmark_days"]
                a = by_L_alt[L]
                if r["survival_risk_set_eligible"] != a["survival_risk_set_eligible"]:
                    same_day_l_elig_changed[L] += 1

        for r in rows:
            n_rows += 1
            L = r["landmark_days"]
            state = r["landmark_lifecycle_state"]
            by_landmark_state[L][state] += 1
            partition_counts[r["temporal_partition"]] += 1
            partition_landmark[r["temporal_partition"]][f"L{L}"] += 1

            if r["landmark_within_observation"]:
                elig[L]["observable"] += 1
            else:
                elig[L]["beyond_obs"] += 1
            if r["monetary_label_mature"]:
                elig[L]["monetary_mature"] += 1
                monetary_eval_customers[L].add(msno)
                if state in {"confirmed_churned", "in_grace", "reactivated"}:
                    n_churned_kept_in_money += 1
                # Development cohorts: train + validation
                if r["temporal_partition"] in {
                    TemporalPartition.INITIAL_TRAIN.value,
                    TemporalPartition.VALIDATION.value,
                }:
                    rem = r["remaining_payments_ntd"] or 0
                    remaining_by_state_dev[L][state] += rem
                    remaining_n_by_state_dev[L][state] += 1
            if r["survival_risk_set_eligible"]:
                elig[L]["survival_risk"] += 1
            if r["structured_comparator_eligible"]:
                elig[L]["structured"] += 1
            if r.get("expire_equals_landmark") and r["survival_risk_set_eligible"]:
                elig[L]["expire_equals_landmark_in_risk_set"] += 1
            if r.get("monetary_reconciliation_ok") is False:
                recon_money_fail += 1
            survival_outcome_quality[L][r.get("outcome_quality") or "na"] += 1

            for col in FEATURE_COLUMNS:
                v = r.get(col)
                key = "null" if v is None or (isinstance(v, float) and pd.isna(v)) else "non_null"
                feature_nulls[col][key] += 1

            batch.append(r)
            if len(batch) >= flush_n:
                flush_batch()

        if n_customers % 50_000 == 0:
            print(f"m1c progress: {n_customers} customers, {n_rows} landmark rows", flush=True)

    flush_batch()
    src.close()

    if n_customers != int(cfg.m1a_invariants["population_c_customers"]):
        raise RuntimeError(
            f"Processed {n_customers} customers; expected "
            f"{cfg.m1a_invariants['population_c_customers']}"
        )

    # Materialize unified tables in local duckdb.
    out = duckdb.connect(str(cfg.duckdb_path))
    out.execute(f"PRAGMA threads={threads}")
    out.execute(f"PRAGMA memory_limit='{mem}'")
    out.execute("CREATE SCHEMA IF NOT EXISTS landmarks")
    out.execute("CREATE SCHEMA IF NOT EXISTS marts")
    out.execute("CREATE SCHEMA IF NOT EXISTS meta")

    if not part_paths:
        raise RuntimeError("No landmark parts written")
    glob = str(cfg.interim_dir / "landmarks_part_*.parquet")
    out.execute(
        f"""
        CREATE OR REPLACE TABLE landmarks.fct_customer_landmarks AS
        SELECT * FROM read_parquet('{glob}')
        """
    )

    # Feature / label separation in marts.
    key_cols = [
        "msno",
        "landmark_days",
        "landmark_date",
        "acquisition_date",
        "acquisition_month",
        "temporal_partition",
        "in_final_refit_population",
        "population_c_member",
        "landmark_within_observation",
        "observable_landmark_eligible",
        "structured_comparator_eligible",
        "held_out_march_coverage_sensitivity_member",
        "same_day_policy",
        "acquisition_episode_id",
        "acquisition_anchor_unresolved",
        "had_pre_acquisition_entitlement",
    ]
    feat_sql = ", ".join(FEATURE_COLUMNS)
    clv_sql = ", ".join(CLV_LABEL_COLUMNS)
    surv_sql = ", ".join(SURVIVAL_COLUMNS)
    keys_sql = ", ".join(key_cols)

    out.execute(
        f"""
        CREATE OR REPLACE TABLE marts.mart_clv_landmarks AS
        SELECT {keys_sql}, {feat_sql}, {clv_sql}
        FROM landmarks.fct_customer_landmarks
        """
    )
    out.execute(
        f"""
        CREATE OR REPLACE TABLE marts.mart_survival_landmarks AS
        SELECT {keys_sql}, {feat_sql}, {surv_sql}
        FROM landmarks.fct_customer_landmarks
        """
    )

    # Cohort / split metadata
    out.execute(
        """
        CREATE OR REPLACE TABLE meta.temporal_partitions AS
        SELECT
          temporal_partition,
          landmark_days,
          COUNT(*) AS n_records,
          COUNT(DISTINCT msno) AS n_customers,
          SUM(CASE WHEN monetary_label_mature THEN 1 ELSE 0 END) AS n_monetary_mature,
          SUM(CASE WHEN survival_risk_set_eligible THEN 1 ELSE 0 END) AS n_survival_risk,
          SUM(CASE WHEN structured_comparator_eligible THEN 1 ELSE 0 END) AS n_structured
        FROM landmarks.fct_customer_landmarks
        GROUP BY 1, 2
        ORDER BY 1, 2
        """
    )
    out.execute(
        """
        CREATE OR REPLACE TABLE meta.acquisition_cohorts AS
        SELECT
          acquisition_month,
          temporal_partition,
          landmark_days,
          COUNT(*) AS n_records,
          COUNT(DISTINCT msno) AS n_customers,
          SUM(CASE WHEN monetary_label_mature THEN 1 ELSE 0 END) AS n_monetary_mature,
          SUM(CASE WHEN survival_risk_set_eligible THEN 1 ELSE 0 END) AS n_survival_risk,
          SUM(CASE WHEN structured_comparator_eligible THEN 1 ELSE 0 END) AS n_structured
        FROM landmarks.fct_customer_landmarks
        GROUP BY 1, 2, 3
        ORDER BY 1, 2, 3
        """
    )

    # Integrity checks in SQL
    integrity = {}
    integrity["n_fct_rows"] = out.execute(
        "SELECT COUNT(*) FROM landmarks.fct_customer_landmarks"
    ).fetchone()[0]
    integrity["n_fct_customers"] = out.execute(
        "SELECT COUNT(DISTINCT msno) FROM landmarks.fct_customer_landmarks"
    ).fetchone()[0]
    integrity["duplicate_customer_landmark"] = out.execute(
        """
        SELECT COUNT(*) FROM (
          SELECT msno, landmark_days, COUNT(*) c
          FROM landmarks.fct_customer_landmarks
          GROUP BY 1, 2 HAVING COUNT(*) > 1
        )
        """
    ).fetchone()[0]
    integrity["monetary_recon_failures"] = out.execute(
        """
        SELECT COUNT(*) FROM landmarks.fct_customer_landmarks
        WHERE monetary_label_mature
          AND (
            remaining_payments_ntd IS NULL
            OR total_h180_payments_ntd IS NULL
            OR observed_payments_ntd + remaining_payments_ntd
               != total_h180_payments_ntd
          )
        """
    ).fetchone()[0]
    integrity["immature_nonzero_remaining"] = out.execute(
        """
        SELECT COUNT(*) FROM landmarks.fct_customer_landmarks
        WHERE NOT monetary_label_mature
          AND remaining_payments_ntd IS NOT NULL
        """
    ).fetchone()[0]
    integrity["negative_survival_duration"] = out.execute(
        """
        SELECT COUNT(*) FROM landmarks.fct_customer_landmarks
        WHERE survival_risk_set_eligible
          AND observed_residual_duration_days IS NOT NULL
          AND observed_residual_duration_days < 0
        """
    ).fetchone()[0]
    integrity["zero_calendar_duration_events"] = out.execute(
        """
        SELECT COUNT(*) FROM landmarks.fct_customer_landmarks
        WHERE zero_calendar_duration_event
        """
    ).fetchone()[0]
    integrity["zero_calendar_duration_events_development"] = out.execute(
        """
        SELECT COUNT(*) FROM landmarks.fct_customer_landmarks
        WHERE zero_calendar_duration_event
          AND temporal_partition IN ('initial_train', 'validation')
        """
    ).fetchone()[0]
    integrity["partition_customer_overlap"] = out.execute(
        """
        WITH p AS (
          SELECT DISTINCT msno, temporal_partition
          FROM landmarks.fct_customer_landmarks
          WHERE temporal_partition IN ('initial_train', 'validation', 'held_out')
        )
        SELECT COUNT(*) FROM (
          SELECT msno FROM p GROUP BY 1 HAVING COUNT(DISTINCT temporal_partition) > 1
        )
        """
    ).fetchone()[0]

    # Identical monetary evaluation customers across landmarks
    mon_l30 = monetary_eval_customers[30]
    mon_l60 = monetary_eval_customers.get(60, set())
    integrity["monetary_eval_customers_l30"] = len(mon_l30)
    integrity["monetary_eval_customers_l60"] = len(mon_l60)
    integrity["monetary_eval_symmetric_difference"] = len(mon_l30.symmetric_difference(mon_l60))

    # Export aggregate partition tables
    part_df = out.execute("SELECT * FROM meta.temporal_partitions").df()
    cohort_df = out.execute("SELECT * FROM meta.acquisition_cohorts").df()
    part_df.to_parquet(cfg.interim_dir / "meta_temporal_partitions.parquet", index=False)
    cohort_df.to_parquet(cfg.interim_dir / "meta_acquisition_cohorts.parquet", index=False)

    # Feature missingness summary
    feature_missingness = {
        col: {
            "n_null": int(feature_nulls[col]["null"]),
            "n_non_null": int(feature_nulls[col]["non_null"]),
            "null_rate": (
                feature_nulls[col]["null"]
                / max(feature_nulls[col]["null"] + feature_nulls[col]["non_null"], 1)
            ),
        }
        for col in FEATURE_COLUMNS
    }

    # Load M1.B sensitivity for L30; report L60 from this run.
    m1b_sens_path = cfg.m1b_artifacts_dir / "same_day_sensitivity.json"
    m1b_sens = {}
    if m1b_sens_path.exists():
        m1b_sens = json.loads(m1b_sens_path.read_text(encoding="utf-8"))

    same_day_diag = {
        "note": (
            "Uses existing primary/alternative same-day policies only; "
            "no additional ordering policies."
        ),
        "n_customers_with_same_day_multi_events": same_day_checked,
        "survival_risk_eligibility_changed_by_landmark": {
            str(L): same_day_l_elig_changed[L] for L in cfg.landmarks_days
        },
        "m1b_existing_outputs": {
            "l30_first_episode_active_eligibility_changed": m1b_sens.get(
                "n_l30_first_episode_active_eligibility_changed"
            ),
            "monthly_plan_structured_eligibility_changed": m1b_sens.get(
                "n_monthly_plan_structured_eligibility_changed"
            ),
            "l60_first_episode_active_not_separately_exported_in_m1b": True,
        },
    }

    remaining_decomp = {
        "definition": (
            "Remaining H180 recorded eligible payments by observable landmark state "
            "among monetary-mature development cohorts (initial_train ∪ validation)."
        ),
        "by_landmark": {
            str(L): {
                "remaining_ntd_by_state": dict(remaining_by_state_dev[L]),
                "n_customers_by_state": dict(remaining_n_by_state_dev[L]),
            }
            for L in cfg.landmarks_days
        },
    }

    diagnostics = {
        "n_population_c_customers": n_customers,
        "n_landmark_records": n_rows,
        "landmarks_days": cfg.landmarks_days,
        "eligibility_by_landmark": {
            str(L): dict(elig[L]) for L in cfg.landmarks_days
        },
        "landmark_state_counts": {
            str(L): dict(by_landmark_state[L]) for L in cfg.landmarks_days
        },
        "partition_record_counts": dict(partition_counts),
        "partition_by_landmark": {
            k: dict(v) for k, v in partition_landmark.items()
        },
        "survival_outcome_quality_by_landmark": {
            str(L): dict(survival_outcome_quality[L]) for L in cfg.landmarks_days
        },
        "structured_comparator_by_partition": part_df.to_dict(orient="records"),
        "post_churn_remaining_decomposition_dev": remaining_decomp,
        "same_day_ordering_sensitivity": same_day_diag,
        "feature_missingness": feature_missingness,
        "integrity": integrity,
        "m1a_invariants_verified": m1a_inv,
        "m1b_reconciliation": {
            "expected_h180_monetary_mature": cfg.m1b_invariants[
                "n_h180_monetary_mature"
            ],
            "observed_h180_monetary_mature_customers": len(mon_l30),
            "expected_l30_reactivated": cfg.m1b_invariants["l30_reactivated_all_pop_c"],
            "observed_l30_reactivated": by_landmark_state[30].get("reactivated", 0),
            "expected_acquisition_anchor_unresolved": cfg.m1b_invariants[
                "n_acquisition_anchor_unresolved"
            ],
        },
        "churned_or_grace_or_reactivated_rows_kept_in_mature_money": n_churned_kept_in_money,
        "protocol": proto.to_dict(),
    }

    _write_json(cfg.artifacts_dir / "landmark_population_diagnostics.json", {
        "eligibility_by_landmark": diagnostics["eligibility_by_landmark"],
        "landmark_state_counts": diagnostics["landmark_state_counts"],
        "n_population_c_customers": n_customers,
        "n_landmark_records": n_rows,
    })
    _write_json(
        cfg.artifacts_dir / "partition_and_cohort_diagnostics.json",
        {
            "partition_record_counts": diagnostics["partition_record_counts"],
            "partition_by_landmark": diagnostics["partition_by_landmark"],
            "structured_comparator_by_partition": diagnostics[
                "structured_comparator_by_partition"
            ],
        },
    )
    # Development (train ∪ validation) survival ascertainment summary.
    dev_surv = out.execute(
        """
        SELECT
          landmark_days,
          SUM(CASE WHEN survival_risk_set_eligible THEN 1 ELSE 0 END) AS n_risk,
          SUM(CASE WHEN structured_comparator_eligible THEN 1 ELSE 0 END) AS n_structured,
          SUM(CASE WHEN expire_equals_landmark AND survival_risk_set_eligible
                   THEN 1 ELSE 0 END) AS n_expire_eq_landmark,
          SUM(CASE WHEN zero_calendar_duration_event THEN 1 ELSE 0 END) AS n_zero_cal_event,
          SUM(CASE WHEN outcome_quality = 'confirmed_event' THEN 1 ELSE 0 END) AS n_confirmed,
          SUM(CASE WHEN outcome_quality = 'censored_event_free' THEN 1 ELSE 0 END) AS n_censored,
          SUM(CASE WHEN outcome_quality = 'unconfirmed_effective_churn' THEN 1 ELSE 0 END)
            AS n_unconfirmed_censored,
          SUM(CASE WHEN outcome_quality LIKE 'excluded%' THEN 1 ELSE 0 END) AS n_excluded,
          SUM(CASE WHEN outcome_quality = 'unresolved_or_incomplete_grace' THEN 1 ELSE 0 END)
            AS n_unresolved
        FROM landmarks.fct_customer_landmarks
        WHERE temporal_partition IN ('initial_train', 'validation')
        GROUP BY 1
        ORDER BY 1
        """
    ).df()

    _write_json(
        cfg.artifacts_dir / "survival_risk_diagnostics.json",
        {
            "ascertainment_contract": {
                "observation_cutoff_C": proto.observation_cutoff().isoformat(),
                "effective_event_cutoff": proto.effective_event_cutoff().isoformat(),
                "rule": (
                    "Confirmed event ascertainable iff confirmation_date <= C; "
                    "equivalently effective_event_date <= C - 30. "
                    "Prior M1.C build incorrectly required confirmation_date <= C - 30."
                ),
            },
            "eligibility_by_landmark": {
                str(L): {
                    "survival_risk": elig[L]["survival_risk"],
                    "expire_equals_landmark_in_risk_set": elig[L][
                        "expire_equals_landmark_in_risk_set"
                    ],
                    "structured": elig[L]["structured"],
                }
                for L in cfg.landmarks_days
            },
            "outcome_quality_by_landmark": diagnostics[
                "survival_outcome_quality_by_landmark"
            ],
            "development_train_validation": dev_surv.to_dict(orient="records"),
            "zero_calendar_duration_events": {
                "all": integrity["zero_calendar_duration_events"],
                "development": integrity["zero_calendar_duration_events_development"],
                "note": (
                    "Calendar residual duration 0 when effective churn falls on the "
                    "landmark; M3 must use a consistent model-specific time encoding."
                ),
            },
        },
    )
    _write_json(
        cfg.artifacts_dir / "monetary_diagnostics.json",
        {
            "monetary_eval_customers_l30": len(mon_l30),
            "monetary_eval_customers_l60": len(mon_l60),
            "identical_across_landmarks": len(mon_l30.symmetric_difference(mon_l60))
            == 0,
            "post_churn_remaining_decomposition_dev": remaining_decomp,
            "integrity_subset": {
                k: integrity[k]
                for k in (
                    "monetary_recon_failures",
                    "immature_nonzero_remaining",
                    "monetary_eval_symmetric_difference",
                )
            },
        },
    )
    _write_json(
        cfg.artifacts_dir / "feature_missingness.json", feature_missingness
    )
    _write_json(
        cfg.artifacts_dir / "feature_catalog.json", FEATURE_CATALOG
    )
    _write_json(
        cfg.artifacts_dir / "same_day_sensitivity_landmarks.json", same_day_diag
    )
    _write_json(cfg.artifacts_dir / "integrity_checks.json", integrity)
    _write_json(
        cfg.artifacts_dir / "entity_contract.json",
        {
            "fct_customer_landmarks": {
                "grain": "one row per (msno, landmark_days)",
                "keys": ["msno", "landmark_days"],
                "contains": "eligibility flags, features, monetary labels, survival fields",
            },
            "mart_clv_landmarks": {
                "grain": "one row per (msno, landmark_days)",
                "keys": ["msno", "landmark_days"],
                "features": FEATURE_COLUMNS,
                "labels": CLV_LABEL_COLUMNS,
                "model_dependency": "M4 direct payment / baseline / structured comparison",
            },
            "mart_survival_landmarks": {
                "grain": "one row per (msno, landmark_days)",
                "keys": ["msno", "landmark_days"],
                "features": FEATURE_COLUMNS,
                "labels": SURVIVAL_COLUMNS,
                "model_dependency": "M3 survival models; structured CLV uses risk set ∩ monthly plan",
            },
            "meta.temporal_partitions": {
                "grain": "partition × landmark",
                "role": "experimental split metadata",
            },
            "meta.acquisition_cohorts": {
                "grain": "acquisition_month × partition × landmark",
                "role": "cohort-level analysis scaffolding",
            },
            "customer_level_policy": "local only; not published",
        },
    )

    wall = round(time.perf_counter() - t0, 3)
    summary = {
        "started_at_utc": started,
        "finished_at_utc": _utc_now(),
        "wall_seconds": wall,
        "n_population_c": n_customers,
        "n_landmark_records": n_rows,
        "duckdb_path": str(cfg.duckdb_path),
        "n_parquet_parts": len(part_paths),
        "integrity": integrity,
        "eligibility_by_landmark": diagnostics["eligibility_by_landmark"],
        "m1b_reconciliation": diagnostics["m1b_reconciliation"],
        "protocol_name": proto.name,
    }
    _write_json(cfg.artifacts_dir / "m1c_run_summary.json", summary)
    _write_json(cfg.artifacts_dir / "m1c_diagnostics.json", diagnostics)

    out.close()
    return summary
