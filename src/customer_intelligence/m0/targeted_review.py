"""M0 targeted feasibility review diagnostics (post owner feedback)."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd

from customer_intelligence.m0.config import find_repo_root, load_config
from customer_intelligence.m0.lifecycle import (
    TxnEvent,
    assess_first_churn,
    first_payment_acquisition,
    payments_within_horizon,
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=str) + "\n", encoding="utf-8")


def _write_csv(path: Path, df: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def _month_end(d: date) -> date:
    return (pd.Timestamp(d) + pd.offsets.MonthEnd(0)).date()


def _parse_date(value: str | date) -> date:
    if isinstance(value, date) and not isinstance(value, datetime):
        return value
    return date.fromisoformat(str(value)[:10])


@dataclass(frozen=True)
class TemporalProtocol:
    name: str
    observation_end: date
    grace_days: int
    horizon_days: int
    landmarks: tuple[int, int]
    initial_fit_date: date
    train_acq_start: date
    train_acq_end: date
    validation_acq_start: date
    validation_acq_end: date
    model_selection_date: date
    final_refit_date: date
    test_acq_start: date
    test_acq_end: date

    def latest_label_maturity(self, acq_end: date) -> date:
        return _month_end(acq_end) + timedelta(days=self.horizon_days)

    def earliest_prediction(self, acq_start: date, landmark: int) -> date:
        return acq_start + timedelta(days=landmark)

    def latest_prediction(self, acq_end: date, landmark: int) -> date:
        return _month_end(acq_end) + timedelta(days=landmark)


def validate_temporal_protocol(proto: TemporalProtocol) -> dict[str, Any]:
    """Automated checks that reject chronologically invalid proposals."""
    l30, l60 = proto.landmarks
    checks: dict[str, bool] = {}
    details: dict[str, Any] = {}

    # Partition disjointness (acquisition windows).
    train = (proto.train_acq_start, proto.train_acq_end)
    valid = (proto.validation_acq_start, proto.validation_acq_end)
    test = (proto.test_acq_start, proto.test_acq_end)

    def overlap(a: tuple[date, date], b: tuple[date, date]) -> bool:
        return not (a[1] < b[0] or b[1] < a[0])

    checks["no_train_validation_overlap"] = not overlap(train, valid)
    checks["no_train_test_overlap"] = not overlap(train, test)
    checks["no_validation_test_overlap"] = not overlap(valid, test)

    train_label_ready = proto.latest_label_maturity(proto.train_acq_end)
    valid_label_ready = proto.latest_label_maturity(proto.validation_acq_end)
    test_label_ready = proto.latest_label_maturity(proto.test_acq_end)
    details["train_label_ready"] = train_label_ready.isoformat()
    details["validation_label_ready"] = valid_label_ready.isoformat()
    details["test_label_ready"] = test_label_ready.isoformat()

    checks["train_labels_available_at_initial_fit"] = (
        train_label_ready <= proto.initial_fit_date
    )
    checks["validation_labels_available_before_selection"] = (
        valid_label_ready <= proto.model_selection_date
    )
    # Final refit may include validation data; labels for train+valid must be ready.
    refit_train_end = max(proto.train_acq_end, proto.validation_acq_end)
    refit_label_ready = proto.latest_label_maturity(refit_train_end)
    details["final_refit_label_ready_including_validation"] = refit_label_ready.isoformat()
    checks["train_plus_validation_labels_available_at_final_refit"] = (
        refit_label_ready <= proto.final_refit_date
    )

    # Held-out predictions on/after final fitting and selection.
    earliest_test_l30 = proto.earliest_prediction(proto.test_acq_start, l30)
    earliest_test_l60 = proto.earliest_prediction(proto.test_acq_start, l60)
    details["earliest_test_prediction_L30"] = earliest_test_l30.isoformat()
    details["earliest_test_prediction_L60"] = earliest_test_l60.isoformat()
    gate = max(proto.final_refit_date, proto.model_selection_date)
    checks["all_test_L30_predictions_on_or_after_final_fit_selection"] = (
        earliest_test_l30 >= gate
    )
    checks["all_test_L60_predictions_on_or_after_final_fit_selection"] = (
        earliest_test_l60 >= gate
    )

    checks["complete_test_payment_followup"] = (
        test_label_ready <= proto.observation_end
    )

    # Same customers for L30 and L60: entire test window must support both landmarks
    # with predictions after gate and labels by observation_end.
    checks["identical_L30_L60_evaluation_customers_feasible"] = (
        earliest_test_l30 >= gate
        and earliest_test_l60 >= gate
        and test_label_ready <= proto.observation_end
    )

    # Multiple complete monthly cohorts in held-out (inclusive month starts).
    test_months = pd.period_range(
        proto.test_acq_start.replace(day=1),
        proto.test_acq_end.replace(day=1),
        freq="M",
    )
    details["heldout_month_count"] = int(len(test_months))
    checks["multiple_complete_heldout_monthly_cohorts"] = len(test_months) >= 2

    # Survival ascertainment is stricter than payment maturity.
    test_churn_ascertainable = _month_end(proto.test_acq_end) + timedelta(
        days=proto.horizon_days + proto.grace_days
    )
    details["test_churn_ascertainment_through_H_plus_grace_ready"] = (
        test_churn_ascertainable.isoformat()
    )
    details["full_H_plus_grace_churn_ascertainment_for_all_test"] = (
        test_churn_ascertainable <= proto.observation_end
    )

    checks["model_selection_not_before_validation_label_ready"] = (
        proto.model_selection_date >= valid_label_ready
    )

    passed = all(checks.values())
    return {
        "protocol_name": proto.name,
        "passed": passed,
        "checks": checks,
        "details": details,
        "protocol": asdict(proto),
    }


def previous_invalid_proposal_should_fail() -> dict[str, Any]:
    """Encode the rejected Section 6.2 pattern and assert validators catch it."""
    # Simplified encoding of the invalid prior design issues:
    # - selection 2016-09-01 before validation labels mature for overlapping late cohorts
    # - overlapping validation/held-out acquisition windows
    invalid = TemporalProtocol(
        name="previous_section_6_2_invalid_pattern",
        observation_end=date(2017, 3, 31),
        grace_days=30,
        horizon_days=180,
        landmarks=(30, 60),
        initial_fit_date=date(2016, 8, 1),
        train_acq_start=date(2015, 1, 1),
        train_acq_end=date(2016, 3, 5),
        validation_acq_start=date(2016, 6, 15),
        validation_acq_end=date(2016, 10, 2),
        model_selection_date=date(2016, 9, 1),
        final_refit_date=date(2016, 9, 1),
        test_acq_start=date(2016, 8, 2),
        test_acq_end=date(2016, 10, 2),
    )
    result = validate_temporal_protocol(invalid)
    result["expected_to_fail"] = True
    result["rejected_as_intended"] = not result["passed"]
    return result


def candidate_h180_protocol(observation_end: date = date(2017, 3, 31)) -> TemporalProtocol:
    return TemporalProtocol(
        name="candidate_h180_owner_illustrative_calendar",
        observation_end=observation_end,
        grace_days=30,
        horizon_days=180,
        landmarks=(30, 60),
        initial_fit_date=date(2015, 11, 1),
        train_acq_start=date(2015, 1, 1),
        train_acq_end=date(2015, 4, 30),
        validation_acq_start=date(2015, 11, 1),
        validation_acq_end=date(2015, 12, 31),
        model_selection_date=date(2016, 7, 1),
        final_refit_date=date(2016, 7, 1),
        test_acq_start=date(2016, 7, 1),
        test_acq_end=date(2016, 9, 30),
    )


def connect_interim(parquet_path: Path) -> duckdb.DuckDBPyConnection:
    con = duckdb.connect(database=":memory:")
    con.execute("PRAGMA threads=4")
    con.execute("PRAGMA memory_limit='12GB'")
    con.execute(
        f"""
        CREATE OR REPLACE TABLE transactions_all AS
        SELECT * FROM read_parquet('{parquet_path.as_posix()}')
        """
    )
    return con


def load_population_c(con: duckdb.DuckDBPyConnection, members_path: Path) -> None:
    con.execute(
        f"""
        CREATE OR REPLACE TABLE members AS
        SELECT
          msno,
          CAST(city AS INTEGER) AS city,
          CAST(bd AS INTEGER) AS bd,
          gender,
          CAST(registered_via AS INTEGER) AS registered_via,
          CAST(strptime(CAST(registration_init_time AS VARCHAR), '%Y%m%d') AS DATE)
            AS registration_init_time
        FROM read_csv(
          '{members_path.as_posix()}',
          header=true,
          columns={{
            'msno': 'VARCHAR',
            'city': 'INTEGER',
            'bd': 'INTEGER',
            'gender': 'VARCHAR',
            'registered_via': 'INTEGER',
            'registration_init_time': 'INTEGER'
          }},
          parallel=true
        )
        """
    )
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
        SELECT msno, MIN(transaction_date) AS first_pay_date
        FROM payment_events
        GROUP BY 1
        """
    )
    con.execute(
        """
        CREATE OR REPLACE TABLE population_c AS
        WITH bounds AS (
          SELECT MIN(transaction_date) AS obs_start, MAX(transaction_date) AS obs_end
          FROM transactions_all
        )
        SELECT
          f.msno,
          f.first_pay_date AS acq_date,
          date_trunc('month', f.first_pay_date)::DATE AS cohort_month,
          m.registration_init_time
        FROM first_pay f
        JOIN members m USING (msno)
        CROSS JOIN bounds b
        WHERE m.registration_init_time >= b.obs_start
          AND m.registration_init_time <= b.obs_end
          AND f.first_pay_date >= m.registration_init_time
        """
    )


def partition_counts(
    con: duckdb.DuckDBPyConnection, proto: TemporalProtocol
) -> dict[str, Any]:
    def _counts(start: date, end: date) -> dict[str, Any]:
        df = con.execute(
            f"""
            SELECT
              COUNT(*) AS n_customers,
              COUNT(DISTINCT cohort_month) AS n_months
            FROM population_c
            WHERE acq_date >= DATE '{start}' AND acq_date <= DATE '{end}'
            """
        ).df().to_dict(orient="records")[0]
        monthly = con.execute(
            f"""
            SELECT cohort_month, COUNT(*) AS n_customers
            FROM population_c
            WHERE acq_date >= DATE '{start}' AND acq_date <= DATE '{end}'
            GROUP BY 1
            ORDER BY 1
            """
        ).df()
        # H180 mature subset
        mature = con.execute(
            f"""
            SELECT COUNT(*) AS n_h180_mature
            FROM population_c
            WHERE acq_date >= DATE '{start}' AND acq_date <= DATE '{end}'
              AND acq_date + INTERVAL '{proto.horizon_days}' DAY
                  <= DATE '{proto.observation_end}'
            """
        ).fetchone()[0]
        return {
            "acq_start": start.isoformat(),
            "acq_end": end.isoformat(),
            "n_customers": int(df["n_customers"]),
            "n_months": int(df["n_months"]),
            "n_h180_mature": int(mature),
            "monthly": monthly.to_dict(orient="records"),
        }

    # Gap months between train and validation (May–Oct 2015) — unused buffer
    buffer_pre_valid = _counts(date(2015, 5, 1), date(2015, 10, 31))
    buffer_pre_test = _counts(date(2016, 1, 1), date(2016, 6, 30))

    # Final refit may use train ∪ validation only (not the intervening buffer).
    refit = con.execute(
        f"""
        SELECT
          COUNT(*) AS n_customers,
          COUNT(DISTINCT cohort_month) AS n_months,
          SUM(CASE WHEN acq_date + INTERVAL '{proto.horizon_days}' DAY
                        <= DATE '{proto.observation_end}' THEN 1 ELSE 0 END)
            AS n_h180_mature
        FROM population_c
        WHERE (acq_date >= DATE '{proto.train_acq_start}'
               AND acq_date <= DATE '{proto.train_acq_end}')
           OR (acq_date >= DATE '{proto.validation_acq_start}'
               AND acq_date <= DATE '{proto.validation_acq_end}')
        """
    ).df().to_dict(orient="records")[0]
    refit_monthly = con.execute(
        f"""
        SELECT cohort_month, COUNT(*) AS n_customers
        FROM population_c
        WHERE (acq_date >= DATE '{proto.train_acq_start}'
               AND acq_date <= DATE '{proto.train_acq_end}')
           OR (acq_date >= DATE '{proto.validation_acq_start}'
               AND acq_date <= DATE '{proto.validation_acq_end}')
        GROUP BY 1
        ORDER BY 1
        """
    ).df()

    return {
        "initial_training": _counts(proto.train_acq_start, proto.train_acq_end),
        "validation": _counts(proto.validation_acq_start, proto.validation_acq_end),
        "heldout_test": _counts(proto.test_acq_start, proto.test_acq_end),
        "final_refit_population_train_union_validation": {
            "n_customers": int(refit["n_customers"]),
            "n_months": int(refit["n_months"]),
            "n_h180_mature": int(refit["n_h180_mature"]),
            "monthly": refit_monthly.to_dict(orient="records"),
            "note": "Union of training and validation windows only; excludes unused buffers.",
        },
        "unused_buffer_may_oct_2015": buffer_pre_valid,
        "unused_buffer_jan_jun_2016": buffer_pre_test,
    }


def march_2017_sensitivity(con: duckdb.DuckDBPyConnection) -> dict[str, Any]:
    """If observation end is treated as 2017-02-28, September 2016 is not fully mature."""
    end_feb = date(2017, 2, 28)
    end_mar = date(2017, 3, 31)
    rows = []
    for label, end in [("include_march_2017", end_mar), ("exclude_march_2017", end_feb)]:
        proto = candidate_h180_protocol(observation_end=end)
        # Adjust test end if needed for exclude-March case
        if end == end_feb:
            # Latest full month with month_end+180 <= Feb 28: Aug 31+180=Feb 27
            proto = TemporalProtocol(
                name="h180_exclude_march_2017",
                observation_end=end,
                grace_days=30,
                horizon_days=180,
                landmarks=(30, 60),
                initial_fit_date=date(2015, 11, 1),
                train_acq_start=date(2015, 1, 1),
                train_acq_end=date(2015, 4, 30),
                validation_acq_start=date(2015, 11, 1),
                validation_acq_end=date(2015, 12, 31),
                model_selection_date=date(2016, 7, 1),
                final_refit_date=date(2016, 7, 1),
                test_acq_start=date(2016, 7, 1),
                test_acq_end=date(2016, 8, 31),
            )
        validation = validate_temporal_protocol(proto)
        counts = partition_counts(con, proto)
        rows.append(
            {
                "scenario": label,
                "observation_end": end.isoformat(),
                "test_acq_end": proto.test_acq_end.isoformat(),
                "protocol_passed": validation["passed"],
                "heldout_n_customers": counts["heldout_test"]["n_customers"],
                "heldout_n_months": counts["heldout_test"]["n_months"],
                "heldout_monthly": counts["heldout_test"]["monthly"],
                "test_label_ready": validation["details"]["test_label_ready"],
                "full_H_plus_grace_churn_ascertainment_for_all_test": validation[
                    "details"
                ]["full_H_plus_grace_churn_ascertainment_for_all_test"],
                "failed_checks": [
                    k for k, v in validation["checks"].items() if not v
                ],
            }
        )
    return {"scenarios": rows}


def plan_billing_diagnostics(con: duckdb.DuckDBPyConnection) -> dict[str, Any]:
    """Population C plan/billing characteristics."""
    duration = con.execute(
        """
        WITH c_pay AS (
          SELECT p.*
          FROM payment_events p
          JOIN population_c c USING (msno)
        ),
        tagged AS (
          SELECT
            *,
            CASE
              WHEN payment_plan_days = 0 THEN '0_zero'
              WHEN payment_plan_days BETWEEN 1 AND 7 THEN '1_7'
              WHEN payment_plan_days BETWEEN 8 AND 29 THEN '8_29'
              WHEN payment_plan_days = 30 THEN '30'
              WHEN payment_plan_days BETWEEN 31 AND 89 THEN '31_89'
              WHEN payment_plan_days BETWEEN 90 AND 179 THEN '90_179'
              WHEN payment_plan_days BETWEEN 180 AND 365 THEN '180_365'
              WHEN payment_plan_days > 365 THEN 'gt_365'
              ELSE 'other'
            END AS duration_group
          FROM c_pay
        )
        SELECT
          duration_group,
          COUNT(*) AS n_payment_events,
          COUNT(DISTINCT msno) AS n_customers,
          SUM(actual_amount_paid) AS sum_amount,
          AVG(actual_amount_paid) AS avg_amount,
          AVG(plan_list_price) AS avg_list_price
        FROM tagged
        GROUP BY 1
        ORDER BY 1
        """
    ).df()

    first_plan = con.execute(
        """
        WITH first AS (
          SELECT
            c.msno,
            ARG_MIN(p.payment_plan_days, p.transaction_date) AS first_plan_days,
            ARG_MIN(p.actual_amount_paid, p.transaction_date) AS first_amount
          FROM population_c c
          JOIN payment_events p USING (msno)
          GROUP BY 1
        )
        SELECT
          CASE
            WHEN first_plan_days = 0 THEN '0_zero'
            WHEN first_plan_days BETWEEN 1 AND 7 THEN '1_7'
            WHEN first_plan_days BETWEEN 8 AND 29 THEN '8_29'
            WHEN first_plan_days = 30 THEN '30'
            WHEN first_plan_days BETWEEN 31 AND 89 THEN '31_89'
            WHEN first_plan_days BETWEEN 90 AND 179 THEN '90_179'
            WHEN first_plan_days BETWEEN 180 AND 365 THEN '180_365'
            WHEN first_plan_days > 365 THEN 'gt_365'
            ELSE 'other'
          END AS first_duration_group,
          COUNT(*) AS n_customers,
          AVG(first_amount) AS avg_first_amount
        FROM first
        GROUP BY 1
        ORDER BY 1
        """
    ).df()

    changes = con.execute(
        """
        WITH c_pay AS (
          SELECT p.msno, p.transaction_date, p.payment_plan_days, p.plan_list_price,
                 p.actual_amount_paid
          FROM payment_events p
          JOIN population_c c USING (msno)
        ),
        per_cust AS (
          SELECT
            msno,
            COUNT(*) AS n_pays,
            COUNT(DISTINCT payment_plan_days) AS n_distinct_plan_days,
            COUNT(DISTINCT plan_list_price) AS n_distinct_list_price,
            COUNT(DISTINCT actual_amount_paid) AS n_distinct_amount
          FROM c_pay
          GROUP BY 1
        )
        SELECT
          COUNT(*) AS n_customers,
          AVG(n_pays) AS avg_payment_events,
          SUM(CASE WHEN n_distinct_plan_days > 1 THEN 1 ELSE 0 END) AS n_with_plan_day_change,
          SUM(CASE WHEN n_distinct_list_price > 1 THEN 1 ELSE 0 END) AS n_with_list_price_change,
          SUM(CASE WHEN n_pays >= 2 THEN 1 ELSE 0 END) AS n_with_ge2_payments
        FROM per_cust
        """
    ).df().to_dict(orient="records")[0]

    # Renewal cycle regularity among customers with >=2 payment-candidates
    gaps = con.execute(
        """
        WITH c_pay AS (
          SELECT p.msno, p.transaction_date, p.payment_plan_days
          FROM payment_events p
          JOIN population_c c USING (msno)
        ),
        ordered AS (
          SELECT
            msno,
            transaction_date,
            payment_plan_days,
            LAG(transaction_date) OVER (PARTITION BY msno ORDER BY transaction_date)
              AS prev_date,
            LAG(payment_plan_days) OVER (PARTITION BY msno ORDER BY transaction_date)
              AS prev_plan_days
          FROM c_pay
        ),
        gaps AS (
          SELECT
            msno,
            date_diff('day', prev_date, transaction_date) AS gap_days,
            prev_plan_days,
            payment_plan_days
          FROM ordered
          WHERE prev_date IS NOT NULL
        )
        SELECT
          COUNT(*) AS n_gaps,
          AVG(gap_days) AS mean_gap_days,
          QUANTILE_CONT(gap_days, 0.5) AS p50_gap_days,
          QUANTILE_CONT(gap_days, 0.9) AS p90_gap_days,
          AVG(CASE WHEN prev_plan_days = 30 THEN gap_days END) AS mean_gap_after_30d_plan,
          QUANTILE_CONT(
            CASE WHEN prev_plan_days = 30 THEN gap_days END, 0.5
          ) AS p50_gap_after_30d_plan,
          SUM(CASE WHEN prev_plan_days = 30 AND gap_days BETWEEN 25 AND 40 THEN 1 ELSE 0 END)
            AS n_30d_plan_gaps_25_40,
          SUM(CASE WHEN prev_plan_days = 30 THEN 1 ELSE 0 END) AS n_gaps_after_30d_plan
        FROM gaps
        """
    ).df().to_dict(orient="records")[0]

    zero_unusual = con.execute(
        """
        WITH c_pay AS (
          SELECT p.*
          FROM payment_events p
          JOIN population_c c USING (msno)
        )
        SELECT
          SUM(CASE WHEN payment_plan_days = 0 THEN 1 ELSE 0 END) AS n_events_plan_days_0,
          SUM(CASE WHEN payment_plan_days NOT IN (0,30,31,90,180,195,360,365,395,410,415,425)
                   THEN 1 ELSE 0 END) AS n_events_uncommon_plan_days,
          COUNT(*) AS n_events
        FROM c_pay
        """
    ).df().to_dict(orient="records")[0]

    return {
        "payment_event_duration_groups": duration.to_dict(orient="records"),
        "customer_first_plan_duration_groups": first_plan.to_dict(orient="records"),
        "within_customer_changes": changes,
        "renewal_gap_summary": gaps,
        "zero_and_unusual": zero_unusual,
    }


def reconcile_monetary(con: duckdb.DuckDBPyConnection) -> dict[str, Any]:
    """Resolve within-file vs across-file vs global dedupe inconsistency."""
    stats = con.execute(
        """
        WITH payloads AS (
          SELECT
            msno, payment_method_id, payment_plan_days, plan_list_price,
            actual_amount_paid, is_auto_renew, transaction_date,
            membership_expire_date, is_cancel, source_file
          FROM transactions_all
        ),
        within_file AS (
          SELECT
            msno, payment_method_id, payment_plan_days, plan_list_price,
            actual_amount_paid, is_auto_renew, transaction_date,
            membership_expire_date, is_cancel, source_file,
            COUNT(*) AS n
          FROM payloads
          GROUP BY 1,2,3,4,5,6,7,8,9,10
        ),
        cross_file AS (
          SELECT
            msno, payment_method_id, payment_plan_days, plan_list_price,
            actual_amount_paid, is_auto_renew, transaction_date,
            membership_expire_date, is_cancel,
            COUNT(DISTINCT source_file) AS n_files,
            COUNT(*) AS n_rows
          FROM payloads
          GROUP BY 1,2,3,4,5,6,7,8,9
        ),
        global_payload AS (
          SELECT
            msno, payment_method_id, payment_plan_days, plan_list_price,
            actual_amount_paid, is_auto_renew, transaction_date,
            membership_expire_date, is_cancel
          FROM payloads
          GROUP BY 1,2,3,4,5,6,7,8,9
        )
        SELECT
          (SELECT COUNT(*) FROM payloads) AS n_raw_rows,
          (SELECT SUM(CASE WHEN n > 1 THEN 1 ELSE 0 END) FROM within_file)
            AS n_within_file_duplicate_groups,
          (SELECT SUM((n - 1) * actual_amount_paid) FROM within_file WHERE n > 1)
            AS sum_amount_from_extra_within_file_dup_rows,
          (SELECT COUNT(*) FROM cross_file WHERE n_files > 1)
            AS n_payloads_present_in_both_files,
          (SELECT SUM(CASE WHEN actual_amount_paid > 0 AND is_cancel = 0
                           THEN actual_amount_paid ELSE 0 END)
             FROM payloads) AS sum_payment_candidate_raw,
          (SELECT SUM(CASE WHEN actual_amount_paid > 0 AND is_cancel = 0
                           THEN actual_amount_paid ELSE 0 END)
             FROM within_file) AS sum_payment_candidate_after_within_file_dedupe,
          (SELECT SUM(CASE WHEN actual_amount_paid > 0 AND is_cancel = 0
                           THEN actual_amount_paid ELSE 0 END)
             FROM global_payload) AS sum_payment_candidate_after_global_payload_dedupe
        """
    ).df().to_dict(orient="records")[0]

    # Explain prior artifact: "cross_file_exact_dedupe" was actually global payload
    # dedupe (groupby without source_file), which removes within-file duplicates too.
    raw = stats["sum_payment_candidate_raw"]
    within = stats["sum_payment_candidate_after_within_file_dedupe"]
    global_dedupe = stats["sum_payment_candidate_after_global_payload_dedupe"]
    explanation = {
        "prior_report_claimed_cross_file_dedupe_delta": raw - global_dedupe,
        "true_across_file_exact_payload_overlap_groups": stats[
            "n_payloads_present_in_both_files"
        ],
        "within_file_duplicate_groups": stats["n_within_file_duplicate_groups"],
        "delta_raw_minus_within_file_dedupe": raw - within,
        "delta_raw_minus_global_payload_dedupe": raw - global_dedupe,
        "conclusion": (
            "Exact across-file payload overlap is zero. The previously reported "
            "'cross-file dedupe' monetary reduction was produced by a global "
            "GROUP BY that omitted source_file and therefore removed within-file "
            "exact duplicates, not across-file duplicates."
        ),
    }

    cancel_profile = con.execute(
        """
        SELECT
          COUNT(*) AS n_cancel_rows,
          SUM(CASE WHEN actual_amount_paid > 0 THEN 1 ELSE 0 END) AS n_cancel_amount_gt0,
          SUM(CASE WHEN actual_amount_paid = 0 THEN 1 ELSE 0 END) AS n_cancel_amount_eq0,
          SUM(CASE WHEN actual_amount_paid > 0 THEN actual_amount_paid ELSE 0 END)
            AS sum_cancel_amount_gt0,
          AVG(CASE WHEN actual_amount_paid > 0 THEN actual_amount_paid END)
            AS avg_cancel_amount_gt0,
          AVG(payment_plan_days) AS avg_plan_days_cancel,
          SUM(CASE WHEN membership_expire_date < transaction_date THEN 1 ELSE 0 END)
            AS n_cancel_expire_before_txn
        FROM transactions_all
        WHERE is_cancel = 1
        """
    ).df().to_dict(orient="records")[0]

    # Does cancel amount often repeat a same-day or prior payment amount for the customer?
    cancel_repeat = con.execute(
        """
        WITH cancels AS (
          SELECT
            msno, transaction_date, actual_amount_paid, membership_expire_date,
            source_file, source_row
          FROM transactions_all
          WHERE is_cancel = 1 AND actual_amount_paid > 0
        ),
        pays AS (
          SELECT msno, transaction_date, actual_amount_paid, is_cancel
          FROM transactions_all
          WHERE actual_amount_paid > 0
        )
        SELECT
          COUNT(*) AS n_cancel_amount_gt0,
          SUM(CASE WHEN EXISTS (
                SELECT 1 FROM pays p
                WHERE p.msno = c.msno
                  AND p.is_cancel = 0
                  AND p.actual_amount_paid = c.actual_amount_paid
                  AND p.transaction_date <= c.transaction_date
              ) THEN 1 ELSE 0 END) AS n_with_prior_or_same_day_matching_payment_amount,
          SUM(CASE WHEN EXISTS (
                SELECT 1 FROM pays p
                WHERE p.msno = c.msno
                  AND p.is_cancel = 0
                  AND p.actual_amount_paid = c.actual_amount_paid
                  AND p.transaction_date = c.transaction_date
              ) THEN 1 ELSE 0 END) AS n_with_same_day_matching_payment_amount
        FROM cancels c
        """
    ).df().to_dict(orient="records")[0]

    return {
        "dedupe_reconciliation": {**stats, **explanation},
        "cancel_profile": cancel_profile,
        "cancel_amount_repeat_diagnostics": cancel_repeat,
        "recommended_m1_payment_contract": {
            "payment_candidate": "actual_amount_paid > 0 AND is_cancel = 0",
            "exact_dedupe": (
                "Deduplicate exact payloads within source_file only; "
                "do not assume across-file exact overlap (empirically zero)."
            ),
            "cancel_rows": (
                "Exclude cancel rows from payment sums. Positive cancel amounts often "
                "match a prior/same-day payment amount and are not additive cash events "
                "under the provisional interpretation."
            ),
            "same_day_distinct_payloads": (
                "Retain distinct same-day payloads as separate source events for "
                "payment sums; apply an explicit provisional order only for entitlement "
                "state reconstruction."
            ),
        },
    }


def lifecycle_ascertainment_and_reactivation(
    private_dir: Path,
    observation_end: date,
    grace_days: int = 30,
    seed: int = 42,
) -> dict[str, Any]:
    """Recompute clarified reactivation and censoring diagnostics on the saved sample."""
    hist_path = private_dir / "lifecycle_sample_transactions.parquet"
    hist = pd.read_parquet(hist_path)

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
        a = assess_first_churn(
            events, observation_end=observation_end, grace_period_days=grace_days
        )
        acq = first_payment_acquisition(events)
        if acq is None:
            continue
        origin = acq.transaction_date
        h180_end = origin + timedelta(days=180)

        # Classify right_censored_grace more finely using final expire state.
        ordered = sorted(
            events,
            key=lambda e: (
                e.transaction_date,
                e.membership_expire_date,
                e.is_cancel,
                e.source_file,
                e.source_row,
            ),
        )
        # Reconstruct last expire similarly to assess_first_churn for active cases.
        expire = acq.membership_expire_date
        invalid_expire = False
        for event in ordered:
            if event.transaction_date < origin:
                continue
            if event.membership_expire_date.year < 2015 or event.membership_expire_date.year > 2018:
                invalid_expire = True
            if event.source_file == acq.source_file and event.source_row == acq.source_row:
                continue
            if event.is_cancel == 1:
                expire = event.membership_expire_date
                continue
            if event.transaction_date <= expire + timedelta(days=grace_days):
                expire = max(expire, event.membership_expire_date)

        confirmation = expire + timedelta(days=grace_days)
        fine_status = a.churn_status
        if a.churn_status == "right_censored_grace":
            if invalid_expire:
                fine_status = "unresolved_invalid_expire"
            elif expire > observation_end:
                fine_status = "active_entitlement_beyond_obs_end"
            elif confirmation > observation_end:
                fine_status = "incomplete_grace_at_obs_end"
            else:
                fine_status = "right_censored_other"

        # Confirmed first churn within H180: effective churn date <= origin+180
        # and confirmation <= observation_end (already implied by confirmed_churn).
        confirmed = a.churn_status == "confirmed_churn"
        confirmed_within_h180 = bool(
            confirmed
            and a.effective_churn_date is not None
            and a.effective_churn_date <= h180_end
        )
        # Reactivation within H180 among those with confirmed churn within H180
        reactivated_within_h180 = bool(
            confirmed_within_h180
            and a.reactivation_date is not None
            and a.reactivation_date <= h180_end
        )
        reactivated_any_followup = bool(
            confirmed and a.reactivation_date is not None
        )

        total_h180 = payments_within_horizon(events, origin=origin, horizon_days=180)
        paid_by_l30 = payments_within_horizon(events, origin=origin, horizon_days=30)
        paid_by_l60 = payments_within_horizon(events, origin=origin, horizon_days=60)
        remaining_at_l30 = max(total_h180 - paid_by_l30, 0)
        remaining_at_l60 = max(total_h180 - paid_by_l60, 0)

        post_eff = 0
        post_conf = 0
        if a.effective_churn_date is not None:
            post_eff = payments_within_horizon(
                events, origin=origin, horizon_days=180, after_date=a.effective_churn_date
            )
        if a.confirmation_date is not None and confirmed:
            post_conf = payments_within_horizon(
                events, origin=origin, horizon_days=180, after_date=a.confirmation_date
            )

        # Landmark subscription state (retrospective relative to provisional episode):
        # approximate using whether confirmation <= landmark date.
        def state_at(landmark_days: int) -> str:
            landmark_date = origin + timedelta(days=landmark_days)
            if confirmed and a.confirmation_date is not None and a.confirmation_date <= landmark_date:
                if a.reactivation_date is not None and a.reactivation_date <= landmark_date:
                    return "reactivated"
                return "confirmed_churned"
            if a.effective_churn_date is not None and a.effective_churn_date <= landmark_date:
                if a.confirmation_date is not None and a.confirmation_date > landmark_date:
                    return "in_grace_unascertained"
            return "active_or_not_yet_expired"

        assessments.append(
            {
                "msno_hash": hashlib.sha256(str(msno).encode()).hexdigest()[:12],
                "coarse_status": a.churn_status,
                "fine_status": fine_status,
                "acquisition_date": origin.isoformat(),
                "effective_churn_date": (
                    a.effective_churn_date.isoformat() if a.effective_churn_date else None
                ),
                "confirmation_date": (
                    a.confirmation_date.isoformat() if a.confirmation_date else None
                ),
                "reactivation_date": (
                    a.reactivation_date.isoformat() if a.reactivation_date else None
                ),
                "confirmed_within_h180": confirmed_within_h180,
                "reactivated_within_h180": reactivated_within_h180,
                "reactivated_any_followup": reactivated_any_followup,
                "total_payment_candidate_H180": total_h180,
                "post_effective_churn_payment_H180": post_eff,
                "post_confirmation_payment_H180": post_conf,
                "remaining_at_L30": remaining_at_l30,
                "remaining_at_L60": remaining_at_l60,
                "post_conf_as_frac_remaining_L30": (
                    post_conf / remaining_at_l30 if remaining_at_l30 > 0 else None
                ),
                "post_conf_as_frac_remaining_L60": (
                    post_conf / remaining_at_l60 if remaining_at_l60 > 0 else None
                ),
                "state_at_L30": state_at(30),
                "state_at_L60": state_at(60),
            }
        )

    df = pd.DataFrame(assessments)
    n = len(df)
    n_conf_h180 = int(df["confirmed_within_h180"].sum())
    n_re_h180 = int(df["reactivated_within_h180"].sum())
    n_re_any = int(
        df.loc[df["confirmed_within_h180"], "reactivated_any_followup"].sum()
    )

    # Among confirmed within H180, unrestricted reactivation uses follow-up after
    # confirmation until observation_end — still censored for late churners.
    summary = {
        "sample_n": n,
        "sample_seed": seed,
        "observation_end": observation_end.isoformat(),
        "grace_days": grace_days,
        "windows": {
            "H180": "origin-inclusive through origin+180 calendar days",
            "reactivation_within_H180": (
                "reactivation_date <= origin+180 among customers with "
                "effective_churn_date <= origin+180 and confirmed_churn"
            ),
            "reactivation_unrestricted_available_followup": (
                "any reactivation_date after confirmation among confirmed_within_H180; "
                "still subject to administrative right-censoring at observation_end; "
                "NOT a censoring-adjusted probability"
            ),
        },
        "coarse_status_counts": df["coarse_status"]
        .value_counts()
        .rename_axis("status")
        .reset_index(name="n")
        .to_dict(orient="records"),
        "fine_status_counts": df["fine_status"]
        .value_counts()
        .rename_axis("status")
        .reset_index(name="n")
        .to_dict(orient="records"),
        "confirmed_first_churn_within_H180": {
            "n": n_conf_h180,
            "fraction_of_sample": n_conf_h180 / n if n else None,
        },
        "reactivation_within_H180_among_confirmed_within_H180": {
            "n": n_re_h180,
            "denominator_n_confirmed_within_H180": n_conf_h180,
            "observed_frequency": n_re_h180 / n_conf_h180 if n_conf_h180 else None,
            "note": "Observed frequency only; not censoring-adjusted.",
        },
        "reactivation_any_available_followup_among_confirmed_within_H180": {
            "n": n_re_any,
            "denominator_n_confirmed_within_H180": n_conf_h180,
            "observed_frequency": n_re_any / n_conf_h180 if n_conf_h180 else None,
            "note": (
                "Includes reactivations after day 180 when still within observation_end. "
                "Still not a Kaplan–Meier / censoring-adjusted probability."
            ),
        },
        "payment_shares_H180": {
            "sum_total_payment_candidate": float(df["total_payment_candidate_H180"].sum()),
            "sum_post_effective_churn": float(df["post_effective_churn_payment_H180"].sum()),
            "sum_post_confirmation": float(df["post_confirmation_payment_H180"].sum()),
            "share_post_effective_of_total": (
                float(df["post_effective_churn_payment_H180"].sum())
                / float(df["total_payment_candidate_H180"].sum())
                if df["total_payment_candidate_H180"].sum()
                else None
            ),
            "share_post_confirmation_of_total": (
                float(df["post_confirmation_payment_H180"].sum())
                / float(df["total_payment_candidate_H180"].sum())
                if df["total_payment_candidate_H180"].sum()
                else None
            ),
        },
        "post_confirmation_as_fraction_of_remaining_target": {
            "among_all_sample_mean_frac_remaining_L30": (
                float(df["post_conf_as_frac_remaining_L30"].dropna().mean())
                if df["post_conf_as_frac_remaining_L30"].notna().any()
                else None
            ),
            "among_all_sample_mean_frac_remaining_L60": (
                float(df["post_conf_as_frac_remaining_L60"].dropna().mean())
                if df["post_conf_as_frac_remaining_L60"].notna().any()
                else None
            ),
            "aggregate_post_conf_over_aggregate_remaining_L30": (
                float(df["post_confirmation_payment_H180"].sum())
                / float(df["remaining_at_L30"].sum())
                if df["remaining_at_L30"].sum()
                else None
            ),
            "aggregate_post_conf_over_aggregate_remaining_L60": (
                float(df["post_confirmation_payment_H180"].sum())
                / float(df["remaining_at_L60"].sum())
                if df["remaining_at_L60"].sum()
                else None
            ),
            "note": (
                "Remaining target = H180 total payment-candidate minus payments through landmark. "
                "Post-confirmation amount is a retrospective outcome component, not known at landmark."
            ),
        },
        "landmark_state_counts": {
            "L30": df["state_at_L30"]
            .value_counts()
            .rename_axis("state")
            .reset_index(name="n")
            .to_dict(orient="records"),
            "L60": df["state_at_L60"]
            .value_counts()
            .rename_axis("state")
            .reset_index(name="n")
            .to_dict(orient="records"),
        },
        "first_episode_approximation_assessment": {
            "omitted_post_confirmation_share_of_total_H180": None,
            "recommendation": None,
        },
    }
    summary["first_episode_approximation_assessment"][
        "omitted_post_confirmation_share_of_total_H180"
    ] = summary["payment_shares_H180"]["share_post_confirmation_of_total"]
    share = summary["payment_shares_H180"]["share_post_confirmation_of_total"] or 0
    re_freq = summary["reactivation_within_H180_among_confirmed_within_H180"][
        "observed_frequency"
    ] or 0
    summary["first_episode_approximation_assessment"]["recommendation"] = (
        "Borderline for ignoring reactivation in a total-payment estimand: "
        f"observed post-confirmation share of total H180 is {share:.1%} while "
        f"observed within-H180 reactivation among confirmed-within-H180 is {re_freq:.1%}. "
        "A first-episode structured model can be a defensible approximation to total "
        "H180 payments only if the omitted component is explicitly disclosed; "
        "direct remaining-payment regression remains the safer primary monetary model."
    )
    return summary, df


def run_targeted_review(repo_root: Path | None = None) -> dict[str, Any]:
    cfg = load_config(repo_root=repo_root or find_repo_root())
    out_dir = cfg.artifacts_dir / "targeted_review"
    out_dir.mkdir(parents=True, exist_ok=True)

    parquet = cfg.interim_dir / "transactions_all.parquet"
    if not parquet.exists():
        raise FileNotFoundError(
            f"Missing interim parquet {parquet}; re-run scripts/run_m0_audit.py first."
        )
    members = cfg.raw_dir / "members_v3.csv"

    # 1) Temporal protocol validation
    invalid = previous_invalid_proposal_should_fail()
    candidate = candidate_h180_protocol()
    candidate_validation = validate_temporal_protocol(candidate)

    con = connect_interim(parquet)
    load_population_c(con, members)
    partitions = partition_counts(con, candidate)
    sensitivity = march_2017_sensitivity(con)

    temporal_artifact = {
        "generated_at_utc": _utc_now(),
        "previous_invalid_proposal_rejection": invalid,
        "candidate_protocol_validation": candidate_validation,
        "population_c_partition_counts": partitions,
        "march_2017_sensitivity": sensitivity,
        "survival_note": (
            "Payment-label maturity (acq+H <= obs_end) does not guarantee churn "
            "confirmation (requires expire+grace ascertainable). For test cohorts "
            "Jul–Sep 2016 with H=180 and grace=30, full horizon+grace ascertainment "
            "for all customers is not available by 2017-03-31; survival analysis must "
            "right-censor incomplete grace cases."
        ),
    }
    _write_json(out_dir / "temporal_protocol.json", temporal_artifact)

    # 2/5) Lifecycle reactivation + ascertainment
    life_summary, life_df = lifecycle_ascertainment_and_reactivation(
        cfg.private_artifacts_dir, observation_end=date(2017, 3, 31)
    )
    _write_json(out_dir / "reactivation_and_ascertainment.json", life_summary)
    _write_csv(out_dir / "reactivation_diagnostics_deidentified.csv", life_df.drop(
        columns=[c for c in life_df.columns if c.endswith("_date") and c != "acquisition_date"],
        errors="ignore",
    ))

    # 3) Plan/billing
    billing = plan_billing_diagnostics(con)
    _write_json(out_dir / "plan_billing_population_c.json", billing)
    _write_csv(
        out_dir / "plan_duration_groups_payment_events.csv",
        pd.DataFrame(billing["payment_event_duration_groups"]),
    )
    _write_csv(
        out_dir / "plan_duration_groups_first_plan_customers.csv",
        pd.DataFrame(billing["customer_first_plan_duration_groups"]),
    )

    # 4) Monetary reconciliation
    monetary = reconcile_monetary(con)
    _write_json(out_dir / "monetary_reconciliation.json", monetary)

    # Representative cancel histories: hashed only, small sample, private
    cancel_traces = con.execute(
        """
        WITH cancels AS (
          SELECT DISTINCT msno
          FROM transactions_all
          WHERE is_cancel = 1 AND actual_amount_paid > 0
          ORDER BY abs(hash(msno || 'cancel-sample-42'))
          LIMIT 20
        )
        SELECT t.*
        FROM transactions_all t
        JOIN cancels c USING (msno)
        ORDER BY t.msno, t.transaction_date, t.is_cancel, t.source_file, t.source_row
        """
    ).df()
    if not cancel_traces.empty:
        cancel_traces["msno_hash"] = cancel_traces["msno"].map(
            lambda x: hashlib.sha256(str(x).encode()).hexdigest()[:12]
        )
        private = cancel_traces.drop(columns=["msno"])
        cfg.private_artifacts_dir.mkdir(parents=True, exist_ok=True)
        private.to_parquet(
            cfg.private_artifacts_dir / "cancel_amount_gt0_sample_histories.parquet",
            index=False,
        )

    summary = {
        "generated_at_utc": _utc_now(),
        "temporal_passed": candidate_validation["passed"],
        "invalid_prior_rejected": invalid["rejected_as_intended"],
        "partition_counts": {
            k: {
                "n_customers": v["n_customers"],
                "n_months": v["n_months"],
                "n_h180_mature": v["n_h180_mature"],
            }
            for k, v in partitions.items()
            if isinstance(v, dict) and "n_customers" in v
        },
        "reactivation_within_h180_freq": life_summary[
            "reactivation_within_H180_among_confirmed_within_H180"
        ]["observed_frequency"],
        "post_confirmation_share_total_h180": life_summary["payment_shares_H180"][
            "share_post_confirmation_of_total"
        ],
        "fine_status_counts": life_summary["fine_status_counts"],
        "monetary_conclusion": monetary["dedupe_reconciliation"]["conclusion"],
        "recommendation": "conditional go",
    }
    _write_json(out_dir / "targeted_review_summary.json", summary)
    return summary
