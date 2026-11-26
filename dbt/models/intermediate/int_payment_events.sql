{{ config(
    materialized='table'
) }}

{#
  Grain: one recorded eligible payment event after within-file exact dedupe.
  Keys: representative_source_row_number + source_file (unique survivor rows).
  Materialization: table.
  Eligibility (approved contract): actual_amount_paid > 0 AND is_cancel = 0,
  with a parseable transaction_date. Cancellations and zero amounts remain in
  the transaction foundation but are excluded from payment sums. Unexpected
  negative amounts are quarantined separately. Invalid expiration dates do not
  invalidate monetary eligibility. Amounts are recorded eligible payments in NTD,
  not verified cash receipts, recognized revenue, or profit.
#}

select
    msno,
    payment_method_id,
    payment_plan_days,
    plan_list_price,
    actual_amount_paid,
    is_auto_renew,
    transaction_date,
    transaction_date_raw,
    membership_expire_date,
    membership_expire_date_raw,
    is_cancel,
    source_file,
    representative_source_row_number,
    source_row_numbers,
    duplicate_count,
    had_exact_within_file_duplicates,
    transaction_date_parse_failed,
    membership_expire_date_parse_failed,
    expire_before_transaction,
    expire_anomaly_flag,
    actual_amount_paid as recorded_eligible_payment_amount_ntd
from {{ ref('int_transactions_deduplicated') }}
where actual_amount_paid > 0
  and is_cancel = 0
  and transaction_date is not null
