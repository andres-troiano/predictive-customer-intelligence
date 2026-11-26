{{ config(
    materialized='table'
) }}

{#
  Grain: one deduplicated transaction row with unexpected negative amount.
  Purpose: quarantine for review; do not interpret as refunds automatically.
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
    duplicate_count,
    'unexpected_negative_actual_amount_paid' as quarantine_reason
from {{ ref('int_transactions_deduplicated') }}
where actual_amount_paid < 0
