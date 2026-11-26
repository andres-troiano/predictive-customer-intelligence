{{ config(
    materialized='table'
) }}

{#
  Grain: one deduplicated transaction as a normalized subscription event.
  Keys: (source_file, representative_source_row_number)
  Dependencies: int_transactions_deduplicated (M1.A)
  Responsibility: classify entitlement-relevant attributes and validity flags
  without applying stateful episode logic. Monetary eligibility is carried
  through unchanged from M1.A; this model does not redefine payment sums.
#}

select
    msno,
    transaction_date,
    transaction_date_raw,
    membership_expire_date,
    membership_expire_date_raw,
    actual_amount_paid,
    plan_list_price,
    payment_plan_days,
    payment_method_id,
    is_auto_renew,
    is_cancel,
    source_file,
    representative_source_row_number,
    source_row_numbers,
    duplicate_count,
    (actual_amount_paid > 0 and is_cancel = 0 and transaction_date is not null)
        as is_payment_eligible,
    transaction_date_parse_failed,
    membership_expire_date_parse_failed,
    expire_before_transaction,
    expire_anomaly_flag,
    negative_amount_flag,
    (
        membership_expire_date is null
        or membership_expire_date_parse_failed
        or expire_before_transaction
        or membership_expire_date < cast('{{ var("observation_start") }}' as date)
        or membership_expire_date > date '2030-12-31'
    ) as entitlement_invalid,
    case
        when is_cancel = 1 then 'cancel_adjustment'
        when actual_amount_paid > 0 then 'paid_entitlement_update'
        else 'zero_payment_entitlement_update'
    end as event_class
from {{ ref('int_transactions_deduplicated') }}
where transaction_date is not null
