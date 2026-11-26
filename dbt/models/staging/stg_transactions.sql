{{ config(
    materialized='view',
    docs={'node_color': '#CD7F32'}
) }}

{#
  Grain: one row per ingested source transaction row (pre-deduplication).
  Keys: (source_file, source_row_number)
  Materialization: view over ingested Parquet.
  Semantics: normalize types and parse dates without silently coercing invalid
  values into valid business events. Preserve raw payload fields for exact
  deduplication. Invalid expiration dates are flagged independently of amounts.
#}

with src as (
    select * from {{ source('kkbox_raw', 'transactions_raw') }}
),

typed as (
    select
        msno,
        cast(payment_method_id as integer) as payment_method_id,
        cast(payment_plan_days as integer) as payment_plan_days,
        cast(plan_list_price as integer) as plan_list_price,
        cast(actual_amount_paid as integer) as actual_amount_paid,
        cast(is_auto_renew as integer) as is_auto_renew,
        cast(transaction_date as integer) as transaction_date_raw,
        cast(membership_expire_date as integer) as membership_expire_date_raw,
        cast(is_cancel as integer) as is_cancel,
        source_file,
        cast(source_row_number as bigint) as source_row_number,
        try_cast(
            strptime(cast(transaction_date as varchar), '%Y%m%d') as date
        ) as transaction_date,
        try_cast(
            strptime(cast(membership_expire_date as varchar), '%Y%m%d') as date
        ) as membership_expire_date
    from src
)

select
    msno,
    payment_method_id,
    payment_plan_days,
    plan_list_price,
    actual_amount_paid,
    is_auto_renew,
    transaction_date_raw,
    membership_expire_date_raw,
    is_cancel,
    source_file,
    source_row_number,
    transaction_date,
    membership_expire_date,
    (transaction_date is null) as transaction_date_parse_failed,
    (membership_expire_date is null) as membership_expire_date_parse_failed,
    (
        transaction_date is not null
        and membership_expire_date is not null
        and membership_expire_date < transaction_date
    ) as expire_before_transaction,
    (
        membership_expire_date is not null
        and (
            membership_expire_date < date '2015-01-01'
            or membership_expire_date > date '2018-12-31'
            or membership_expire_date = date '1970-01-01'
        )
    ) as expire_anomaly_flag,
    (actual_amount_paid < 0) as negative_amount_flag,
    (
        actual_amount_paid > 0
        and is_cancel = 0
        and transaction_date is not null
    ) as is_payment_eligible_candidate
from typed
