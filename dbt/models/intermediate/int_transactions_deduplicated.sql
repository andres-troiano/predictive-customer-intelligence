{{ config(
    materialized='table'
) }}

{#
  Grain: one row per exact original payload within each source_file.
  Keys: exact payload columns + source_file (survivor = min source_row_number).
  Materialization: table.
  Semantics: exact within-file dedupe only. Distinct same-day payloads are kept.
  Cross-file exact overlap is expected to be zero on pinned inputs and is
  verified in reconciliation, not removed here. Deterministic survivor selection
  is a provenance rule, not an intra-day chronology claim.
#}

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
    min(source_row_number) as representative_source_row_number,
    list(source_row_number order by source_row_number) as source_row_numbers,
    count(*) as duplicate_count,
    (count(*) > 1) as had_exact_within_file_duplicates,
    any_value(transaction_date) as transaction_date,
    any_value(membership_expire_date) as membership_expire_date,
    bool_or(transaction_date_parse_failed) as transaction_date_parse_failed,
    bool_or(membership_expire_date_parse_failed) as membership_expire_date_parse_failed,
    bool_or(expire_before_transaction) as expire_before_transaction,
    bool_or(expire_anomaly_flag) as expire_anomaly_flag,
    bool_or(negative_amount_flag) as negative_amount_flag,
    bool_or(is_payment_eligible_candidate) as is_payment_eligible_candidate
from {{ ref('stg_transactions') }}
group by
    msno,
    payment_method_id,
    payment_plan_days,
    plan_list_price,
    actual_amount_paid,
    is_auto_renew,
    transaction_date_raw,
    membership_expire_date_raw,
    is_cancel,
    source_file
