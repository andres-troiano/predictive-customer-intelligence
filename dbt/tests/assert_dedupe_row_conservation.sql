-- Raw rows must equal deduplicated rows plus removed exact-duplicate extras.
with raw as (
    select count(*) as n_raw from {{ ref('stg_transactions') }}
),
ded as (
    select
        count(*) as n_deduped,
        coalesce(sum(duplicate_count - 1), 0) as n_removed
    from {{ ref('int_transactions_deduplicated') }}
)
select *
from raw, ded
where n_raw != n_deduped + n_removed
