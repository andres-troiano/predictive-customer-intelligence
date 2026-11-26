{{ config(
    materialized='view'
) }}

{#
  Grain: one row per membership source row.
  Keys: msno (expected unique; enforced by tests).
  Materialization: view over ingested Parquet.
  Semantics: registration_init_time is the only historically dated membership
  attribute used for Population C. Undated attributes are retained for audit
  only and must not be used as historical predictive features.
#}

with src as (
    select * from {{ source('kkbox_raw', 'members_raw') }}
),

typed as (
    select
        msno,
        cast(city as integer) as city,
        cast(bd as integer) as bd,
        nullif(trim(gender), '') as gender,
        cast(registered_via as integer) as registered_via,
        cast(registration_init_time as integer) as registration_init_time_raw,
        source_file,
        cast(source_row_number as bigint) as source_row_number,
        try_cast(
            strptime(cast(registration_init_time as varchar), '%Y%m%d') as date
        ) as registration_init_time
    from src
)

select
    msno,
    city,
    bd,
    gender,
    registered_via,
    registration_init_time_raw,
    registration_init_time,
    (registration_init_time is null) as registration_init_time_parse_failed,
    source_file,
    source_row_number,
    (
        registration_init_time is not null
        and registration_init_time >= cast('{{ var("observation_start") }}' as date)
        and registration_init_time <= cast('{{ var("observation_end") }}' as date)
    ) as registration_within_observed_coverage
from typed
