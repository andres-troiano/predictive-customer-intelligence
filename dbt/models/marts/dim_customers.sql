{{ config(
    materialized='table'
) }}

{#
  Grain: one eligible Population C customer.
  Keys: msno
  Materialization: table.
  Population C requires:
    1) a matching membership record with unique msno
    2) registration date within observed coverage
    3) first eligible payment on or after registration
  Acquisition date/month equal the first eligible payment date/month.
  Undated membership attributes are retained for audit only.
#}

with members as (
    select *
    from {{ ref('stg_members') }}
),

acquisition as (
    select *
    from {{ ref('int_customer_acquisition') }}
)

select
    a.msno,
    a.first_eligible_payment_date as acquisition_date,
    a.first_eligible_payment_month as acquisition_month,
    m.registration_init_time as registration_date,
    date_diff('day', m.registration_init_time, a.first_eligible_payment_date)
        as registration_to_acquisition_days,
    a.n_eligible_payments_on_first_day,
    a.n_distinct_payloads_on_first_day,
    a.first_payment_day_ambiguous,
    a.first_payment_plan_days,
    a.first_payment_amount_ntd,
    a.sum_recorded_eligible_payments_on_first_day_ntd,
    m.city as membership_city_undated,
    m.bd as membership_bd_undated,
    m.gender as membership_gender_undated,
    m.registered_via as membership_registered_via_undated,
    'population_c' as population_id
from acquisition a
inner join members m
    on a.msno = m.msno
where not m.registration_init_time_parse_failed
  and m.registration_init_time is not null
  and m.registration_init_time >= cast('{{ var("observation_start") }}' as date)
  and m.registration_init_time <= cast('{{ var("observation_end") }}' as date)
  and a.first_eligible_payment_date >= m.registration_init_time
