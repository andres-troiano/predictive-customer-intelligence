{{ config(
    materialized='table'
) }}

{#
  Grain: one row per customer with at least one recorded eligible payment.
  Keys: msno
  Materialization: table.
  Semantics: first eligible payment is identified across the full available
  transaction history BEFORE any registration-based Population C filter.
  Pre-registration payments are not discarded when computing first payment.
  If multiple distinct eligible payments occur on the first payment date,
  first_payment_day_ambiguous is true and no authoritative first plan is assigned.
#}

with first_dates as (
    select
        msno,
        min(transaction_date) as first_eligible_payment_date
    from {{ ref('int_payment_events') }}
    group by 1
),

first_day_events as (
    select
        p.*
    from {{ ref('int_payment_events') }} p
    inner join first_dates f
        on p.msno = f.msno
       and p.transaction_date = f.first_eligible_payment_date
),

first_day_summary as (
    select
        msno,
        count(*) as n_eligible_payments_on_first_day,
        count(distinct
            concat_ws(
                '|',
                cast(payment_method_id as varchar),
                cast(payment_plan_days as varchar),
                cast(plan_list_price as varchar),
                cast(actual_amount_paid as varchar),
                cast(is_auto_renew as varchar),
                cast(membership_expire_date_raw as varchar)
            )
        ) as n_distinct_payloads_on_first_day,
        min(payment_plan_days) as min_plan_days_on_first_day,
        max(payment_plan_days) as max_plan_days_on_first_day,
        min(actual_amount_paid) as min_amount_on_first_day,
        max(actual_amount_paid) as max_amount_on_first_day,
        sum(actual_amount_paid) as sum_recorded_eligible_payments_on_first_day_ntd
    from first_day_events
    group by 1
)

select
    f.msno,
    f.first_eligible_payment_date,
    date_trunc('month', f.first_eligible_payment_date)::date as first_eligible_payment_month,
    s.n_eligible_payments_on_first_day,
    s.n_distinct_payloads_on_first_day,
    (s.n_distinct_payloads_on_first_day > 1) as first_payment_day_ambiguous,
    case
        when s.n_distinct_payloads_on_first_day = 1 then s.min_plan_days_on_first_day
        else null
    end as first_payment_plan_days,
    case
        when s.n_distinct_payloads_on_first_day = 1 then s.min_amount_on_first_day
        else null
    end as first_payment_amount_ntd,
    s.sum_recorded_eligible_payments_on_first_day_ntd
from first_dates f
inner join first_day_summary s using (msno)
