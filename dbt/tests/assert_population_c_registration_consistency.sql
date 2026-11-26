-- Population C: acquisition must be on or after registration within coverage.
select *
from {{ ref('dim_customers') }}
where registration_date is null
   or acquisition_date < registration_date
   or registration_date < cast('{{ var("observation_start") }}' as date)
   or registration_date > cast('{{ var("observation_end") }}' as date)
