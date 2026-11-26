-- Recorded eligible payments must have strictly positive amounts.
select *
from {{ ref('int_payment_events') }}
where actual_amount_paid <= 0
