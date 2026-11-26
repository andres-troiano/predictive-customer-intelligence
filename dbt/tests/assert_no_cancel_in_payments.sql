select *
from {{ ref('int_payment_events') }}
where is_cancel != 0
