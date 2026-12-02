-- The app turns any answer without a valid citation into a refusal, so an "answered" row
-- with zero citations means a safety rule failed. This test returns those rows (it passes when there are none).

select *
from {{ ref('stg_ask_events') }}
where outcome = 'answered'
  and coalesce(citations_used, 0) = 0
