select *
from {{ ref('stg_ask_events') }}
where outcome = 'answered'
  and coalesce(citations_used, 0) = 0
