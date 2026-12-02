-- Which source page the search ranked first for each answered question, per day.
-- This is a rough measure of what visitors are asking about (yoga, massage, ...).

select
    event_date,
    top_source_doc,
    top_source_title,
    count(*)                 as answered_questions,
    count(distinct visitor)  as unique_visitors
from {{ ref('stg_ask_events') }}
where outcome = 'answered'
  and top_source_doc is not null
group by event_date, top_source_doc, top_source_title
