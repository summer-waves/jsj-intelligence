-- One clean row per question asked on the live site.
--
-- The raw table stores every field inside one "jsonPayload" record, and BigQuery only creates a field
-- in that record after the first log line that contains it (for example "wait_seconds" does not exist until
-- someone is rate-limited). To avoid errors on fields that do not exist yet, the payload is turned into
-- text first and each value is read from that text. A missing field simply becomes NULL.

with raw as (

    select
        insertId                      as insert_id,
        timestamp                     as event_ts,
        to_json_string(jsonPayload)   as payload
    from {{ source('jsj_logs', 'run_googleapis_com_stdout') }}

),

parsed as (

    select
        insert_id,
        event_ts,
        date(event_ts)                                                  as event_date,
        json_value(payload, '$.event')                                  as event,
        json_value(payload, '$.visitor')                                as visitor,
        json_value(payload, '$.outcome')                                as outcome,
        safe_cast(json_value(payload, '$.question_chars') as int64)     as question_chars,
        safe_cast(json_value(payload, '$.question_words') as int64)     as question_words,
        safe_cast(json_value(payload, '$.citations_used') as int64)     as citations_used,
        safe_cast(json_value(payload, '$.invalid_citations') as int64)  as invalid_citations,
        safe_cast(json_value(payload, '$.uncited_sentences') as int64)  as uncited_sentences,
        safe_cast(json_value(payload, '$.skipped_model') as bool)       as skipped_model,
        safe_cast(json_value(payload, '$.emergency_notice') as bool)    as emergency_notice,
        safe_cast(json_value(payload, '$.health_notice') as bool)       as health_notice,
        json_value(payload, '$.top_source_doc')                         as top_source_doc,
        json_value(payload, '$.top_source_title')                       as top_source_title,
        json_value(payload, '$.model')                                  as model,
        json_value(payload, '$.library_mode')                           as library_mode,
        safe_cast(json_value(payload, '$.retrieval_ms') as float64)     as retrieval_ms,
        safe_cast(json_value(payload, '$.generation_ms') as float64)    as generation_ms,
        safe_cast(json_value(payload, '$.total_ms') as float64)         as total_ms,
        safe_cast(json_value(payload, '$.wait_seconds') as float64)     as wait_seconds,
        json_value(payload, '$.error_type')                             as error_type
    from raw

)

select *
from parsed
where event = 'ask'
-- the log pipeline can very rarely deliver the same entry twice; keep one copy
qualify row_number() over (partition by insert_id order by event_ts) = 1
