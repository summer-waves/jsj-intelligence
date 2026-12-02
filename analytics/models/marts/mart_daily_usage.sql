-- One row per day: how many questions, from how many visitors, and what happened to them.
-- "unique_visitors" is approximate: the fingerprint restarts whenever the server restarts,
-- so one person can be counted twice on a day with a restart.

select
    event_date,
    count(*)                                                        as questions,
    count(distinct visitor)                                         as unique_visitors,
    countif(outcome = 'answered')                                   as answered,
    countif(outcome = 'refused')                                    as refused,
    countif(outcome = 'withheld')                                   as withheld,
    countif(outcome = 'smalltalk')                                  as smalltalk,
    countif(outcome = 'rate_limited')                               as rate_limited,
    countif(outcome = 'daily_cap')                                  as daily_cap,
    countif(outcome = 'model_error')                                as model_error,
    -- of the questions that reached the search, the share that got a cited answer
    safe_divide(
        countif(outcome = 'answered'),
        countif(outcome in ('answered', 'refused', 'withheld'))
    )                                                               as answer_rate,
    countif(skipped_model)                                          as handled_without_model,
    countif(emergency_notice)                                       as emergency_notices,
    countif(health_notice)                                          as health_notices,
    round(avg(if(outcome = 'answered', question_words, null)), 1)   as avg_question_words,
    round(avg(if(outcome = 'answered', citations_used, null)), 2)   as avg_citations_per_answer,
    approx_quantiles(if(outcome = 'answered', total_ms, null), 100)[safe_offset(50)] as median_answer_ms,
    approx_quantiles(if(outcome = 'answered', total_ms, null), 100)[safe_offset(95)] as p95_answer_ms
from {{ ref('stg_ask_events') }}
group by event_date
