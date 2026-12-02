-- Every question has exactly one outcome, so the outcome columns must add up to "questions".
-- This test returns the days where they do not (it passes when there are none).

select *
from {{ ref('mart_daily_usage') }}
where answered + refused + withheld + smalltalk + rate_limited + daily_cap + model_error != questions
