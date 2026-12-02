select *
from {{ ref('mart_daily_usage') }}
where answered + refused + withheld + smalltalk + rate_limited + daily_cap + model_error != questions
