# JSJ Intelligence analytics (dbt)

Turns the raw question log in BigQuery (`jsj_logs`) into clean tables in the dataset `jsj_analytics`.

| Model | Type | What it holds |
|---|---|---|
| `stg_ask_events` | view | one clean row per question (no question text is ever stored) |
| `mart_daily_usage` | table | per day: questions, visitors, outcomes, answer rate, answer times |
| `mart_source_topics` | table | per day: answered questions by the source page ranked first |

Tests check that ids are unique, outcomes are one of the known values, outcome counts add up to the total,
and that no answer was ever served without a citation.

Run from this folder (needs `dbt-bigquery` and a Google login):

```
dbt debug --profiles-dir .
dbt run   --profiles-dir .
dbt test  --profiles-dir .
```
