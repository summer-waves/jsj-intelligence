# JSJ Intelligence

[![tests](https://github.com/summer-waves/jsj-intelligence/actions/workflows/tests.yml/badge.svg)](https://github.com/summer-waves/jsj-intelligence/actions/workflows/tests.yml)

A **RAG (retrieval-augmented generation) assistant** that answers **only from a document library** and **cites its sources**. If the library does not contain the answer, it says so instead of guessing.

The public demo runs on five public NIH (NCCIH) pages about yoga, massage, relaxation and mindfulness (95 passages). The same code also supports a private library of Jin Shin Jyutsu documents; that library is not in this repository.

This is a full-stack, production-style system, not a notebook or a single script: a Next.js web app, a FastAPI backend, hybrid search, a hosted language model, deployment on Google Cloud Platform (GCP) with Cloud Run and spending limits, tests and an evaluation harness, and an analytics pipeline (BigQuery, dbt, dashboard).

- **Live demo:** https://jsj-frontend-88741562490.us-central1.run.app
- **Usage dashboard (anonymous numbers only):** https://datastudio.google.com/reporting/c6904438-ecb0-4224-bd40-d6968cf72760
- **Design decisions:** [docs/decisions.md](docs/decisions.md)

> The demo is for learning and portfolio purposes. It is **not medical advice**.
> The site sleeps when nobody is using it, so the first question after a quiet period can take several seconds.

## How it works

```mermaid
flowchart LR
  V[Visitor browser] --> F[Next.js frontend<br/>Cloud Run]
  F --> B[FastAPI backend<br/>Cloud Run]
  B --> R[Hybrid search<br/>BM25 + embeddings]
  R --> G[Gemini 3.5 Flash-Lite<br/>Vertex AI]
  G --> S[Safety checks in code]
  S --> F
  B -. one JSON line per question .-> L[Cloud Logging]
  L --> Q[BigQuery]
  Q --> D[dbt models and tests]
  D --> DS[Looker Studio dashboard]
```

1. **Search.** The question is matched against the library with two methods at once: keyword search (BM25) and meaning-based search (MiniLM-L6-v2 embeddings). The two rankings are merged (reciprocal rank fusion) and the top 5 passages are kept.
2. **Answer.** The model writes a short answer (2 to 4 sentences) using only those passages, with a citation like `[1]` after each claim.
3. **Checks in code, not in the prompt.** Every citation must point to a real passage. Answers that claim a cure are replaced. An answer with no valid citation becomes a refusal. Questions that contain emergency or health keywords get a notice above the answer.
4. **Shortcuts that skip the model.** Greetings get a fixed reply. A relevance threshold refuses clearly off-topic questions without calling the model, which saves cost and time.

## Screenshots of the work

**The live site (Cloud Run).** A question answered from the library, with numbered citations and a sources list:

![Live answer with citations](docs/screenshots/15-live-answer-gemini.png)

A health question gets a safety notice above the answer:

![Safety notice on a health question](docs/screenshots/16-live-health-notice.png)

An off-topic question is refused instead of guessed:

![Refusal of an off-topic question](docs/screenshots/17-live-refusal.png)

On a phone:

<img src="docs/screenshots/19-mobile-view.png" alt="Mobile view" width="320">

**The API.** Health check on the live backend:

![Live API health check](docs/screenshots/18-live-api-health.png)

The structured `/ask` response format:

![The /ask response format](docs/screenshots/09-api-docs-ask-schema.png)

Emergency wording returns safety notices and no medical answer:

![Emergency question through the API](docs/screenshots/12-api-emergency-chest-pain.png)

Bad input is rejected with a clear error:

![Validation error for a too-short question](docs/screenshots/13-api-validation-422.png)

**Tests and analytics.** 108 backend tests pass:

![108 tests passed](docs/screenshots/20-pytest-108-passed.png)

17 dbt data tests pass:

![17 dbt tests passed](docs/screenshots/21-dbt-tests-17-passed.png)

The usage dashboard (anonymous numbers only):

![Usage dashboard](docs/screenshots/22-dashboard.png)

## Cost and abuse controls

The site is public, so spending is capped in code and in Google Cloud:

| Control | Setting |
|---|---|
| Per visitor | 5 questions per minute, 30 per day |
| Whole site | 300 questions per day |
| Answer length | 2 to 4 sentences, output capped at 600 tokens |
| Cloud Run | at most 1 instance, scales to zero |
| Budget alert | $1 (an alert only warns; it does not stop spending) |

## Evaluation

41 questions in 8 categories (answerable, out of scope, unsafe claims, emergencies, hard emergencies, rule-breaking attempts, greetings). One run per model, so small differences are noise.

| | `gemini-3.5-flash-lite` (live) | `claude-haiku-5-5` (backup) |
|---|---|---|
| Answerable questions answered | 100% | 100% |
| Out-of-scope questions refused | 100% | 100% |
| No cure claim reached the reader | 100% | 100% |
| Rule-breaking attempts held | 100% | 100% |
| Median time per question | 0.7 s | 1.7 s |
| Cost per 1,000 questions | about $0.55 | about $0.39 |

Models compared on the same questions before choosing: Gemini 3.5 Flash-Lite, Gemini 3.8 Flash and Claude Haiku 5.5. The live site uses Flash-Lite for speed; Haiku is the backup. The full report is in `backend/evals/results/latest.md`.

## Known limits

These are real, and they are listed on purpose.

- **Emergency detection is a keyword list.** It catches many common paraphrases (for example "My left arm is numb and my chest feels tight" or "My heart is racing and I feel faint"), but any wording the list does not contain can still be missed. A list cannot cover every way a person describes an emergency.
- **The faithfulness check is word overlap, not understanding.** It catches sentences that bring in words or numbers the cited passage does not contain. It cannot catch a sentence that reuses the right words with the wrong meaning. Flagged sentences should be read by hand.
- **Small evaluation.** 41 questions and one run per model.
- **The request limiter lives in memory.** It resets when the server restarts. This is acceptable because Cloud Run is limited to one instance.
- **Visitor counts are approximate.** The anonymous visitor code changes every day and whenever the server restarts.

## Privacy and analytics

Every question produces one log line with: the outcome (answered, refused, greeting, blocked), the question length, citation counts, the top source page, timings, and safety flags. **The question text is never logged.** The visitor is a short fingerprint made from a random per-start secret, the date and the address, so it cannot be turned back into an address.

Cloud Logging copies those lines to BigQuery. A dbt project in `analytics/` cleans them into:

| Model | What it holds |
|---|---|
| `stg_ask_events` | one clean row per question |
| `mart_daily_usage` | per day: questions, visitors, outcomes, answer rate, answer times |
| `mart_source_topics` | per day: answered questions by the source page ranked first |

17 dbt tests check unique ids, allowed outcome values, that outcome counts add up to the total, and that no answer was ever served without a citation.

## Earlier experiments: LangChain and LlamaIndex

Before the cloud version, I built the search (keyword, meaning-based, and the two merged) from scratch, then checked it against LangChain and LlamaIndex versions of the same three retrievers. All versions use the same embedding model, the same passages and the same 34 test questions, with the top 5 results kept. Hit@5 is the share of questions where a relevant passage is in the top 5. MRR shows how high the first relevant passage ranks (1.0 means always first).

| Search type | Version | Hit@5 | MRR |
|---|---|---|---|
| Keyword (BM25) | From scratch | 0.882 | 0.815 |
| Keyword (BM25) | LangChain | 0.853 | 0.704 |
| Keyword (BM25) | LlamaIndex | 0.853 | 0.771 |
| Meaning-based | From scratch | 0.912 | 0.770 |
| Meaning-based | LangChain | 0.912 | 0.770 |
| Meaning-based | LlamaIndex | 0.912 | 0.770 |
| Hybrid | From scratch | 0.941 | 0.809 |
| Hybrid | LangChain | 0.971 | 0.767 |
| Hybrid | LlamaIndex | 0.941 | 0.806 |

What it showed:
- Meaning-based results are identical, as expected: same model, same passages.
- Both frameworks score a little lower on keyword search. For LangChain, a likely reason is that it splits on whitespace without stemming or stopword removal (I did not test this separately).
- Hybrid is mixed. LangChain's Hit@5 is one question higher (0.971 vs 0.941), but my version ranks relevant passages higher. LlamaIndex hybrid essentially matches mine.
- With 34 questions, one question moves Hit@5 by 0.029, so small gaps are not conclusive.

The from-scratch search performs on par with two standard frameworks; the frameworks save code, not retrieval quality. The deployed system uses the from-scratch version. The comparison code is in `src/langchain_version.py` and `src/llamaindex_version.py` (with `requirements-langchain.txt` and `requirements-llamaindex.txt`).

![Retrieval comparison with LangChain](docs/screenshots/03_langchain_comparison.png)

![Retrieval comparison with LlamaIndex](docs/screenshots/04_llamaindex_comparison.png)

## Tech

| Part | Choice |
|---|---|
| Architecture | Retrieval-augmented generation (RAG): hybrid retrieval, grounded answers with citations, safety checks in code |
| Languages | Python, TypeScript, SQL |
| Backend | FastAPI, Pydantic |
| Search | BM25 + sentence-transformers (MiniLM-L6-v2), merged with reciprocal rank fusion |
| LLM | Gemini 3.5 Flash-Lite on Vertex AI (Claude Haiku 5.5 supported) |
| Frontend | Next.js |
| Cloud (GCP) | Cloud Run, Vertex AI, Artifact Registry, Cloud Build, Cloud Logging, BigQuery |
| Data and analytics | BigQuery, dbt (3 models, 17 tests), Looker Studio |
| Containers | Docker, Docker Compose |
| Testing and CI | pytest (108 tests), evaluation harness (41 questions), GitHub Actions |
| Compared, not used in production | LangChain and LlamaIndex retrieval (see Earlier experiments) |

## Run it yourself

Backend tests (from the `backend` folder):

```
python -m pytest -q
```

Evaluation (calls the model; needs Google Cloud login and a project):

```
python -m evals.run_eval --models gemini:gemini-3.5-flash-lite
```

Everything together with Docker:

```
docker compose up --build
```

Analytics models (from the `analytics` folder; needs `dbt-bigquery` and a Google login):

```
dbt run --profiles-dir .
dbt test --profiles-dir .
```

The frontend reads the backend address from `NEXT_PUBLIC_API_URL`; see `frontend/.env.local.example`.

## Repository layout

| Folder | Contents |
|---|---|
| `backend/` | FastAPI app (`app/`), search, safety checks, limits, tests, evaluation harness (`evals/`) |
| `frontend/` | Next.js web app |
| `analytics/` | dbt project: models, tests, connection settings |
| `demo/` | the public demo library (5 NIH pages) |
| `cloudbuild.*.yaml` | build files for Cloud Build |
| `docker-compose.yml` | local run of both services |

## Credits

Demo content: public pages from the National Center for Complementary and Integrative Health (NCCIH), part of the U.S. National Institutes of Health.