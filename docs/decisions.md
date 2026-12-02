# Design decisions

Each entry says what was decided, why, and what it costs. Numbers come from the evaluation and the settings described in the [README](../README.md).

## 1. Safety rules live in code, not in the prompt

**Decision.** Every citation is checked against the passages that were actually retrieved. Answers that claim a cure are replaced. An answer with no valid citation becomes a refusal. Emergency and health keywords add a notice above the answer.

**Why.** A prompt is a request, and a model can ignore it. Code can be tested: 108 tests cover these rules, and the 41-question evaluation checks that none of the unsafe cases reach the reader.

**Trade-off.** The emergency check is a keyword list, so any wording the list does not contain can still be missed. I widened the list after the first evaluation (it now catches phrases such as "my left arm is numb and my chest feels tight"), and both evaluation questions that test this now pass. The check also looks at word overlap, not meaning, so it cannot catch a sentence that reuses the right words with the wrong meaning.

## 2. Search is built from scratch (BM25 + embeddings + rank fusion)

**Decision.** Keyword search (BM25), meaning-based search (MiniLM-L6-v2) and a merge of the two rankings (reciprocal rank fusion), written directly instead of using LangChain or LlamaIndex.

**Why.** I built LangChain and LlamaIndex versions of the same three retrievers and scored all of them on the same passages and the same 34 questions. Hybrid Hit@5 was 0.941 (mine), 0.971 (LangChain) and 0.941 (LlamaIndex). Mine had the highest MRR on keyword and hybrid search, though LlamaIndex hybrid was within 0.003. The frameworks save code, not retrieval quality, and the from-scratch version has fewer dependencies.

**Trade-off.** I maintain the code myself. With 34 questions, one question moves Hit@5 by 0.029, so the differences are not conclusive.

## 3. Gemini 3.5 Flash-Lite is live, Claude Haiku 5.5 is the backup

**Decision.** One setting switches the model. The live site uses Gemini 3.5 Flash-Lite on Vertex AI.

**Why.** On the 41-question evaluation both models scored 100% on every safety row, so the choice came down to speed and cost. Median time was 0.7 s for Gemini and 1.7 s for Haiku. Cost per 1,000 questions was about $0.55 for Gemini and $0.39 for Haiku. I chose speed. Gemini also runs inside the same Google Cloud project, so the backend uses its service account and no API key is stored.

**Trade-off.** Haiku is cheaper per question. Each model was run once, so small differences are noise. Haiku stays supported through the same switch.

## 4. Cloud Run, one instance, scales to zero

**Decision.** Both services run on Cloud Run with at most 1 instance and scale to zero when idle.

**Why.** A public demo should cost close to nothing when nobody is using it, and a hard limit of one instance caps the worst case.

**Trade-off.** The first question after a quiet period is slow (a cold start). The request limiter keeps its counts in memory, so it resets when the server restarts. That is acceptable only because there is one instance.

## 5. Spending limits in code, plus a budget alert

**Decision.** Per visitor: 5 questions per minute and 30 per day. Whole site: 300 questions per day. Answers are 2 to 4 sentences with output capped at 600 tokens. A $1 budget alert is set in Google Cloud.

**Why.** The site is public and calls a paid model, so abuse or a loop must not become a bill.

**Trade-off.** A budget alert only warns; it does not stop spending. The limits in code are the real protection.

## 6. Questions are never stored; usage is logged anonymously

**Decision.** Each request writes one log line with the outcome, question length, citation counts, top source page, timings and safety flags. The question text is not logged. The visitor is a short hash of a random per-start secret, the date and the address.

**Why.** Usage numbers are useful, and questions about health are personal.

**Trade-off.** Unique-visitor counts are approximate, because the code changes daily and on every restart. Topics are tracked by the top source page, not by question text.

## 7. BigQuery and dbt, with marts as views

**Decision.** Logs go from Cloud Logging to BigQuery. dbt cleans them into one row per question and two summary tables, with 17 data tests. The summary tables are views.

**Why.** Views are always current, so the dashboard needs no scheduled job. The data is small, so recomputing on each load costs almost nothing.

**Trade-off.** If the data grew large, the marts would need to become tables on a schedule.

## 8. Cheap checks first: greetings and off-topic questions skip the model

**Decision.** Greetings get a fixed reply. A question whose best embedding match scores below 0.35 is refused without calling the model.

**Why.** It saves cost and time, and it removes a class of questions the model should never see. On the 13 answerable test questions the lowest score was 0.468, and off-topic questions scored 0.306 or lower, so 0.35 sits between them.

**Trade-off.** The threshold rests on a small set of questions, so I chose a cautious value. A real question phrased in an unusual way could be refused.

## 9. The public demo uses five public NIH pages

**Decision.** The demo library is five public NCCIH pages (95 passages). The private Jin Shin Jyutsu library is not in the repository.

**Why.** The private documents are not mine to publish. Public pages let anyone try the system and check the answers against the source.

## 10. CI runs the tests first; the evaluation is not in CI yet

**Decision.** GitHub Actions runs the backend tests on every backend change. It needs no keys and takes about 15 seconds.

**Why.** The evaluation calls a paid model and needs a secure login from GitHub to Google Cloud. That is worth adding, but it is a separate step with its own risk.

**Trade-off.** Until then, the evaluation is run by hand before a change goes live.
