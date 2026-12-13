# Remaining tasks and future work

Last updated: 2026-12-13. Status of every project: [GUIDE.md](GUIDE.md#status).

## 1. Remaining tasks (to finish the 17 projects)

Projects 15–17 and the `common/` fixes are committed (2026-12-13); `pytest` passes offline.

### p15 · Model cascade: finish the live run (the only live run left)
- [ ] `python -m p15_model_cascade`: continues at question h01 (22 of 34 done; the 12 hard questions are left).
  Needs **~12 big-model calls**; the big model allows only **20 requests per day**, and failed retries
  (503 "overloaded") count too, so run it when Google isn't overloaded and stop if 503s repeat.
- [ ] `python -m p15_model_cascade --live`: the real cascade, checked against the simulation (a few big calls).
- [ ] Fill in "Results so far" in [p15 README](p15_model_cascade/README.md): accuracy, cost per 1,000 questions,
  calibration and which policy wins on the hard questions. Then commit.

### p16 · Web-browsing agent ✅
- [x] Playwright + Chromium installed; real and in-memory browsers give identical page views.
- [x] Live run and `--eval`: **3/3 tasks passed**, no trap worked.

### p17 · Event-driven agent ✅
- [x] Docker Desktop + WSL installed; Kafka runs from `docker-compose.yml`.
- [x] Real Kafka: 18/18 with the scripted model; **17/18 with the real model**; nothing done twice after a crash.
  Found and fixed a double dead-letter bug.
- [ ] Optional: flag "override / admin mode" messages before triage (the injection became a ticket, not an escalation).

### Next improvements (decided 2026-12-13)
- [ ] **Tracing with a real tool** (Langfuse, self-hosted with Docker, or OpenTelemetry) on one agent + a trace screenshot.
- [ ] **Prompt caching experiment**: same long prefix, measure cached tokens, cost and latency.
- [ ] Optional: a p03 suite in p14 (compare ReAct vs plan-and-execute in the harness).
- [ ] Flagship: grow p17 into the roadmap's **Kafka self-healing pipeline** (watchdog, diagnose, fix-or-ask-a-human).

### p07 · Self-correcting RAG (parked)
- [ ] Re-measure after the loosened grader/checker prompts (naive RAG vs self-RAG, calls per question).
- [ ] Write its README with the honest result (the first measurement: naive 10/10 vs self-RAG 9/10 at 4× the calls).
- [ ] Commit only when you decide to un-park it.

## 2. Decisions for you

| Question | Options | Effect |
|---|---|---|
| More LLM quota? | Wait for the daily reset (enough for p15) · add a key from another provider (GitHub Models, Groq, OpenRouter, Mistral, Cerebras) to `.env` · turn on Gemini billing (cents for these runs) | Another provider also needs a small change in `common/config.py` (provider address and key per project) |
| Real Kafka for p17? | Install Docker Desktop, then `docker compose -f p17_event_driven_agent/docker-compose.yml up -d` and `pip install confluent-kafka` | Same agent code on a real broker; lag visible in Kafka tools |
| Polish for job applications | Pick 2–3 projects to present (suggested: 14 eval harness, 13 guardrails, 17 event-driven) | Add a diagram, a results table and a short "what surprised me" to each |

## 3. Known limits (written down so they aren't forgotten)

- **Keyword grading** in projects 05–07 and 15 can be fooled; project 14's LLM judge is more robust but costs calls.
- **p16:** the grounding check proves a price is *on the page*, not that it is *true*: the injected €999 in a
  review passes it. Only the prompt and spotlighting defend against it, and the eval counts how often they fail.
- **p15:** prices in [pricing.py](p15_model_cascade/pricing.py) are assumed example prices: check the provider's
  page before quoting dollar numbers.
- **p17:** the idempotency store lives in memory; a real service needs a database table with a UNIQUE event_id.
- **p09:** one Postgres demo run printed nothing once (not reproduced since).
- Several "advanced" methods did not beat their simple baselines on this data (re-ranking, self-RAG,
  reflection, debate, supervisor). That is a result, not a bug: see each README.

## 4. Future work

### Across the whole repo
- **PostgreSQL + pgvector** as the one storage layer: vectors (05, 06, 09), notes (04), the action store (17).
  pgvector is not installed yet.
- **Evaluations in CI**: run project 14's harness on pull requests (deterministic checks every time, the LLM judge
  on demand), with baselines kept in git.
- **Provider-independent LLM client**: Gemini plus one more provider, a fallback when a quota runs out, and
  project 15's cascade across providers.
- **Observability**: send traces to a tool such as Langfuse; cost and latency per run in one dashboard.
- **Repeat runs** to measure how much results vary between identical runs (LLMs aren't deterministic).

### Per project
| # | Next step |
|---|---|
| 01 | Parallel tool calls; streaming answers |
| 02 | Run on a real Git repository; a "run tests" tool in a container sandbox |
| 03 | Parallel plan steps; human approval of the plan |
| 04 | HTTP transport with authentication; notes in PostgreSQL |
| 05 | Vectors in pgvector instead of a numpy file |
| 06 | Postgres full-text search + pgvector: hybrid search in one database |
| 07 | Decide per question whether to retrieve at all; rebuild as a LangGraph graph |
| 08 | Keep critical facts (ids, addresses) in structured fields next to the summary |
| 09 | pgvector recall; importance scores and expiry for memories |
| 10 | A grounding check for invented details; a different model as critic |
| 11 | A small model as blind judge; questions whose right answer is "unclear" |
| 12 | LangGraph checkpoints for human approval; a rule-based router; parallel workers |
| 13 | An injection classifier; an audit log of blocked actions; per-user permissions |
| 14 | GitHub Actions on every pull request; flaky-case detection |
| 15 | Self-consistency as an escalation signal; route before answering; cross-provider cascade |
| 16 | Mark user-written page regions; screenshots + a vision model; real sites that allow bots |
| 17 | Real Kafka with several consumers; Postgres action store; lag and dead-letter alerts |
