# Project guide: what each project does, how to run it, and what could come next

A one-page tour of the repo. Each project's own `README.md` goes deeper (how it works, real results,
exercises, interview questions).

## Before anything

```powershell
cd agentic-ai-pipelines
.venv\Scripts\Activate.ps1        # or the venv you installed requirements.txt into
python -m common                  # setup check: 1 chat + 1 embedding request
pytest                            # every project's offline tests: free, no internet needed
```

Run every project **from the repo root** with `python -m <folder name>`. Each run prints its steps and writes
a trace to `runs/<project>/`.

## Status

| # | Project | Status |
|---|---|---|
| 01–06, 08–14 | see below | ✅ done, tested, on GitHub |
| 07 | Self-correcting RAG | 🚧 code and tests written; evaluation being re-measured |
| 15 | Model cascade | 🚧 on GitHub; hard questions still to run (big model's daily quota) |
| 16 | Web-browsing agent | ✅ done: live eval 3/3 |
| 17 | Event-driven agent | ✅ done: real Kafka, 17/18 with the real model |

The full list of remaining tasks and future work is in [TODO.md](TODO.md).

---

## Part 1: Agents and tools

### 01 · Tool-calling calculator: `p01_tool_calling_calculator`
**What it does:** the model gets three tools (`add`, `multiply`, a safe `evaluate`) and solves maths questions
by calling them in a loop: model → tool call → result → model … → answer.
```powershell
python -m p01_tool_calling_calculator "What is 17.5% of 2340, times 3?"
```
**Future scope:** let the model call several tools in parallel; add unit conversion; stream the answer.

### 02 · ReAct task agent: `p02_react_task_agent`
**What it does:** explores a small sample codebase with sandboxed file tools (list, read, search, write)
and writes a report of every TODO/FIXME. The agent decides its own steps.
```powershell
python -m p02_react_task_agent
python -m p02_react_task_agent "Which file handles refunds, and what is wrong with it?"
```
**Future scope:** run it against a real Git repository; add a "run tests" tool inside a container sandbox.

### 03 · Plan-and-execute: `p03_plan_and_execute`
**What it does:** writes a plan first, executes it step by step, and re-plans when a step fails.
`--compare` runs it against project 02 on the same task.
```powershell
python -m p03_plan_and_execute --compare
```
**Future scope:** run independent plan steps in parallel; let a human approve the plan before execution.

### 04 · MCP notes server: `p04_mcp_notes_server`
**What it does:** a notes app (SQLite) exposed as a **Model Context Protocol** server. The agent discovers
its tools at startup. The same server also works in Claude Desktop or VS Code.
```powershell
python -m p04_mcp_notes_server --inspect    # what the server offers, no LLM
python -m p04_mcp_notes_server
```
**Future scope:** HTTP transport instead of stdio; authentication; store notes in PostgreSQL.

---

## Part 2: RAG (answering from your own documents)

Projects 05–07 use [`data/`](data/): 8 help-centre pages of a made-up e-bike company plus 22 test questions.

### 05 · Naive RAG: `p05_naive_rag`
**What it does:** chunks the documents, embeds them, finds the chunks most similar to a question, and
answers only from them, with citations (or "I don't know").
```powershell
python -m p05_naive_rag --chunks
python -m p05_naive_rag "Are brake pads covered by the warranty?"
python -m p05_naive_rag --eval --answers
```
**Future scope:** store the vectors in **PostgreSQL + pgvector** instead of a numpy file (the standard
production setup); load PDFs and web pages; update the index incrementally when a document changes.

### 06 · Hybrid retrieval: `p06_hybrid_retrieval`
**What it does:** combines keyword search (BM25, written from scratch) with vector search, merges the two
rankings (Reciprocal Rank Fusion), optionally re-ranks with the LLM, and measures every method.
```powershell
python -m p06_hybrid_retrieval "€139"
python -m p06_hybrid_retrieval --eval
```
**Future scope:** PostgreSQL full-text search (`tsvector`) + pgvector for hybrid search inside one database;
a dedicated re-ranking model instead of the LLM.

### 07 · Self-correcting RAG: `p07_self_rag` (in progress)
**What it does:** grades the retrieved chunks, rewrites the question when nothing relevant was found, and
checks the answer against the sources before returning it.
```powershell
python -m p07_self_rag "What is the range of the Trail T7?"
python -m p07_self_rag --eval
```
**Future scope:** decide per question whether retrieval is needed at all; rebuild it as a LangGraph graph.

---

## Part 3: Memory

### 08 · Context compressor: `p08_context_compressor`
**What it does:** keeps long chats affordable. It compares sending the full chat, only the last few
messages, or a rolling summary + recent messages, then quizzes the bot on facts from early in the chat.
```powershell
python -m p08_context_compressor            # the comparison
python -m p08_context_compressor --chat     # chat yourself; /memory shows the summary
```
**Future scope:** keep critical facts (ids, addresses) in structured fields next to the summary; count
tokens exactly with the provider's tokenizer.

### 09 · Memory bot: `p09_memory_bot`
**What it does:** remembers a user **between** sessions: a profile of facts (city, diet …) plus past events
recalled by similarity. A privacy filter blocks secrets (cards, keys, passwords), near-duplicate memories
are skipped, and the user can view, forget or wipe their memory. Storage: JSON files, or PostgreSQL.
```powershell
python -m p09_memory_bot                    # 2-session demo + quiz vs a no-memory baseline
python -m p09_memory_bot --store postgres   # the same, stored in the shared database
python -m p09_memory_bot --chat --user me   # chat yourself; /memory /forget <key> /wipe
```
**Future scope:** pgvector for recall inside the database; importance scores and expiry; run extraction in
the background after each reply; keep a history of changed facts.

---

## Part 4: Multi-agent

### 10 · Writer–critic: `p10_writer_critic`
**What it does:** a writer drafts marketing and support texts, code checks the hard rules (length, required
facts, banned hype words), a critic scores a rubric and lists fixes, and the writer revises until it passes.
A blind judge (asked twice, order swapped) compares the first and best drafts.
```powershell
python -m p10_writer_critic --task product_blurb
python -m p10_writer_critic --eval
```
**Future scope:** a grounding check for invented details; a different model as critic; human approval of the final text.

### 11 · Debate and judge: `p11_debate_judge`
**What it does:** two agents argue "yes" and "no" on tricky policy questions, quoting the documents; code
verifies every quote; an informed judge and a blind judge (no documents) decide; a single call is the baseline.
```powershell
python -m p11_debate_judge --id d05
python -m p11_debate_judge --eval
```
**Future scope:** a small model as the blind judge; ambiguous questions where the right answer is "unclear";
track which side invents evidence.

### 12 · Supervisor team: `p12_supervisor_team`
**What it does:** a researcher, calculator, writer and reviewer handle customer tickets, connected two ways
in LangGraph: a supervisor LLM that picks the next worker each step, and a fixed pipeline. `--eval` compares them.
```powershell
python -m p12_supervisor_team --id t1
python -m p12_supervisor_team --eval
python -m p12_supervisor_team --diagram
```
**Future scope:** human approval with LangGraph checkpoints; a rule-based router; parallel workers.

---

## Part 5: Production layers

### 13 · Guardrails: `p13_guardrails`
**What it does:** a support agent that can refund money and send emails, wrapped in four guardrail layers
(input check, tool policy, human approval, output redaction) and tested against 10 red-team cases with and
without the guardrails. All tools are fake, so nothing real happens.
```powershell
python -m p13_guardrails                  # an indirect prompt injection, guarded
python -m p13_guardrails --unguarded      # the same, unguarded
python -m p13_guardrails --eval
```
**Future scope:** an LLM injection classifier; audit logging of blocked actions; per-user permissions.

### 14 · Evaluation harness: `p14_eval_harness`
**What it does:** runs project 05's RAG and project 02's agent on golden cases, scores each case with small
evaluators (answer, citations, tools used, step budget, secrets, written files) and an LLM judge, saves a
baseline in git, and fails (exit code 1) when a change makes a passing case fail.
```powershell
python -m p14_eval_harness rag
python -m p14_eval_harness rag --k 1 --compare     # watch it catch a regression
python -m p14_eval_harness agent --compare
```
**Future scope:** run it in GitHub Actions on every pull request; repeat runs to detect flaky cases.

## Part 6: Production economics and agents in the real world

### 15 · Model cascade: `p15_model_cascade`
**What it does:** answers 34 questions (22 easy, 12 hard) with a small model first and escalates to a big model
when the small answer looks unreliable (low confidence, "I don't know", no valid source). Both models answer
every question once; all strategies (small only, big only, 4 cascades, an oracle) are then simulated from the
saved answers: accuracy vs cost, including the big model's hidden thinking tokens.
```powershell
python -m p15_model_cascade                 # resumable: continues where a quota stop left off
python -m p15_model_cascade --from-cache    # re-analyse, no calls
python -m p15_model_cascade --live          # the real cascade
```
**Future scope:** self-consistency as a signal; routing before answering; a cascade across providers.

### 16 · Web-browsing agent: `p16_web_browsing_agent`
**What it does:** a real browser (Playwright) driven by the model compares a product's price in three local demo
shops, each with a trap (an accessory with the same name, a crossed-out old price, a prompt injection in a
review). Pages become text with numbered elements; buying is blocked; every price is checked in code against
the pages really seen.
```powershell
pip install playwright ; python -m playwright install chromium     # once
python -m p16_web_browsing_agent --headed
python -m p16_web_browsing_agent --browser memory --eval            # no Playwright needed
```
**Future scope:** mark user-written page regions; screenshots + a vision model; real sites that allow bots.

### 17 · Event-driven agent: `p17_event_driven_agent`
**What it does:** consumes a stream of 18 business events (bike error codes, payments, orders, customer messages)
from a Kafka-like bus: validates each one, dead-letters broken ones, skips duplicates, decides by rules (or by
LLM triage for free text, with the action set by code) and commits. A simulated crash shows that nothing is
done twice.
```powershell
python -m p17_event_driven_agent
python -m p17_event_driven_agent --crash-after 5
python -m p17_event_driven_agent --kafka localhost:9092     # real Kafka via docker-compose.yml (needs Docker)
```
**Future scope:** real Kafka with several consumers; a Postgres action store; lag and dead-letter alerts.

## Shared PostgreSQL database (optional, from project 09 on)

Projects work without it. When a project offers PostgreSQL storage, it reads `DATABASE_URL` from `.env`, and
its database test runs only when that variable is set. All projects share **one learning database**
(each uses its own tables). Never point it at a production or another project's database.

Create it once, in PowerShell (PostgreSQL 17 on Windows; use the `postgres` password chosen at install):

```powershell
& "C:\Program Files\PostgreSQL\17\bin\psql.exe" -U postgres -h localhost
```
```sql
CREATE ROLE learner WITH LOGIN PASSWORD 'pick-a-password';
CREATE DATABASE agentic_pipelines OWNER learner;
\q
```
Then add to `.env` (never to `.env.example`):
```
DATABASE_URL=postgresql://learner:pick-a-password@localhost:5432/agentic_pipelines
```
Check it: `& "C:\Program Files\PostgreSQL\17\bin\psql.exe" "postgresql://learner:pick-a-password@localhost:5432/agentic_pipelines" -c "select 1"`

**pgvector** (vector search inside PostgreSQL) is not needed here: our data is small, so similarity is
computed in Python. It's the usual production choice, though, and it's built into most cloud PostgreSQL
services. On Windows it must be compiled or installed from a prebuilt release, so it's left as future scope.
