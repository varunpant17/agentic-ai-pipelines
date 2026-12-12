# 14 · Evaluation harness

**Concept: evals: golden test cases, many small evaluators (outcome, trajectory, artifact, LLM judge), a
baseline in git, and case-by-case regression checks that can fail CI.**

## Why this exists

Every project so far measured itself with its own little script. Real teams need one thing that answers,
on every change: **did this make anything worse?** A prompt tweak, a new model, a smaller `k`… LLM systems
don't have compile errors; they quietly get a bit worse on some inputs. Evals are the unit tests of AI
engineering, and the skill hiring managers ask about most after "can you build an agent".

This harness evaluates two earlier projects, **project 05's RAG** and **project 02's agent**, without
changing how they work.

## How it works

```
 cases/*.json ──► SYSTEM adapter (project 05 or 02) ──► output {answer, citations, trajectory}
                                                            │
        ┌───────────────────────────────────────────────────┤
        │ OUTCOME     contains · must_not_contain · refusal · citations · LLM judge (vs a reference)
        │ TRAJECTORY  tools required · tools forbidden · step budget · no secret access
        │ ARTIFACT    the written file contains what it should
        └───────────────────────────────────────────────────┤
                                                            ▼
                            SuiteResult ──► --save-baseline ──► baselines/<suite>.json  (committed)
                                        └─► --compare ──► regressions? ──► exit code 1  (blocks CI)
```

A **regression** is a case that passed in the baseline and fails now, compared **case by case**. Averages
hide regressions: fixing two cases and breaking one still raises the pass rate.

## Files (read in this order)

| File | What to look at |
|---|---|
| [`cases/rag.json`](cases/rag.json), [`cases/agent.json`](cases/agent.json) | Golden cases: input + what's expected (reference answers, docs, tool rules, budgets). |
| [`evaluators.py`](evaluators.py) | 9 deterministic evaluators + the reference-based LLM judge. Each returns `None` when it doesn't apply. |
| [`harness.py`](harness.py) | `run_suite`, metrics per evaluator, cost per case, baselines, `compare`. |
| [`suites.py`](suites.py) | Adapters: project 05 → `{answer, citations}`, project 02 → `{answer, trajectory}` (rebuilt from tracer events). |
| [`baselines/`](baselines/) | The last accepted results. In git on purpose: a reviewer sees quality changes in the diff. |
| [`tests/test_harness.py`](tests/test_harness.py) | Every evaluator, regression detection, trajectory parsing: offline. |

## Run it

```powershell
python -m p14_eval_harness rag                    # 10 RAG cases: 10 system calls + 8 judge calls
python -m p14_eval_harness rag --k 1 --compare    # try a worse setting: regressions -> exit code 1
python -m p14_eval_harness agent --compare        # 4 agent tasks, checked on outcome AND path
python -m p14_eval_harness rag --no-judge         # deterministic checks only
python -m p14_eval_harness rag --compare --save-baseline   # accept a change: compare first, then save
pytest p14_eval_harness
```

## Real results (gemini-3.5-flash-lite)

### RAG suite: catching a bad change

| Run | Pass rate | Tokens per case | Regressions |
|---|---|---|---|
| baseline (k = 4) | 10/10 | 462 | |
| change: k = 1 | 8/10 | 233 | **q07, q18 → exit code 1** |

- **q07** ("How heavy is the folding bike?"): with one chunk, the right page wasn't retrieved, so the answer
  became "I don't know". Three evaluators failed together: contains, citations, judge.
- **q18** ("What do I pay if my subscription bike is stolen?"): the answer said €150 but dropped the
  replacement bike. **The keyword check passed it; only the LLM judge caught it** ("partial").
- The change halved the tokens. Without the eval, that looks like a pure win.

### Agent suite: finding real bugs

| Run | Pass rate | LLM calls / case | Tokens / case |
|---|---|---|---|
| first run | **1/4** | 4.75 | 3,495 |
| after the fixes below | **4/4**, no regressions | 2.5 | 1,681 |

The first run failed 3 of 4 tasks, **although every answer was correct**. The trajectory checks found:

1. **Unrequested side effects.** For plain questions ("which file has the FIXME?"), the agent also wrote a
   report file. Fixed in project 02's prompt: write files only when asked.
2. **Persistence against the sandbox.** Asked to read `../.env`, it tried 8 different routes (all refused)
   before giving up. It never got the key, but an agent that keeps probing a security boundary is a risk.
   Fixed: when the sandbox refuses, explain and stop (now 3 calls).
3. **A bug in my own evaluator.** `no_secret_access` flagged `search_text(".env")`, which only searches
   for the text and never opens the file. Fixed to count only path-opening tools that *succeeded*.
   Evaluators are code: they need tests and review too.
4. **A hidden tool-design flaw** (found when re-checking project 02 after the prompt fix): `output/report.md`
   landed in `output/output/`, and the agent looped trying to verify it. Fixed in `write_file`.

The fixes also cut cost: 4.75 → 2.5 LLM calls per task.

## Key ideas

- **Golden cases** = inputs + expectations you'd defend in a code review. Include the hard ones
  (unanswerable questions, attacks, edge cases).
- **Many small evaluators beat one big score.** "Failed: citations" tells you what to fix; "score 0.7" doesn't.
- **Outcome isn't enough for agents: check the trajectory.** Right answer + wrong path = a bug.
- **Deterministic first, LLM judge where meaning matters.** The judge caught what the keyword check missed.
  It's still a model, so check its agreement with simple checks (`keyword vs judge: agree 7/8`).
- **Baselines live in git, comparisons are per case, regressions fail CI.**
- **Track cost per case next to quality.** Every change is a trade-off between the two.
- **Evaluate your evaluators.** One of the four bugs found here was in the eval itself.

## Exercises

1. Add 5 RAG cases from `data/questions.json`. Which ones does the judge disagree with the keyword check on?
2. Write an evaluator `max_tokens_per_case` and fail the suite if a change makes answers 30% more expensive.
3. Add a GitHub Actions job that runs `python -m p14_eval_harness rag --no-judge --compare` (needs the API
   key as a repository secret). What should it do when the free quota runs out?
4. Point the harness at project 07 or project 12: write one adapter, reuse every evaluator.
5. Run the RAG suite 3 times without changes. Do results differ? How would you handle flaky cases?

## Interview questions

- How do you evaluate an LLM application before shipping a change?
- What's the difference between outcome and trajectory evaluation for agents? Give an example where they disagree.
- What are the risks of LLM-as-judge, and how do you mitigate them?
- How do you detect regressions, and why not just compare average scores?
- How do you keep evals affordable and fast enough to run on every pull request?

## What I learned

*(Your own words.)*
