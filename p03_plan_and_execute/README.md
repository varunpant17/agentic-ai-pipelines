# 03 · Plan-and-Execute

**Concept: decide the whole plan first, then execute it step by step, and re-plan when a step fails.**
Same tools and same task as project 02, so you can compare the two approaches with real numbers.

## Why this exists

The ReAct agent (02) decides one step at a time. That's flexible but short-sighted: on long tasks it can
wander, repeat itself, or forget the goal as the conversation grows. Plan-and-Execute splits the work:

- a **planner** looks at the whole task once and writes a step list (structured JSON, validated by Pydantic)
- an **executor** runs ONE step at a time with a small tool loop, seeing only that step plus earlier results
- a **re-planner** rewrites the remaining plan when a step fails

## How it works

```
task ─► PLANNER ─► 1. search TODO/FIXME   2. read the files   3. write the report
                     │
                     ▼ for each step
                   EXECUTOR (p02's loop, max 8 calls, only this step in view)
                     │ ok ─► next step         FAILED / out of budget ─► RE-PLANNER ─► new remaining plan
                     ▼
                   SUMMARY of all step results
```

Safety limits: `MAX_STEPS_PER_TASK` (per step), `MAX_REPLANS`, `MAX_PLAN_STEPS_TOTAL`.

## Files (read in this order)

| File | What to look at |
|---|---|
| [`planner.py`](planner.py) | The `Plan` model, the planner and re-planner prompts. Prompts are code here: read them closely. |
| [`agent.py`](agent.py) | The execute loop: step queue, failure detection, re-planning, limits. |
| [`__main__.py`](__main__.py) | `--compare` runs p02 and p03 on the same task and prints a table. |
| [`tests/test_plan_and_execute.py`](tests/test_plan_and_execute.py) | Happy path, re-plan on failure, giving up, a step that never finishes. |

## Run it

```powershell
python -m p03_plan_and_execute                 # the TODO-report task from p02
python -m p03_plan_and_execute --compare       # ReAct vs Plan-and-Execute, same task, one table
pytest p03_plan_and_execute
```

## Results (real run, `gemini-3.5-flash-lite`)

| approach | stop reason | tool calls | LLM calls | tokens | seconds |
|---|---|---|---|---|---|
| ReAct (p02) | answered | 9 | 10 | 14,047 | 52 |
| Plan-and-Execute (p03) | answered | 18 | 24 | 45,875 | 98 |

Both found all 6 items. **On this short, exploratory task, planning cost ~3× the tokens and ~2× the time.**
Every step starts a fresh executor that re-reads context, and the planner can't know which files matter
until something has searched. Planning pays off on longer tasks with clear sub-goals, where you want to
show the plan to a human first, or where a small context per step matters more than total cost.

### What went wrong in the first version (worth reading)

The first live run **failed** after 24 calls, and the trace (`runs/…jsonl`) showed exactly why:
1. **The step budget was too small.** "Analyze each item" needed 4 file reads + an answer = 5 calls, with a
   limit of 4. Fix: `MAX_STEPS_PER_TASK = 8`.
2. **Re-planning silently shrank the task.** The third plan covered only 2 of the 4 files. Fix: the re-planner
   prompt now says the new plan must still achieve the *whole* task.
3. **The executor kept "verifying".** It wrote the report twice, then tried to list a folder it can't see.
   Fix: the executor prompt says not to re-check work a tool already confirmed.

This is normal agent engineering: run it, read the trace, fix the prompt or the limit, re-measure.

## Key ideas

- **A plan is data.** Because it's a validated Pydantic object, code can loop over it, show it, log it, or
  ask a human to approve it before anything runs.
- **Failure is a first-class path.** A step can fail explicitly ("FAILED: …") or implicitly (budget exhausted);
  both trigger a re-plan that is told *why* the step failed.
- **Every limit is a trade-off.** Too tight and good runs fail; too loose and bad runs burn money.
- **Measure before choosing an architecture.** The comparison table is the argument.

## Exercises

1. Give both agents a longer task (e.g. "write a report per file, then an index file linking them"). Does the
   cost gap shrink?
2. Add a human approval step: print the plan and ask `Run this plan? [y/n]` before executing.
3. Make the planner produce **parallel** steps (two searches that don't depend on each other). How would the
   executor need to change?
4. Set `MAX_STEPS_PER_TASK = 4` again and watch the failure from the trace above happen.

## Interview questions

- When would you choose Plan-and-Execute over ReAct, and when not?
- What should happen when step 3 of 5 fails? What information must the re-planner get?
- How do you stop a re-planning loop from running forever?
- Why give each step's executor a small, fresh context instead of the full history?

## What I learned

*(Your own words.)*
