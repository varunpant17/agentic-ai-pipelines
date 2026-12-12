# 12 · Supervisor team (LangGraph)

**Concept: orchestration: a supervisor LLM routes work between specialist agents that share one state,
built with LangGraph and compared with a fixed pipeline.**

## Why this exists

Projects 10 and 11 had two or three agents in a fixed pattern. Real "agent teams" have specialists, a
shared workspace, and someone deciding who works next. There are two ways to decide:

- **Fixed pipeline (a workflow):** the programmer decides the order once. Predictable and cheap.
- **Supervisor (an agent):** an LLM looks at the current state and picks the next worker each time.
  Flexible (it can skip steps or loop back), but every decision is another LLM call.

LangGraph is the most common library for building both. Here you build both, on the same team, and measure them.

## The team

| Worker | Job | LLM? |
|---|---|---|
| researcher | finds the relevant policy passages (project 06 hybrid search) | **no**: plain code |
| calculator | refunds, totals, credits, with project 01's calculator tools | yes, with tools |
| writer | drafts the customer reply, or fixes it after a rejected review | yes |
| reviewer | approves the reply or lists problems (structured output) | yes |

All four read and write one `TeamState` dict: ticket, notes, calculation, draft, review, route, calls.

## The two graphs

```
FIXED:       START ─► researcher ─► calculator ─► writer ─► reviewer ─► END

SUPERVISOR:  START ─► supervisor ─┬─► researcher ─┐
                         ▲        ├─► calculator ─┤
                         │        ├─► writer ─────┤
                         │        ├─► reviewer ───┤
                         └────────┴───────────────┘   until it routes to FINISH (or hits the step cap)
```

Print the real graphs with `python -m p12_supervisor_team --diagram`. They come out as Mermaid, which GitHub
and VS Code render as diagrams.

LangGraph in four words: **state, nodes, edges, compile.** A node is a function returning a partial state
update; a *conditional edge* is a function that reads the state and returns the next node's name (that's
where the supervisor's decision plugs in). It works with any LLM client; here it's our own `common.llm`.

## Files (read in this order)

| File | What to look at |
|---|---|
| [`team.py`](team.py) | `TeamState` (note `Annotated[list, operator.add]`: append instead of overwrite) and the four workers. |
| [`graphs.py`](graphs.py) | The supervisor prompt, the `Route` model, both graphs, the step cap enforced in code. |
| [`tickets.json`](tickets.json) | 6 support tickets; 4 need arithmetic, 2 don't. |
| [`tests/test_team.py`](tests/test_team.py) | Fixed order, skipping, looping back after a rejected review, the step cap: offline. |

## Run it

```powershell
python -m p12_supervisor_team                   # supervisor on ticket t1 (refund after 40 km), step by step
python -m p12_supervisor_team --id t2 --fixed   # the fixed pipeline on a simple question
python -m p12_supervisor_team --eval            # both on all 6 tickets (~75 LLM calls, ~4 min)
python -m p12_supervisor_team --diagram         # the graphs as Mermaid (no API call)
pytest p12_supervisor_team
```

## Real results (gemini-3.5-flash-lite)

| Method | Correct | LLM calls | Per ticket |
|---|---|---|---|
| Supervisor | 6/6 | 51 | 8.5 |
| **Fixed pipeline** | **6/6** | **25** | **4.2** |

What happened:

- **Both answered every ticket correctly**, including the arithmetic: €1,971 refund (10% restocking fee),
  €414 Flex credit, €3,380 with free shipping, €845 paid in total after a theft.
- **The supervisor made sensible decisions.** It skipped the calculator for "Are you open on Saturday?" and
  "What does E07 mean?", and used it for the four money questions.
- **It still cost twice as much.** Every routing decision is an LLM call: 4–5 supervisor calls per ticket,
  against the 1 cheap call the fixed pipeline "wastes" running the calculator on tickets that don't need it.
- **Its main advantage never triggered.** The reviewer approved every first draft, so the supervisor never
  needed to loop back to the writer. On harder tickets, where reviews fail, that flexibility matters (the
  tests show it working).
- **Rate limits.** ~75 calls in 4 minutes repeatedly hit the free tier's per-minute limit. The shared client
  now waits with exponential backoff and jitter on per-minute limits, and fails fast with a clear message on
  the daily quota. The run finished without intervention.

**The lesson companies learned the expensive way:** start with a fixed workflow. Add an LLM router only where
the path really varies per input and the variation is worth an extra call per step. A common hybrid is a
fixed pipeline with *one* LLM decision (e.g. "does this need maths?") or a code rule (reviewer rejected →
writer again).

## Key ideas

- **Workflow vs agent**: who decides the next step, your code or the model?
- **Shared state** replaces passing messages around; reducers (`operator.add`) say how updates merge.
- **Not every agent needs an LLM.** The researcher is a function: fast, free, deterministic.
- **Caps in code, not in prompts.** `MAX_WORKER_STEPS` and LangGraph's `recursion_limit` stop a supervisor
  that never says FINISH (tested by a supervisor that always picks "researcher").
- **Every LLM decision has a price.** Count calls per task, not just accuracy.

## Exercises

1. Make the fixed pipeline smarter without an LLM: skip the calculator when the ticket has no number in it.
   How close does it get to the supervisor's routes at the fixed pipeline's cost?
2. Add a loop to the fixed graph: reviewer rejected → writer again (max 2 times), using a conditional edge.
3. Make the reviewer stricter (e.g. "the reply must mention the return label cost") and rerun `--eval`.
   Does the supervisor's loop-back now earn its cost?
4. Add LangGraph checkpointing (`MemorySaver`) so a ticket can pause for a human to approve the draft.
5. Replace the supervisor's LLM with a cheaper, smaller model. Does routing quality drop?

## Interview questions

- What's the difference between a workflow and an agent? When would you pick each?
- How does a supervisor/router multi-agent system work? What does it cost?
- How do you stop an LLM-controlled loop from running forever?
- What is LangGraph's state, and what are reducers for?
- How would you add human approval to an agent graph?

## What I learned

*(Your own words.)*
