# 08 · Context compressor

**Concept: managing the context window: a rolling summary of old turns + the recent turns word for word.**

## Why this exists

An LLM remembers nothing between calls: every request re-sends the conversation. So turn 50 pays for turns
1–49 again, cost grows with every turn, and eventually the conversation no longer fits in the context window.
Every chat product has to decide **what to send**. This project compares three answers to that question
on the same conversation, with numbers.

| Strategy | What is sent | Trade-off |
|---|---|---|
| `full` | every message | perfect recall; cost grows each turn; breaks at the window limit |
| `window` | the last N messages | cheap and simple; forgets everything older |
| `summary` | a rolling summary + the last N messages | small and stable; costs a summary call now and then; the summary can lose facts |

## How it works

```
 messages: [u1 a1 u2 a2 … u9 a9]   over the token budget?
                │
                ├── old part  [u1 … a6] ──► LLM: "merge into the summary; keep ids, preferences,
                │                             agreements, the LATEST address …" ──► summary
                └── recent    [u7 … a9] kept word for word

 next request = [system prompt] + [summary as a system message] + [recent messages] + [new question]
```

## Files (read in this order)

| File | What to look at |
|---|---|
| [`memory.py`](memory.py) | `ConversationMemory`: the three strategies, the token budget, `compress()`, and the summary prompt. |
| [`bot.py`](bot.py) | A support bot built on it, and the replay-then-quiz evaluation. |
| [`conversation.json`](conversation.json) | A recorded 24-turn support chat: facts planted early, an address that **changes** at turn 18, then a 6-question quiz. |
| [`tests/test_memory.py`](tests/test_memory.py) | Windowing, compression triggers, summary merging, scoring: offline. |

## Run it

```powershell
python -m p08_context_compressor           # compare the three strategies (~20 LLM calls, ~90 s)
python -m p08_context_compressor --chat    # talk to it; type /memory to see the summary
pytest p08_context_compressor
```

The evaluation **replays** the recorded conversation into memory instead of chatting live. That keeps it
cheap (only summary calls and the 6 quiz questions hit the API) and fair: every strategy sees exactly the
same turns.

## Real results (budget 400 tokens, keep the last 6 messages)

| Strategy | Quiz correct | Input tokens for the 6 quiz questions | Summary calls |
|---|---|---|---|
| full | 6/6 | 5,823 | 0 |
| window | 1/6 (really 0/6, see below) | 885 | 0 |
| **summary** | **6/6** | **2,487 (−57%)** | 2 |

What happened:

- **Summary matched full recall at 43% of the cost**, including the trap question: it sent the charger to the
  *new* Rotterdam address, because the summary prompt says to keep only the latest version of changed facts.
  The gap grows with conversation length: full grows every turn, summary stays roughly flat.
- **Window forgot everything older than 3 exchanges**, and in one answer it **invented** an error code
  ("You had the E05 error"). Missing context doesn't just produce "I don't know"; it can produce confident
  hallucinations.
- **Window's one "pass" was a grader false positive**: the answer said it had no record of the agreement but
  happened to contain the word "replacement". Keyword grading again (see project 05); project 14 fixes this.
- **The summary garbled one detail**: one answer called the order number a "model" ("Cargo K2 (model
  VC-88231)"). Each summary is a lossy copy of a copy. In production, keep critical facts (ids,
  addresses) in structured fields, not only in prose. Project 09 does exactly that.

## Key ideas

- **Every turn re-sends the context.** Cost is roughly quadratic in conversation length with `full`.
- **Compress on a budget, not every turn.** The summary call is itself a cost; batching old turns amortises it.
- **Recent turns stay verbatim.** The latest exchange holds the details the next reply needs most.
- **Tell the summariser what matters**: identifiers, preferences, agreements, open tasks, latest values.
  A generic "summarise this" drops exactly those.
- **Test memory with planted facts and changed facts.** A quiz at the end is a cheap, repeatable memory test.
- **Estimate tokens to decide, count them to bill.** `len(text) // 4` is fine for triggers; costs come from
  the API's exact usage numbers.

## Exercises

1. Set `budget_tokens=150`. How many summary calls now, and does recall survive repeated re-summarising?
2. Remove the "keep ONLY the latest version" rule from `SUMMARY_PROMPT`. Which quiz question breaks?
3. Add a fourth strategy, `window_tokens`: keep as many recent messages as fit in the budget.
4. Make the conversation 100 turns long (repeat the middle), and plot quiz tokens per strategy against turns.
5. Store the order number and address in a `facts: dict` next to the summary, extracted with structured
   output. Does the "model VC-88231" mistake go away?

## Interview questions

- Why does a stateless model make long conversations expensive? How does cost grow?
- Compare sliding-window, summarisation and retrieval-based memory.
- What can go wrong with a rolling summary, and how would you detect it?
- How would you handle a user correcting a fact they gave earlier?

## What I learned

*(Your own words.)*
