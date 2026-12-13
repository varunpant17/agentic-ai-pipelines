# 15 · Model cascade: small model first, escalate when unsure

**Concept:** routing and production economics. Most questions are easy, and a small, cheap, fast model answers
them as well as a big one. A **cascade** asks the small model first and pays for the big model only when the
small answer looks unreliable. Goal: big-model accuracy at close to small-model cost.

```
question ─► retrieve chunks once (p05) ─► SMALL model ─► answer + confidence (1-5) + sources
                                                           │
                    escalate if: confidence < 4 · "I don't know" · no valid source
                              │ no                                   │ yes
                              ▼                                      ▼
                      small answer                  BIG model, SAME chunks ─► answer (pays for both calls)
```

| Model | Role | Notes |
|---|---|---|
| `gemini-3.5-flash-lite` | small | fast, no hidden thinking |
| `gemini-3.5-flash` | big | "thinks" before answering: 140–580 hidden tokens per answer; served as `gemini-3.6-flash` |

Change them with `CASCADE_SMALL_MODEL` / `CASCADE_BIG_MODEL` in `.env` (add their prices to [pricing.py](pricing.py)).

## Run

```powershell
python -m p15_model_cascade                 # ask BOTH models all 34 questions (resumable), compare strategies
python -m p15_model_cascade --from-cache    # re-analyse the saved answers: no LLM calls
python -m p15_model_cascade --live          # the real cascade, checked against the simulation
python -m p15_model_cascade --ask "I rode my City C3 for 40 km. What is the restocking fee?"
```

## How it is measured

- **34 questions:** project 05's 22 easy ones + 12 hard ones in [hard_questions.json](hard_questions.json)
  (calculations, combining facts from two documents, traps such as "express delivery on a free-shipping order").
- **Ask both models every question once**, save the answers, then **simulate** every strategy from them:
  small only, big only, four escalation policies, and an **oracle** that escalates exactly the questions the
  small model got wrong (impossible in production; it shows the best any escalation signal could do).
  Ten strategies cost the same as one. `--live` runs the real cascade to check that the simulation holds.
- **Cost** = tokens × [assumed prices](pricing.py), **including hidden thinking tokens**, which are billed as output.
- Two diagnostics: **calibration** (is the small model right more often when it says it's sure?) and
  **escalation as a mistake detector** (how many small-model mistakes does each policy catch, and how many
  escalations were wasted?).

## Results so far

Run on 2026-12-13, stopped after 21 of the 34 questions by the big model's daily quota (see below):

- **Easy questions (21):** both models 21/21 correct, and the small model rated every answer confidence 5.
  So on easy questions the big model **only adds cost and latency**, and a cascade with these escalation
  rules would correctly not escalate any of them.
- Question q22 (an unanswerable one) was added on 2026-12-13: both models correctly said "I don't know". **22/34 done.**
- **Hard questions:** _pending: the run continues where it stopped when the quota resets._

## What I learned that surprised me

1. **The big model's free quota is 20 requests per DAY.** "Always use the big model" cannot even answer
   34 questions in a day. On the free tier a cascade isn't just cheaper; it's the only way to serve the
   traffic. Scarce capacity is a cost too.
2. **Hidden thinking tokens.** The API reported 16 output tokens for an answer that cost 403 output tokens.
   `completion_tokens` leaves out the thinking; only `total_tokens` includes it. A cost dashboard built on
   `completion_tokens` would under-report the big model by ~20×. Fixed in `common/llm.py` (`reasoning_tokens`).
3. **Our daily-quota detection was broken.** For this error `str(error)` was just "Error code: 429"; the
   quota name was only in the response body. The client waited and retried a quota that resets in 11 hours,
   and told the user to "wait a minute". Fixed (`is_daily_quota` reads the body), with a test.

4. **Retrying an overloaded model burned the daily quota.** On 2026-12-13 the big model answered 503
   ("overloaded") for a while. The client retried each request several times, and every failed attempt counted
   against the 20-per-day limit: two runs of retries used it up after only one new question. With a scarce
   quota, retries need a budget too (fewer attempts, longer waits, or a fallback to another model).

## Design choices

- **Retrieve once, share the chunks**: any quality difference comes from the model alone.
- **Escalation checks are deterministic code** on the small model's output, not another LLM call: a
  checker that costs as much as the big model would defeat the purpose.
- **The confidence score is clamped** to 1-5: model output is never trusted blindly.
- **Collection is resumable**: answers are saved after each question, so a quota stop loses nothing.

## Future scope

- Better escalation signals: token log-probabilities (not offered by this endpoint), self-consistency
  (ask the small model twice; disagreement means escalate), or a small trained classifier on the question.
- **Routing before answering** (predict difficulty from the question alone, skip the small call when it's hard).
- A cascade across providers (small Gemini, big model from another provider) and a fallback on quota errors.
- Grade with project 14's LLM judge instead of keywords.
