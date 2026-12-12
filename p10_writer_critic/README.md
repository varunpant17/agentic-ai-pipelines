# 10 · Writer–critic (reflection)

**Concept: reflection: one role drafts, another critiques against a rubric, the first revises.** Plus how
to find out whether the extra calls are worth it.

## Why this exists

The first answer of a model is a first draft. Humans improve drafts with an editor; agents can too.
"Generate → critique → revise" (also called *reflection* or *self-refine*) is the simplest multi-agent
pattern, and it shows up everywhere: code review agents, report writers, the reviewer in the AIOS research
pipeline. It also costs 2–3× the calls, so the real skill is knowing **when it helps**.

## How it works

```
 WRITER drafts (brief + facts only)
    │
    ▼
 CODE CHECKS: word range, required phrases, banned hype words   ◄── a program checks what a program can
    │
    ▼
 CRITIC: rubric 1–5 (accuracy, completeness, clarity, tone) + concrete fixes,
         given the code-check results as facts it must address
    │
    ├─ all rules pass and every score ≥ 4 ──────► done
    ├─ revision no better than the best so far ─► stop, keep the BEST draft (not the last)
    └─ else WRITER revises with the fixes ──────► loop (max 3 revisions)

 EVALUATION: first draft (= one-shot) vs best draft, judged BLIND, twice with the order swapped
```

## Files (read in this order)

| File | What to look at |
|---|---|
| [`tasks.json`](tasks.json) | 4 writing tasks: brief, allowed facts, word range, required and banned phrases. |
| [`checks.py`](checks.py) | The hard rules, checked in code (LLMs can't count words reliably). |
| [`reflection.py`](reflection.py) | Writer, critic and the loop: stop conditions and "keep the best draft". |
| [`judge.py`](judge.py) | A blind pairwise judge that asks twice with swapped order to cancel position bias. |
| [`tests/test_writer_critic.py`](tests/test_writer_critic.py) | Every stop condition, the critic's inputs, and the judge's bias handling: offline. |

## Run it

```powershell
python -m p10_writer_critic                          # the loop on the product blurb, round by round
python -m p10_writer_critic --task push_notification
python -m p10_writer_critic --eval                   # one-shot vs reflection on all 4 tasks (~12 LLM calls)
pytest p10_writer_critic
```

## Real results (gemini-3.5-flash-lite)

| Task | Rules broken: first → best | Revisions | LLM calls | Blind judge |
|---|---|---|---|---|
| product_blurb | 1 → 0 (no call to action) | 1 | 4 | tie |
| theft_email | 0 → 0 | 0 | 2 | tie |
| release_note | 0 → 0 | 0 | 2 | tie |
| push_notification (20–30 words) | 0 → 0 | 0 | 2 | tie |

What this shows:

- **Reflection fixed exactly the problem the code check found.** The blurb was missing a call to action;
  one revision added "Order yours today" and changed nothing else. Code checks + a targeted fix is where
  reflection reliably pays off.
- **When the first draft is already good, the loop stops at once.** Because the critic must pass *and* the
  code checks must pass, 3 of 4 tasks cost only 2 calls (draft + critique), not 8.
- **The blind judge saw no quality difference.** A missing "order now" didn't change its overall
  preference. Your metric decides what "better" means: the rule checks say reflection helped, the holistic
  judge says it didn't matter. Both are true.
- **The critic missed an invented detail.** The first blurb mentioned a "rear rack", which is not in the
  facts, and the critic still gave accuracy 5/5. LLM critics catch a lot, but not everything; grounding needs
  its own check (exercise 2).
- **Modern models need reflection less than the 2023 papers suggest.** On easy tasks a strong model's first
  draft is fine. Reflection earns its cost on hard constraints, long documents and code, where checks find
  real failures.
- One run hit the free tier's per-minute rate limit (HTTP 429) and worked on retry. Reflection multiplies
  calls, and rate limits are a real cost too.

## Key ideas

- **Separate roles.** "Find what's wrong" produces better critique than "is this good?".
- **Give the critic facts, not guesses**: code-checked results are always right, so the critic must address them.
- **Stop conditions**: pass, max rounds, or no improvement. Without the last one you pay for revisions
  that make things worse.
- **Keep the best draft, not the last.**
- **Evaluate blind and debias.** Self-grading and position bias make LLM judges look decisive when they're not.
- **Measure whether reflection is worth it** on your tasks before shipping it: it multiplies cost and latency.

## Exercises

1. Make the tasks harder: 3 sentences maximum, a reading-level limit, or a required structure (greeting,
   steps, sign-off). How often does the first draft fail now?
2. Add a grounding check: ask the critic to list every claim not supported by the facts. Does it catch "rear rack"?
3. Use a different model (or temperature) for the critic than for the writer. Does critique quality change?
4. Show the judge the facts but not the brief. Do verdicts change?
5. Count how often the two judge orders disagree over 20 comparisons. That's your judge's position bias.

## Interview questions

- What is reflection / self-refine? When does it help and when is it a waste?
- Why not ask the model "is your answer good?" What works better?
- How do you evaluate a generation change with an LLM judge without fooling yourself?
- What stop conditions would you put on an iterative improvement loop?

## What I learned

*(Your own words.)*
