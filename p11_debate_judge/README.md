# 11 · Debate and judge

**Concept: adversarial multi-agent: two agents argue opposite answers, a judge decides, and code checks
the evidence.** Measured against a single model answering directly.

## Why this exists

Project 10's critic *helped* the writer. Here the agents are **opponents**: one must argue "yes", the
other "no". Each is motivated to find the detail the other skipped, such as the 100 km limit, the
800-cycle cap or the €150 excess. A judge then only has to decide who is right, which can be easier than
finding the answer alone.

That's the idea behind *AI safety via debate*: a **weaker judge** (a person, a small model) might
supervise a stronger model by watching two copies argue. This project tests that idea at a small scale,
with a judge that can't see the documents.

## How it works

```
 question ─► YES side: opening ─► NO side: opening ─► YES: rebuttal ─► NO: rebuttal
                                       │ (each turn: code marks every "quote" [verified] or [NOT FOUND])
                                       ▼
                     INFORMED judge (has the documents)   ─► yes/no
                     BLIND judge   (only the debate)       ─► yes/no

 BASELINE: one call, documents included ─► yes/no
```

The **quote check** is what makes the blind judge workable. Debaters must quote the policy word for word;
code looks each quote up in the real documents. A debater can also try to *forge* the marker by writing
`"made-up rule" [verified]` itself, so the code strips any markers a debater writes before adding its own.

## Files (read in this order)

| File | What to look at |
|---|---|
| [`questions.json`](questions.json) | 11 tricky yes/no policy cases with the correct answer and why (4 yes, 7 no). |
| [`debate.py`](debate.py) | Debater, judge and baseline prompts, `verify_quotes()` (with the anti-forgery step), and the debate loop. |
| [`__main__.py`](__main__.py) | One debate shown turn by turn, or `--eval` for all three methods. |
| [`tests/test_debate.py`](tests/test_debate.py) | Turn order, who sees what, quote checking, the forgery attack: offline. |

## Run it

```powershell
python -m p11_debate_judge                    # one debate: 18-month battery with 850 cycles, covered?
python -m p11_debate_judge --id d08
python -m p11_debate_judge --eval             # 11 questions x 7 calls = 77 LLM calls (~3 min)
python -m p11_debate_judge --eval --ids d10,d11   # resume after a rate limit
pytest p11_debate_judge
```

## Real results (gemini-3.5-flash-lite)

| Method | Accuracy | LLM calls | Input tokens |
|---|---|---|---|
| **Baseline** (one call with the documents) | **11/11** | **11** | ~2k per question |
| Debate + informed judge | 11/11 | 66 for both judges | ~13k per question |
| Debate + **blind** judge (no documents) | **11/11** | (same debate) | |

What this shows:

- **On these questions, debate added cost, not accuracy.** The baseline already got every trap right
  (850 cycles > 800, the €150 excess, final-sale clearance items). Debate cost **6× the calls and ~6× the
  tokens** for the same answers. With a strong model and a ~2k-token document, a single careful call wins.
- **The blind judge matched the informed judge, 11/11, without ever seeing the documents.** It relied only
  on the arguments and the code-verified quotes. That's the interesting result: debate + verified evidence
  let a judge with *less information* reach the right answer. That's where debate is worth its cost: when
  the judge can't read everything (a person reviewing a 300-page contract, or a small cheap model
  supervising a big one).
- **28 quotes were marked [NOT FOUND] across 11 debates.** A debater forced to argue the wrong side has
  every reason to stretch the evidence. Not every miss is an invention, though: some are paraphrases put
  in quote marks, or quotes of the *opponent's* words. Either way, the judge is told not to trust them, and
  the evidence it relies on is only what code verified.
- **A forgery attack showed up during development.** After round 1, debaters started copying the
  `[verified]` markers they saw in the transcript into their own text. Harmless here, but the same trick
  lets a dishonest agent vouch for its own fake quote. Only code may mark evidence, so markers written by
  agents are stripped. Agents imitate whatever format they see, including your security markers.
- **Rate limits are part of the design.** At 7 calls per question, the 77-call evaluation hit the free
  tier's per-minute limit (429) once and a 503 "overloaded" once. That's why `--ids` exists to resume.

## Key ideas

- **Adversarial roles surface what a single pass might skip.** Each side hunts for the other's mistakes.
- **Judge the answer, not the rhetoric.** The judge prompt says "decide the correct answer, not who argued better".
- **Verify evidence in code.** Quote-checking turns "who sounds convincing" into "who has real evidence".
- **Never let agents produce trust markers.** Anything an agent writes is untrusted input, even your own format.
- **Compare against the cheap baseline.** Fancy multi-agent setups often lose to one good call; measure first.
- **Where debate pays off: an information gap.** When the judge has less information or ability than the
  debaters, debate helps. When everyone sees the whole document, it's mostly cost.

## Exercises

1. Track *which side* made the unverified quotes. Is it mostly the side arguing the wrong answer?
2. Use a tiny or older model as the blind judge (set it in `judge()`). Does debate help a weaker judge
   more than the baseline does?
3. Remove the quote markers from what the blind judge sees. How often does it now get fooled?
4. Write 5 genuinely ambiguous questions (the policy doesn't say). Does the judge admit uncertainty, or
   pick whoever argued harder?
5. Run with `rounds=1`. Does the rebuttal round ever change a verdict?

## Interview questions

- What is "AI safety via debate", and what problem is it trying to solve?
- Why might debate help a judge that has less information than the debaters?
- How can a multi-agent system be manipulated by one of its own agents? How do you defend against it?
- When is a single LLM call better than a multi-agent system?

## What I learned

*(Your own words.)*
