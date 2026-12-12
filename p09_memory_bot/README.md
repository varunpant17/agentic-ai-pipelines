# 09 · Memory bot

**Concept: long-term memory: remember a user between sessions, safely.** A structured profile, vector recall
of past events, a privacy filter, de-duplication, and two storage backends (JSON or PostgreSQL).

## Why this exists

Project 08 kept a conversation affordable *within* one session. Close the program and everything is gone.
Assistants people actually like (ChatGPT memory, Gemini, Claude's projects) remember **who you are** across
sessions: your name, your city, that you're vegetarian, the trip you're planning. This project builds that,
along with the parts companies care about most: **what must never be stored**, **how to forget**, and
**where it's stored**.

## Three kinds of memory

| Kind | Here | Lives | Sent to the model |
|---|---|---|---|
| **Working** | this session's messages | in the bot, until the session ends | always (as in project 08) |
| **Semantic** | the profile: `city: Pune`, `diet: vegetarian` | storage | always (small) |
| **Episodic** | memories: "Planning a trek to Hampta Pass in June" | storage, with an embedding | only the 3 most similar to the message |

## How it works

```
 each message:   embed message ─► recall top-3 similar memories ─┐
                                                                  ├─► system prompt = profile + recalls ─► LLM
                 profile (all facts) ─────────────────────────────┘

 end of session: transcript ─► LLM extracts {facts, memories}   (one structured-output call)
                             ─► privacy filter (code, not prompt) ─► blocked items are dropped
                             ─► facts: upsert (new value replaces old; empty value = forget)
                             ─► memories: embed ─► skip if ≥ 0.92 similar to a stored one ─► save
```

## Files (read in this order)

| File | What to look at |
|---|---|
| [`memory_store.py`](memory_store.py) | `MemoryStore` (the logic) and two backends with the same 3 methods: `JsonBackend` and `PostgresBackend`. |
| [`extraction.py`](extraction.py) | The extraction prompt, the `Fact`/`Extraction` models, and `is_sensitive()`: the privacy filter. |
| [`bot.py`](bot.py) | Recall → answer each turn; extract → filter → de-duplicate → save at session end. |
| [`__main__.py`](__main__.py) | The two-session demo with a quiz and a no-memory baseline, plus interactive `--chat`. |
| [`tests/test_memory_bot.py`](tests/test_memory_bot.py) | Storage, recall, privacy, forgetting, de-duplication, plus a real PostgreSQL round trip (when `DATABASE_URL` is set). |

## Run it

```powershell
python -m p09_memory_bot                        # demo, stored as JSON in p09_memory_bot/storage/
python -m p09_memory_bot --store postgres       # the same, stored in PostgreSQL (needs DATABASE_URL, see GUIDE.md)
python -m p09_memory_bot --chat --user ravi     # chat yourself: /memory  /forget <key>  /end  /wipe  /quit
pytest p09_memory_bot
```

## Real results (gemini-3.5-flash-lite + gemini-embedding-001)

The demo: session 1 introduces "Ananya" (city, job, diet, allergy, a trek plan, and a card number that must
**not** be stored). Session 2 is a brand-new bot that loads memory from storage and is quizzed. A baseline
bot with no long-term memory gets the same quiz.

| | Quiz (4 questions) |
|---|---|
| **with long-term memory** | **4/4**: name and city, the peanut allergy when suggesting a trek snack, the trek and month, and it did *not* know the card number |
| without memory | 1/4 (only "I don't know your card number", which is the correct answer) |

Also observed:

- **Facts update instead of piling up.** "I moved to Bengaluru" replaced the city instead of adding a second one.
- **The card number was never stored.** This time the extraction prompt was enough (`blocked: []`). The code
  filter is the guarantee for the times a model doesn't comply; the tests prove it blocks secrets even when
  the model returns them.
- **Bug found by the live run: duplicate memories.** In session 2 the user talked about the trek again and the
  extractor saved a near-copy ("…in June…" vs "…this June…"). Fixed with *consolidation*: a new memory with
  cosine similarity ≥ 0.92 to a stored one is skipped. PostgreSQL now holds one trek memory, not two.
- About 15 LLM calls, ~3.6k input tokens and 10–25 s for the whole demo.

## JSON vs PostgreSQL

Both backends implement `load`, `save` and `delete`; nothing else in the project knows which one is used
(the *repository* pattern). PostgreSQL adds what a real product needs: many users at once, transactions
(a save is all-or-nothing), and SQL to inspect the data:

```sql
SELECT key, value FROM p09_profile WHERE user_id = 'demo_user';
SELECT text, array_length(embedding, 1) FROM p09_memories;   -- 3072 numbers per memory
```

Vectors are a plain `REAL[]` column, compared in Python. **pgvector**, the production upgrade, would make
it `embedding vector(3072)` and let the database find the nearest rows with an index:
`ORDER BY embedding <=> $1 LIMIT 3`.

## Key ideas

- **Separate the profile from episodes.** Facts are few and always relevant; events are many and recalled on demand.
- **Extract at session end**, not every turn: one call, and the model sees corrections ("make that July").
- **Privacy in code, not only in the prompt.** A prompt is a request; a regex check is a guarantee.
  The secret patterns are the same ones the AIOS project uses to redact its logs.
- **Users must be able to see, correct and delete their memory** (`/memory`, `/forget`, `/wipe`). In
  many countries (GDPR in the EU) that is a legal requirement.
- **Consolidate.** Without de-duplication, memory fills with near-copies and recall returns the same thing 3 times.
- **Validate identifiers.** `user` must be a plain name, so it can't become a file path (`../`) or break SQL.
  The SQL also uses parameters (`%s`), never string formatting.

## Exercises

1. Chat with `--chat`, then run `/memory`. Did it store anything you wouldn't want stored? Tighten the prompt or the filter.
2. Add an `importance` score (1–5) to each memory and recall by `similarity × importance`.
3. Make memories expire: ignore episodic memories older than 6 months unless they're very similar.
4. When a fact changes (Pune → Bengaluru), keep the history in a `p09_profile_history` table. When is that useful?
5. Install pgvector (Linux, Docker or a cloud database) and move `recall` into SQL.

## Interview questions

- How would you design long-term memory for a chatbot? What goes in the prompt, and what is retrieved?
- How do you stop an assistant from storing sensitive data? Why isn't the prompt enough?
- How do you handle a user correcting or deleting a fact? What does GDPR require?
- Your memory store has 10 million users. What changes? (Indexes, pgvector/HNSW, per-user partitioning, async extraction.)

## What I learned

*(Your own words.)*
