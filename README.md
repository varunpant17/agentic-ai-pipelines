# Agentic AI Pipelines

17 small, tested projects that build agentic AI from first principles, **in learning order**.
Each project teaches one concept, runs in a few minutes, and has offline tests.

**New here? Read [GUIDE.md](GUIDE.md)**: every project in one page: what it does, how to run it, what could come next.
What's left to do and future ideas: [TODO.md](TODO.md).
All 17 projects on one illustrated page (incl. Docker, Kafka, Playwright): open [docs/projects-overview.html](docs/projects-overview.html) in a browser.

Every project uses the same small toolkit in [`common/`](common/), so each folder contains only its own idea.

## Learning order

Read and run them in this order: each one builds on the previous ones.

| # | Project | Concept | Builds on |
|---|---|---|---|
| **Core loop** ||||
| 01 | [`p01_tool_calling_calculator`](p01_tool_calling_calculator/) | Function calling, the tool loop, JSON schemas | – |
| 02 | [`p02_react_task_agent`](p02_react_task_agent/) | The ReAct loop: think → act → observe, stopping, error recovery | 01 |
| 03 | [`p03_plan_and_execute`](p03_plan_and_execute/) | Planning first, executing step by step, re-planning on failure | 02 |
| 04 | [`p04_mcp_notes_server`](p04_mcp_notes_server/) | Model Context Protocol: tools as a reusable server | 02 |
| **RAG ladder** ||||
| 05 | [`p05_naive_rag`](p05_naive_rag/) | Chunking, embeddings, similarity search, citations | – |
| 06 | [`p06_hybrid_retrieval`](p06_hybrid_retrieval/) | BM25 + dense + fusion + re-ranking, measured hit rates | 05 |
| 07 | [`p07_self_rag`](p07_self_rag/) | Relevance grading, query rewriting, grounded answers | 05, 06 |
| **Memory & context** ||||
| 08 | [`p08_context_compressor`](p08_context_compressor/) | Rolling summary + recent turns: context-window management | – |
| 09 | [`p09_memory_bot`](p09_memory_bot/) | Long-term memory: extracted user profile + vector recall across sessions | 05, 08 |
| **Multi-agent** ||||
| 10 | [`p10_writer_critic`](p10_writer_critic/) | Reflection: draft → rubric score → revise | – |
| 11 | [`p11_debate_judge`](p11_debate_judge/) | Two agents debate, a judge decides, measured against a baseline | 10 |
| 12 | [`p12_supervisor_team`](p12_supervisor_team/) | Supervisor routing a team with shared state (LangGraph) vs a fixed pipeline | 03, 10 |
| **Production layers** ||||
| 13 | [`p13_guardrails`](p13_guardrails/) | Input/tool/output guardrails, approval gate, red-team test set | 01, 02 |
| 14 | [`p14_eval_harness`](p14_eval_harness/) | Golden tasks, success rate, trajectory checks, LLM-as-judge, regressions | 02, 03 |
| 15 | [`p15_model_cascade`](p15_model_cascade/) | Small model first, escalate hard questions: cost vs accuracy | 14 |
| **Agents in the real world** ||||
| 16 | [`p16_web_browsing_agent`](p16_web_browsing_agent/) | A browser as the action space: page views, guarded clicks, grounded prices | 02, 13 |
| 17 | [`p17_event_driven_agent`](p17_event_driven_agent/) | Agents as event consumers: partitions, idempotency, dead letters, rules + LLM | 13, 15 |

## Setup (once)

```powershell
git clone <this repo> ; cd agentic-ai-pipelines
python -m venv .venv
.venv\Scripts\Activate.ps1            # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
copy .env.example .env                # then paste your free Gemini key into .env
python -m common                      # setup check: 1 chat + 1 embedding request
```

Get a free key at https://aistudio.google.com/apikey. The model is set once in `.env` (`GEMINI_MODEL`).

## How to work through a project

Every project folder has the same shape:

```
pXX_name/
├── README.md        ← start here: what you'll learn, how it works, files in reading order, exercises
├── __main__.py      ← the command-line entry point:  python -m pXX_name
├── *.py             ← the project's own code (small, commented)
└── tests/           ← offline tests: run them, read them, break them
```

1. Read the project's `README.md`.
2. Run it: `python -m pXX_name` from the repo root.
3. Open the trace in `runs/pXX_name/` to see every step the agent took.
4. Run its tests: `pytest pXX_name`.
5. Do the exercises. Changing and breaking the code is where the learning happens.

## The shared toolkit: `common/`

| File | What it gives you |
|---|---|
| `config.py` | Settings from `.env`, with clear errors when something is missing |
| `llm.py` | `GeminiLLM` (the real model) and `FakeLLM` (scripted, for tests): same interface |
| `tools.py` | `Tool` + `ToolRegistry`: Pydantic models generate the tool menu and validate arguments |
| `structured.py` | `generate()`: JSON output validated into a Pydantic object, with retry on bad output |
| `agent.py` | `run_tool_loop()`: the agent loop from project 02, packaged for reuse |
| `tracing.py` | `Tracer`: readable console output + a JSON-lines trace file per run |

## Engineering practices used everywhere

- **Tests without the network.** `FakeLLM` scripts the model's answers, so `pytest` is free, fast and deterministic. CI runs it on every push.
- **Never trust model output.** Tool arguments and JSON answers are validated with Pydantic; errors go back to the model so it can fix them.
- **Hard limits.** Every loop has a step cap; every request has a timeout and retries for rate limits.
- **Observability.** Every run writes a trace you can inspect.
- **Secrets stay out of git.** Keys live only in `.env`, which is gitignored.

## Tests

```powershell
pytest                     # every project, offline
pytest p02_react_task_agent  # one project
```
