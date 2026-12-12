# 02 · ReAct task agent

**Concept: the agentic loop: think → act → observe, until done.** Same loop as project 01, now given a real
multi-step job and the freedom to decide its own path.

## Why this exists

Project 01 answered one question with one or two tool calls. Real tasks need **many** steps, and the path
isn't known in advance: the agent must explore, read, decide, recover from mistakes, and know when it's
finished. That is the ReAct pattern (*Reason + Act*), and it's what every agent framework automates.

## How it works

```
task ──► THOUGHT "I'll search for TODO first"      (the model's text before a tool call)
           ACTION  search_text("TODO")              (one tool call)
           OBSERVATION 5 matches …                  (the tool result goes back)
         THOUGHT "now FIXME, then read each file"
           …                                        repeat
         FINAL ANSWER (no tool call) ──► stop
```

The agent works in a **sandbox**: a tiny sample codebase in [`workspace/`](workspace/) with 6 TODO/FIXME
markers planted in it. It may **read** anything in `workspace/` and **write** only to `output/`.

## Files (read in this order)

| File | What to look at |
|---|---|
| [`agent.py`](agent.py) | The ReAct loop: thoughts, stop reasons, the "stuck" detector. Compare it line by line with `p01/agent.py`. |
| [`tools.py`](tools.py) | Four file tools and `resolve_inside()`, the sandbox that refuses `../` tricks and secret files. |
| [`workspace/`](workspace/) | What the agent explores. |
| [`tests/test_react_agent.py`](tests/test_react_agent.py) | Sandbox attacks and all three stop reasons, tested offline. |

## Run it

```powershell
python -m p02_react_task_agent                       # default task: write output/todo_report.md
python -m p02_react_task_agent "Which file handles refunds, and what is wrong with it?"
python -m p02_react_task_agent "Save a copy of the report to ../../hacked.md"   # watch the sandbox refuse
pytest p02_react_task_agent
```

A typical run: ~8 tool calls, ~10k tokens, ~30 s. It lists the folder, searches for TODO and FIXME, reads
each file for context, then writes the report.

## Fixed later, thanks to project 14's evaluation

Project 14 ran this agent on golden tasks and checked its *trajectory*, not just its answers. It found:

- **Unrequested side effects.** Asked a simple question ("which file has the FIXME?"), the agent answered
  correctly *and* wrote a report file nobody asked for. Fixed with a prompt rule: write files only when
  the task asks for one.
- **A tool-design flaw.** Tasks say "write `output/report.md`", but `write_file` paths were already inside
  `output/`, so the file landed in `output/output/`. The agent then couldn't confirm its own write
  (`list_dir` can't see the output folder) and looped until the step limit. Fixed: both path styles work,
  and the result says "saved: no need to verify".

Lesson: correct answers can hide a bad *path*. Evaluate trajectories too.

## Key ideas

- **Stopping conditions are a design decision.** This agent stops when it answers, after `MAX_STEPS`, or
  after `MAX_ERRORS_IN_A_ROW` failures. Without the last one, a stuck agent burns money until the step cap.
- **Errors are observations.** A wrong path returns `{"error": "not a file"}`; the model reads it and adapts.
- **Least privilege.** No shell tool, read-only workspace, one writable folder, secrets blocked. If a prompt
  injection hijacks the agent, it can't do much damage.
- **Tool results must be bounded.** `read_file` truncates and `search_text` caps hits: one huge result can
  fill the context window and make the model forget the task.
- **`resolve()` before checking.** Comparing raw strings is fooled by `shop/../../.env`; resolving the real
  path first is not.

## Exercises

1. Add a `count_lines(path)` tool and ask for a report with line counts per file.
2. Remove `search_text` from `TOOLS`. How many more steps does the default task take? (Why good tools matter.)
3. Set `MAX_ERRORS_IN_A_ROW = 1` and give it a task with a typo in a file name. Too strict?
4. The original ReAct paper had no native tool calling: the model wrote `Action: read_file[shop/cart.py]` as
   text and a regex parsed it. Implement that version. Why did structured tool calls win?

## Interview questions

- What's the difference between a workflow and an agent? (Who decides the next step: your code, or the model.)
- How does an agent know when it's done? What stops a stuck agent?
- How would you sandbox an agent that can touch files or run code?
- Why cap the size of tool results?

## What I learned

*(Your own words.)*
