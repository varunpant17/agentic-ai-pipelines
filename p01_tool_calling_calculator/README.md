# 01 · Tool-calling calculator

**Concept: function calling and the tool loop.** The first agent, and the base of everything after it.

## Why this exists

An LLM predicts text; it doesn't calculate. Ask it `48213 * 9177` and it may produce a confident wrong
number. Instead of fixing the model, we give it **tools** (real Python functions) and let it decide when to use them.

## How it works

```
question ──► LLM ──► answer? ──yes──► done
              ▲         │ no: "call evaluate('13*7+2')"
              │         ▼
              └── result ◄── our code runs the tool
```

1. We send the conversation **plus a tool menu** (JSON schemas) to the model.
2. The model either answers, or replies with a **tool call**: a tool name and JSON arguments.
3. **Our code** validates the arguments, runs the function, and appends the result to the conversation.
4. Repeat until the model answers, or until `MAX_STEPS` (a safety cap).

The model never executes anything. It only asks.

## Files (read in this order)

| File | What to look at |
|---|---|
| [`agent.py`](agent.py) | The loop. ~20 lines of logic: this is the whole agent. |
| [`tools.py`](tools.py) | The functions, the Pydantic models that become the tool menu, and a **safe** evaluator. |
| [`__main__.py`](__main__.py) | Command-line entry point. |
| [`tests/test_calculator.py`](tests/test_calculator.py) | How to test an agent without calling the real model. |
| [`../common/tools.py`](../common/tools.py) | How a Pydantic model becomes a tool schema and validates arguments. |

## Run it

```powershell
python -m p01_tool_calling_calculator "what is 13*7+2"
python -m p01_tool_calling_calculator "hi, how are you?"
python -m p01_tool_calling_calculator "what is 6*7, and then add 4 to it"
pytest p01_tool_calling_calculator
```

What to watch: 🔧 is the model asking for a tool, 📦 is the result we send back, ✅ is the answer.
The second question uses no tool at all: the model **decides**.
Every run also writes a trace file in `runs/p01_tool_calling_calculator/`.

## Key ideas

- **The tool description is a prompt.** The model picks tools by reading `description`. Vague description → wrong tool.
- **Validate everything the model sends.** Arguments arrive as JSON text written by a model: they can be missing, wrong types, or malicious. Pydantic checks them before the function runs.
- **Errors go back to the model, not up the stack.** `1/0` returns `{"error": "division by zero"}`; the model reads it and explains.
- **Never `eval()` model output.** `evaluate` parses the expression into a tree and allows only numbers and operators. Try `__import__('os')` in the tests.
- **Always cap the loop.** `MAX_STEPS` guarantees the agent stops.

## Exercises

1. Add a `subtract` tool: a function plus one `Tool(...)` line in `tools.py`. Ask "what is 10 minus 3?".
2. Make the `add` description vague ("does stuff") and ask "2+2". Does the model still pick it?
3. Set `MAX_STEPS = 1` and ask the two-step question. What happens, and why?
4. Write a test for an `"unknown tool"` request using `fake_tool_call("divide", ...)`.

## Interview questions

- What exactly does the model return when it "calls a function"? (A name + JSON arguments; your code runs it.)
- Why send the whole conversation every call? (The model is stateless.)
- How do you stop an agent from looping forever? (Step cap, plus stopping conditions.)
- Why is `eval()` on model output dangerous, and what do you do instead?

## What I learned

*(Write 5–10 lines in your own words. This is the part employers read.)*
