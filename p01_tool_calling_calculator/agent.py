"""The whole agent: a loop around the LLM.

    1. Send the conversation + the tool menu to the model.
    2. The model either ANSWERS (done) or asks for TOOLS.
    3. We run the tools and append their results to the conversation.
    4. Go to 1.

This loop is the heart of every agent you will ever build. Frameworks hide it;
here you see every line.
"""
from common.llm import tool_message
from common.tracing import NullTracer, Tracer
from p01_tool_calling_calculator.tools import TOOLS

SYSTEM_PROMPT = (
    "You are a helpful assistant with calculator tools. "
    "For ANY arithmetic you MUST call a tool: never compute in your head. "
    "For questions that need no math, answer directly without tools."
)

MAX_STEPS = 5  # safety cap: a confused model can never loop forever


def run(question: str, llm, tracer: Tracer | None = None) -> str | None:
    """Answer `question`, letting the model call calculator tools. Returns None if MAX_STEPS is hit."""
    tracer = tracer or NullTracer()
    tracer.event("question", question)

    # The conversation. The model is stateless: we send ALL of it on every call.
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]

    for _ in range(MAX_STEPS):
        response = llm.chat(messages, tools=TOOLS.schemas())
        messages.append(response.as_message())  # remember what the model said / asked for

        if not response.tool_calls:  # no tools requested: this is the final answer
            tracer.event("answer", response.text or "")
            return response.text

        for call in response.tool_calls:  # the model may ask for several tools at once
            tracer.event("tool_call", f"{call.name}({call.arguments})")
            result = TOOLS.execute(call.name, call.arguments)  # validates arguments, never crashes
            tracer.event("tool_result", str(result))
            messages.append(tool_message(call.id, result))  # hand the result back to the model

    tracer.event("warning", f"Stopped after {MAX_STEPS} steps without a final answer.")
    return None
