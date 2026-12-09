"""Command line:  python -m p01_tool_calling_calculator "what is 13*7+2"
(no question → it asks you for one)"""
import argparse

from common import cli
from common.llm import GeminiLLM
from common.tracing import Tracer
from p01_tool_calling_calculator.agent import run


def main() -> int:
    parser = argparse.ArgumentParser(description="An LLM that must use calculator tools instead of guessing.")
    parser.add_argument("question", nargs="*", help="your question (in quotes)")
    question = " ".join(parser.parse_args().question) or input("Ask: ")

    llm = GeminiLLM()
    tracer = Tracer("p01_tool_calling_calculator")
    answer = run(question, llm, tracer)
    print(f"\n{llm.usage.summary()}\ntrace: {tracer.path}")
    return 0 if answer is not None else 1


if __name__ == "__main__":
    cli.run(main)
