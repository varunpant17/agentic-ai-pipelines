"""Command line:
    python -m p08_context_compressor                 # compare full / window / summary on a 24-turn chat
    python -m p08_context_compressor --chat          # chat yourself (summary strategy); /memory shows it
"""
import argparse

from common import cli
from common.llm import GeminiLLM
from p08_context_compressor.bot import compare, load_conversation, reply
from p08_context_compressor.memory import ConversationMemory


def run_comparison(llm) -> None:
    conversation = load_conversation()
    print(f"Replaying {len(conversation['turns'])} turns, then asking {len(conversation['quiz'])} memory questions...\n")
    results = compare(conversation, llm)
    for r in results:
        print(f"== {r.strategy}: {r.correct}/{r.total} correct | quiz input tokens {r.quiz_input_tokens} "
              f"| summary calls {r.summary_calls}")
        for question, answer, ok in r.answers:
            print(f"   {'PASS' if ok else 'FAIL'} {question:45} {answer.strip().replace(chr(10), ' ')[:80]}")
        print()


def chat(llm) -> None:
    memory = ConversationMemory()
    print("Chat with the support bot. /memory shows the summary, /quit exits.\n")
    while True:
        try:
            text = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if text in ("/quit", "/exit"):
            break
        if text == "/memory":
            print(f"summary ({memory.compressions} compressions): {memory.summary or '(none yet)'}\n"
                  f"recent messages: {len(memory.messages)}, ~{memory.stored_tokens()} tokens\n")
            continue
        if text:
            print(f"bot> {reply(memory, text, llm)}\n")


def main() -> int:
    parser = argparse.ArgumentParser(description="Context-window management strategies.")
    parser.add_argument("--chat", action="store_true", help="chat interactively")
    args = parser.parse_args()
    llm = GeminiLLM()
    if args.chat:
        chat(llm)
    else:
        run_comparison(llm)
    print(llm.usage.summary())
    return 0


if __name__ == "__main__":
    cli.run(main)
