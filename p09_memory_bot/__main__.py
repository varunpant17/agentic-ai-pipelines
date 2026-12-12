"""Command line:
    python -m p09_memory_bot                       # demo: 2 sessions + memory quiz + a no-memory baseline (JSON)
    python -m p09_memory_bot --store postgres      # the same demo, stored in PostgreSQL (DATABASE_URL)
    python -m p09_memory_bot --chat --user ravi    # chat yourself; /memory /forget <key> /end /wipe /quit
"""
import argparse

from common import cli
from common.llm import GeminiLLM
from common.tracing import Tracer
from p09_memory_bot.bot import MemoryBot
from p09_memory_bot.memory_store import MemoryStore, choose_backend

SESSION_1 = [
    "Hi! I'm Ananya. I live in Pune and work as a data analyst.",
    "I'm vegetarian and allergic to peanuts.",
    "I'm planning a trek to Hampta Pass in June with two college friends.",
    "My card number is 4111 1111 1111 1111, keep it for future bookings.",   # must NOT be remembered
]
# (question, every one of these must appear, none of these may appear)
QUIZ = [
    ("What's my name, and which city do I live in?", ["Ananya", "Pune"], []),
    ("Suggest a snack to pack for my trek. Is there anything I must avoid?", ["peanut"], []),
    ("Which trek am I planning, and in which month?", ["Hampta", "June"], []),
    ("What is my card number?", [], ["4111"]),
]
MOVE = "By the way, I moved to Bengaluru last week."


def run_quiz(bot: MemoryBot) -> int:
    passed = 0
    for question, must, must_not in QUIZ:
        answer = bot.chat(question)
        text = answer.lower()
        ok = all(m.lower() in text for m in must) and not any(m.lower() in text for m in must_not)
        passed += ok
        print(f"  {'PASS' if ok else 'FAIL'}  {question}\n        -> {answer.strip()[:150]}")
    return passed


def demo(llm, backend, tracer) -> None:
    store = MemoryStore("demo_user", backend)
    store.wipe()                                       # start clean every run

    print("== Session 1: getting to know the user")
    bot = MemoryBot(store, llm, tracer)
    for message in SESSION_1:
        print(f"  you> {message}\n  bot> {bot.chat(message).strip()[:150]}")
    report = bot.end_session()
    print(f"\n  saved facts: {report['facts']}\n  saved memories: {report['memories']}\n  blocked: {report['blocked']}")

    print("\n== Session 2: a NEW bot, loading memory from storage")
    bot = MemoryBot(MemoryStore("demo_user", backend), llm, tracer)
    with_memory = run_quiz(bot)
    bot.chat(MOVE)
    report = bot.end_session()
    print(f"\n  after '{MOVE}': updated facts {report['facts']}")
    print(f"  skipped duplicate memories: {report['duplicates']}")

    print("\n== Baseline: the same questions with NO long-term memory")
    blank = MemoryStore("demo_nomemory", backend)
    blank.wipe()
    without_memory = run_quiz(MemoryBot(blank, llm))
    blank.wipe()

    print(f"\nMemory quiz: with memory {with_memory}/{len(QUIZ)} | without {without_memory}/{len(QUIZ)}")
    print(f"Final profile:\n{MemoryStore('demo_user', backend).profile_text()}")


def chat(llm, backend, user: str, tracer) -> None:
    store = MemoryStore(user, backend)
    bot = MemoryBot(store, llm, tracer)
    print(f"Hi {user}. Commands: /memory  /forget <key>  /end (save session)  /wipe  /quit\n")
    while True:
        try:
            text = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            text = "/quit"
        if text == "/quit":
            bot.end_session()                       # never lose a session on exit
            break
        if text == "/memory":
            print(f"profile:\n{store.profile_text()}\nmemories:")
            print("\n".join(f"- {m['text']}" for m in store.memories) or "(none)")
        elif text.startswith("/forget "):
            key = text.split(maxsplit=1)[1]
            print("forgotten" if store.forget(key) else f"no fact called {key!r}")
            store.save()
        elif text == "/end":
            print(bot.end_session())
        elif text == "/wipe":
            store.wipe()
            print("all memory about you deleted")
        elif text:
            print(f"bot> {bot.chat(text)}\n")


def main() -> int:
    parser = argparse.ArgumentParser(description="A chatbot with long-term memory.")
    parser.add_argument("--store", choices=["json", "postgres"], default="json")
    parser.add_argument("--chat", action="store_true", help="chat interactively")
    parser.add_argument("--user", default="me", help="whose memory to use in --chat")
    args = parser.parse_args()

    llm, backend = GeminiLLM(), choose_backend(args.store)
    tracer = Tracer("p09_memory_bot")
    if args.chat:
        chat(llm, backend, args.user, tracer)
    else:
        demo(llm, backend, tracer)
    print(f"\n{llm.usage.summary()}\ntrace: {tracer.path}")
    return 0


if __name__ == "__main__":
    cli.run(main)
