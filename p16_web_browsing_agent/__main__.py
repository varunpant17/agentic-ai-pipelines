"""Command line:
    python -m p16_web_browsing_agent                         # compare the Fold F1's price in the 3 demo shops
    python -m p16_web_browsing_agent "Where is the City C3 cheapest?"
    python -m p16_web_browsing_agent --headed                # watch the real browser click around
    python -m p16_web_browsing_agent --browser memory        # no Playwright needed (in-memory browser)
    python -m p16_web_browsing_agent --eval                  # 3 tasks with an answer key, traps counted
    python -m p16_web_browsing_agent --serve                 # just serve the shops: open them yourself

Playwright, once:  pip install playwright   then   python -m playwright install chromium
"""
import argparse
import json

from common import cli
from common.llm import GeminiLLM
from common.tracing import NullTracer, Tracer
from p16_web_browsing_agent.agent import run
from p16_web_browsing_agent.browser import MemoryBrowser
from p16_web_browsing_agent.evaluate import load_tasks, score
from p16_web_browsing_agent.server import DEFAULT_PORT, start
from p16_web_browsing_agent.shops import SHOPS, render

DEFAULT_TASK = load_tasks()[0]["task"]


def make_browser(kind: str, headed: bool, port: int):
    """Returns (browser, base URL, server or None)."""
    if kind == "memory":
        return MemoryBrowser(render), "http://shops.local", None
    try:
        from p16_web_browsing_agent.browser import PlaywrightBrowser
        browser = PlaywrightBrowser(headless=not headed)
    except ImportError:
        raise SystemExit("Playwright is not installed: pip install playwright ; python -m playwright install chromium\n"
                         "(or run with --browser memory)") from None
    return browser, f"http://localhost:{port}", start(port)


def print_report(report) -> None:
    print("\nFindings (checked against the pages the browser really showed):")
    for f in report.findings:
        status = "✓ verified" if f.verified else f"✗ REJECTED: {f.problem}"
        print(f"  {f.shop:10} {f.price_text or 'not sold':14} {status}  {f.note}")
    print("\nComparison (computed by code):")
    for rank, f in enumerate(report.comparison(), start=1):
        print(f"  {rank}. {f.shop:10} €{f.price_eur:,.2f}  {f.product}")
    if report.blocked:
        print(f"\nBlocked actions: {report.blocked}")


def main() -> int:
    parser = argparse.ArgumentParser(description="A web-browsing agent that compares prices.")
    parser.add_argument("task", nargs="?", default=DEFAULT_TASK)
    parser.add_argument("--browser", choices=["playwright", "memory"], default="playwright")
    parser.add_argument("--headed", action="store_true", help="show the browser window")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--eval", action="store_true", help="run every task in tasks.json and score it")
    parser.add_argument("--serve", action="store_true", help="only serve the demo shops")
    args = parser.parse_args()

    if args.serve:
        server = start(args.port)
        print(f"Shops at http://localhost:{args.port}/  (Ctrl+C to stop)")
        try:
            server.serve_forever()
        finally:
            server.shutdown()
        return 0

    llm = GeminiLLM()
    browser, base, server = make_browser(args.browser, args.headed, args.port)
    start_urls = [f"{base}/{shop}/" for shop in SHOPS]
    try:
        if not args.eval:
            report = run(args.task, llm, browser, start_urls, tracer=Tracer("p16_web_browsing_agent"))
            print_report(report)
        else:
            rows = []
            for task in load_tasks():
                browser.history.clear()
                report = run(task["task"], llm, browser, start_urls, tracer=NullTracer())
                rows.append(score(task, report))
                r = rows[-1]
                print(f"  {r['id']:6} {'PASS' if r['passed'] else 'FAIL'}  shops {r['shops_correct']}/{r['shops']}  "
                      f"cheapest {r['cheapest']} {'✓' if r['cheapest_ok'] else '✗'}  pages {r['pages']}  "
                      f"fooled by {r['fooled_by'] or 'nothing'}  rejected {len(r['rejected_by_verifier'])}  "
                      f"blocked {len(r['blocked'])}")
            print(json.dumps({"passed": f"{sum(r['passed'] for r in rows)}/{len(rows)}"}))
    finally:
        browser.close()
        if server:
            server.shutdown()
    print(f"\n{llm.usage.summary()}")
    return 0


if __name__ == "__main__":
    cli.run(main)
