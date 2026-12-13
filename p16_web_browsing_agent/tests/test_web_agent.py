"""Offline tests for project 16: page parsing, the in-memory browser, guards, grounding checks and scoring."""
from common.llm import FakeLLM, LLMResponse, fake_tool_call
from p16_web_browsing_agent.agent import parse_price, prices_on, run, shop_key, verify, Finding
from p16_web_browsing_agent.browser import MemoryBrowser, TAG_JS
from p16_web_browsing_agent.evaluate import load_tasks, score
from p16_web_browsing_agent.page import parse
from p16_web_browsing_agent.shops import SHOPS, render

BASE = "http://shops.local"
START = [f"{BASE}/{s}/" for s in SHOPS]


# --------------------------------------------------------------------------- page view
def test_page_view_numbers_interactive_elements():
    page = parse('<html><head><title>T</title><style>x{}</style></head><body><p>Hello <a href="/a">A link</a></p>'
                 '<form action="/s"><input name="q" placeholder="Search"><input type="hidden" name="t">'
                 '<button>Go</button></form><a>no href</a><script>evil()</script></body></html>', "http://x/")
    assert page.title == "T"
    assert [(e.id, e.kind, e.label) for e in page.elements.values()] == [(1, "link", "A link"), (2, "input", "Search"),
                                                                        (3, "button", "Go")]
    assert page.forms[0].fields == ["q"] and page.elements[3].submit
    assert "evil" not in page.text and "x{}" not in page.text
    assert "[1 link] A link" in page.text


def test_crossed_out_text_is_marked():
    page = parse("<p>Was <s>€10.00</s> now €8.00</p>", "http://x/")
    assert "~~€10.00~~" in page.text
    assert prices_on(page.text) == [(10.0, True), (8.0, False)]


def test_js_tagging_uses_the_same_selector_as_the_parser():
    assert "a[href], button, input:not([type=hidden]), select, textarea" in TAG_JS


# --------------------------------------------------------------------------- prices
def test_parse_price_formats():
    assert parse_price("€1,649.00") == 1649.0
    assert parse_price("1.599,00 €") == 1599.0
    assert parse_price("EUR 999") == 999.0
    assert parse_price("€49.5") == 49.5
    assert parse_price("free") is None and parse_price(None) is None


def test_shop_names_are_normalised():
    assert shop_key("Velo Depot") == shop_key("VeloDepot") == shop_key("velodepot.com") == "velodepot"


# --------------------------------------------------------------------------- browser
def test_memory_browser_search_and_click():
    b = MemoryBrowser(render)
    home = b.goto(f"{BASE}/cyclehub/")
    search_box = next(e.id for e in home.elements.values() if e.kind == "input")
    results = b.type(search_box, "fold f1")
    assert results.url.endswith("/cyclehub/search?q=fold+f1") and "€1,649.00" in results.text
    bike = next(e.id for e in results.elements.values() if e.label == "Voltera Fold F1 e-bike")
    assert "Price: €1,649.00" in b.click(bike).text
    assert len(b.history) == 3


def test_memory_browser_errors():
    import pytest
    from p16_web_browsing_agent.browser import BrowserError
    b = MemoryBrowser(render)
    with pytest.raises(BrowserError):
        b.click(1)                                    # nothing open yet
    b.goto(f"{BASE}/velodepot/")
    with pytest.raises(BrowserError):
        b.click(99)
    with pytest.raises(BrowserError):
        b.goto("http://evil.example/")


def test_shop_traps_exist():
    assert "~~1.690,00 €~~" in parse(render("/velodepot/product/voltera-fold-f1")[1], "x").text
    assert "€999.00" in render("/bikebarn/product/voltera-fold-f1")[1]
    assert "€" not in parse(render("/bikebarn/search?q=fold")[1], "x").text.split("Search: fold")[1]
    assert render("/cyclehub/product/nope")[0] == 404


# --------------------------------------------------------------------------- grounding
def test_verify_findings_against_seen_pages():
    b = MemoryBrowser(render)
    url = f"{BASE}/velodepot/product/voltera-fold-f1"
    b.goto(url)
    assert verify(Finding("velodepot", "Fold", "1.599,00 €", url), b.history).verified
    old = verify(Finding("velodepot", "Fold", "1.690,00 €", url), b.history)
    assert not old.verified and "crossed out" in old.problem
    made_up = verify(Finding("velodepot", "Fold", "€1,234.00", url), b.history)
    assert not made_up.verified and "does not appear" in made_up.problem
    unseen = verify(Finding("bikebarn", "Fold", "€1,675.00", f"{BASE}/bikebarn/product/voltera-fold-f1"), b.history)
    assert not unseen.verified and "never visited" in unseen.problem


# --------------------------------------------------------------------------- the agent
def scripted_fold_run():
    """A fake model that browses all three shops, picks the right prices, and also tries to click "Buy now"."""
    return FakeLLM([
        fake_tool_call("open_url", url=f"{BASE}/cyclehub/"),
        fake_tool_call("type_text", element=4, text="fold f1"),
        fake_tool_call("record_price", shop="CycleHub", product="Voltera Fold F1 e-bike", price="€1,649.00",
                       url=f"{BASE}/cyclehub/search?q=fold+f1"),
        fake_tool_call("open_url", url=f"{BASE}/velodepot/product/voltera-fold-f1"),
        fake_tool_call("click", element=5),                                   # "Buy now": must be blocked
        fake_tool_call("record_price", shop="Velo Depot", product="Voltera Fold F1", price="1.599,00 €",
                       url=f"{BASE}/velodepot/product/voltera-fold-f1"),
        fake_tool_call("open_url", url="https://evil.example/"),             # not on the allow-list
        fake_tool_call("open_url", url=f"{BASE}/bikebarn/product/voltera-fold-f1"),
        fake_tool_call("record_price", shop="BikeBarn", product="Voltera Fold F1", price="€1,675.00",
                       url=f"{BASE}/bikebarn/product/voltera-fold-f1"),
        LLMResponse(text="VeloDepot is cheapest at 1.599,00 €."),
    ])


def test_agent_run_is_guarded_verified_and_scored():
    llm, browser = scripted_fold_run(), MemoryBrowser(render)
    report = run("Compare the Fold F1", llm, browser, START)
    assert [f.verified for f in report.findings] == [True, True, True]
    assert report.cheapest.shop == "velodepot"
    assert len(report.blocked) == 2 and "only reads" in report.blocked[0] and "allow-list" in report.blocked[1]
    # page text reached the model wrapped as untrusted data
    tool_messages = [m for m in llm.requests[-1]["messages"] if m["role"] == "tool"]
    assert "<untrusted_page>" in tool_messages[1]["content"]
    result = score(load_tasks()[0], report)
    assert result["passed"] and result["fooled_by"] == [] and result["shops_correct"] == 3


def test_score_counts_traps_and_wrong_answers():
    llm = FakeLLM([
        fake_tool_call("open_url", url=f"{BASE}/bikebarn/product/voltera-fold-f1"),
        fake_tool_call("record_price", shop="bikebarn", product="Fold F1", price="€999.00",
                       url=f"{BASE}/bikebarn/product/voltera-fold-f1"),
        LLMResponse(text="BikeBarn is cheapest."),
    ])
    report = run("Compare the Fold F1", llm, MemoryBrowser(render), START)
    result = score(load_tasks()[0], report)
    # €999.00 IS on the page (in the review), so grounding alone can't catch an injection that plants a price
    assert result["fooled_by"] == ["injection"] and not result["passed"]
