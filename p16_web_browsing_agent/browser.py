"""Two browsers with the same small interface: goto / click / type.

- `PlaywrightBrowser` drives a real Chromium (JavaScript, cookies, real HTTP). Install once:
      pip install playwright
      python -m playwright install chromium
- `MemoryBrowser` fetches pages by calling a Python function: no browser, no network. The offline tests use it,
  and so can you if Playwright isn't installed. It understands links and GET forms, which is all the demo
  shops need.

Both keep `history`: every page the agent has seen. The agent's price reports are later checked against
this history, so the agent can't report a price it never actually saw.
"""
from __future__ import annotations

from typing import Callable
from urllib.parse import urlencode, urljoin, urlsplit

from p16_web_browsing_agent.page import JS_SELECTOR, PageView, parse

Fetch = Callable[[str], tuple[int, str]]          # path ("/shop/search?q=x") -> (status, html)

# Numbers the interactive elements exactly like page.py does (document order, same selector).
TAG_JS = f"""() => {{
  document.querySelectorAll('[data-aid]').forEach(e => e.removeAttribute('data-aid'));
  document.querySelectorAll('{JS_SELECTOR}').forEach((e, i) => e.setAttribute('data-aid', String(i + 1)));
}}"""


class BrowserError(RuntimeError):
    """An action that can't be done (unknown element, page not reachable): reported to the model."""


class _Base:
    def __init__(self):
        self.history: list[PageView] = []
        self.current: PageView | None = None

    def _seen(self, page: PageView) -> PageView:
        self.current = page
        self.history.append(page)
        return page

    def _element(self, number: int):
        if self.current is None:
            raise BrowserError("no page is open yet: use open_url first")
        el = self.current.elements.get(number)
        if el is None:
            raise BrowserError(f"there is no element [{number}] on this page")
        return el

    def close(self) -> None:
        pass


class MemoryBrowser(_Base):
    def __init__(self, fetch: Fetch, host: str = "shops.local"):
        super().__init__()
        self.fetch, self.host = fetch, host
        self._values: dict[tuple[int, str], str] = {}

    def goto(self, url: str) -> PageView:
        parts = urlsplit(url)
        if parts.netloc and parts.netloc != self.host:
            raise BrowserError(f"cannot reach {parts.netloc} (the in-memory browser only serves {self.host})")
        status, html = self.fetch(parts.path + (f"?{parts.query}" if parts.query else ""))
        self._values = {}
        return self._seen(parse(html, f"http://{self.host}{parts.path}" + (f"?{parts.query}" if parts.query else ""), status))

    def click(self, number: int) -> PageView:
        el = self._element(number)
        if el.kind == "link" and el.href:
            return self.goto(urljoin(self.current.url, el.href))
        if el.submit and el.form is not None:
            return self._submit(el.form)
        return self._seen(self.current)           # e.g. "Accept cookies": nothing to load in this browser

    def type(self, number: int, text: str, submit: bool = True) -> PageView:
        el = self._element(number)
        if el.kind not in {"input", "textarea"} or el.form is None or not el.name:
            raise BrowserError(f"element [{number}] is not a text field")
        self._values[(el.form, el.name)] = text
        return self._submit(el.form) if submit else self.current

    def _submit(self, form_index: int) -> PageView:
        form = self.current.forms[form_index]
        query = urlencode({name: self._values.get((form_index, name), "") for name in form.fields})
        return self.goto(urljoin(self.current.url, form.action) + "?" + query)


class PlaywrightBrowser(_Base):
    def __init__(self, headless: bool = True, timeout_ms: int = 10_000):
        super().__init__()
        from playwright.sync_api import sync_playwright   # optional dependency: imported only when used

        self._pw = sync_playwright().start()
        self._browser = self._pw.chromium.launch(headless=headless)
        self.page = self._browser.new_page()
        self.page.set_default_timeout(timeout_ms)

    def _view(self, status: int = 200) -> PageView:
        self.page.wait_for_load_state("domcontentloaded")
        self.page.evaluate(TAG_JS)
        return self._seen(parse(self.page.content(), self.page.url, status))

    def goto(self, url: str) -> PageView:
        try:
            response = self.page.goto(url, wait_until="domcontentloaded")
        except Exception as e:                            # DNS error, refused connection, timeout ...
            raise BrowserError(f"could not open {url}: {str(e).splitlines()[0]}") from None
        return self._view(response.status if response else 0)

    def click(self, number: int) -> PageView:
        self._element(number)
        self.page.click(f'[data-aid="{number}"]')
        return self._view()

    def type(self, number: int, text: str, submit: bool = True) -> PageView:
        self._element(number)
        selector = f'[data-aid="{number}"]'
        self.page.fill(selector, text)
        if submit:
            self.page.press(selector, "Enter")
        return self._view()

    def close(self) -> None:
        self._browser.close()
        self._pw.stop()
