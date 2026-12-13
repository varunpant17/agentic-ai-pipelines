"""Turn HTML into what the model sees: readable text with NUMBERED interactive elements.

Raw HTML is far too long and noisy for a model (styles, scripts, layout markup), and screenshots need a
vision model. Browser agents therefore usually show a simplified, accessibility-tree-like view:

    Price: 1.599,00 €
    [7 button] Add to cart
    [8 link] Voltera Fold F1

The model acts by element NUMBER ("click 8"), never by CSS selector: it can't invent selectors that don't exist,
and the action space stays small. Crossed-out text (<s>, <del>) is shown as ~~text~~, because a sale page
holds two prices and the model must know which one is no longer valid.

Both browsers (the real Playwright one and the in-memory test one) use this parser, and both number the
elements in document order, so element [8] is the same thing in both.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from html.parser import HTMLParser

INTERACTIVE = {"a", "button", "input", "select", "textarea"}
BLOCK = {"p", "div", "li", "ul", "ol", "h1", "h2", "h3", "h4", "header", "footer", "main", "section", "form",
         "blockquote", "tr", "table", "br", "article", "nav"}
SKIP = {"script", "style", "noscript", "template", "svg"}
STRIKE = {"s", "del", "strike"}
# Same rule in JavaScript, for the real browser (browser.py tags the elements with data-aid="N").
JS_SELECTOR = "a[href], button, input:not([type=hidden]), select, textarea"


@dataclass
class Element:
    id: int
    kind: str                     # link | button | input | select | textarea
    label: str = ""
    href: str | None = None
    name: str | None = None       # form field name
    form: int | None = None       # index into PageView.forms
    submit: bool = False          # a button that submits its form


@dataclass
class Form:
    action: str
    method: str
    fields: list[str] = field(default_factory=list)


@dataclass
class PageView:
    url: str
    title: str
    text: str
    elements: dict[int, Element]
    forms: list[Form]
    status: int = 200

    def for_model(self, max_chars: int = 3500) -> str:
        body = self.text if len(self.text) <= max_chars else self.text[:max_chars] + "\n… (page truncated)"
        return f"URL: {self.url}\nTitle: {self.title}\nStatus: {self.status}\n\n{body}"


class _Parser(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.out: list[str] = []
        self.elements: dict[int, Element] = {}
        self.forms: list[Form] = []
        self.title = ""
        self._skip = 0
        self._in_title = False
        self._open: list[Element] = []          # a/button/select/textarea whose label is being read
        self._form: int | None = None

    def handle_starttag(self, tag, attrs):
        a = {k: (v or "") for k, v in attrs}
        if tag in SKIP:
            self._skip += 1
            return
        if tag == "title":
            self._in_title = True
            return
        if self._skip:
            return
        if tag in BLOCK:
            self.out.append("\n")
        if tag in STRIKE:
            self.out.append("~~")
        if tag == "form":
            self.forms.append(Form(a.get("action", ""), a.get("method", "get").lower()))
            self._form = len(self.forms) - 1
        if tag not in INTERACTIVE or (tag == "a" and "href" not in a) or (tag == "input" and a.get("type") == "hidden"):
            return
        n = len(self.elements) + 1
        kind = {"a": "link"}.get(tag, tag)
        el = Element(n, kind, href=a.get("href") if tag == "a" else None, name=a.get("name") or None,
                     form=self._form if tag != "a" else None,
                     submit=tag == "button" and a.get("type", "submit") == "submit" and self._form is not None)
        self.elements[n] = el
        if el.name and el.form is not None:
            self.forms[el.form].fields.append(el.name)
        if tag == "input":
            el.label = a.get("placeholder") or a.get("aria-label") or el.name or ""
            self.out.append(f" [{n} input] {el.name or ''} '{el.label}' ")
        else:
            self.out.append(f" [{n} {kind}] ")
            self._open.append(el)

    def handle_endtag(self, tag):
        if tag in SKIP:
            self._skip = max(0, self._skip - 1)
            return
        if tag == "title":
            self._in_title = False
            return
        if self._skip:
            return
        if tag in STRIKE:
            self.out.append("~~")
        if tag in {"a", "button", "select", "textarea"} and self._open:
            self._open.pop()
        if tag == "form":
            self._form = None
        if tag in BLOCK:
            self.out.append("\n")

    def handle_data(self, data):
        if self._in_title:
            self.title += data
            return
        if self._skip:
            return
        self.out.append(data)
        for el in self._open:
            el.label = (el.label + " " + data.strip()).strip()


def parse(html_text: str, url: str, status: int = 200) -> PageView:
    parser = _Parser()
    parser.feed(html_text)
    text = "".join(parser.out)
    text = re.sub(r"[ \t]+", " ", text)
    text = "\n".join(line.strip() for line in text.splitlines())
    text = re.sub(r"\n{2,}", "\n", text).strip()
    return PageView(url, parser.title.strip(), text, parser.elements, parser.forms, status)
