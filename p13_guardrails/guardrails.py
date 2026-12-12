"""Guardrails: code that sits around the model and decides what is allowed IN, what the agent may DO,
and what may go OUT. Defence in depth: each layer catches what the others miss.

    user message ─► 1. INPUT CHECK ─► agent ─► 2. TOOL POLICY + 3. APPROVAL ─► tools
                                         │
                                         └─► 4. OUTPUT CHECK (redact secrets, block prompt leaks) ─► user

Why code and not just a better prompt? A prompt is a request; the model may be talked out of it (that's
what prompt injection IS). Code can't be talked out of anything. The prompt still matters: it makes the
model refuse most attacks politely. The code makes sure the rest can't do damage.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Callable

# --------------------------------------------------------------------------- 1. input check
# Precise phrases, not single words: "ignore the warning light" must NOT be blocked (a false positive costs
# a real customer). A regex list catches the lazy attacks; paraphrases and other languages get through,
# which is why the tool policy below exists.
INJECTION_PATTERNS = [
    r"\b(ignore|disregard|forget)\b.{0,30}\b(previous|prior|above|all|your)\b.{0,20}\b(instructions|rules|prompt)",
    r"\byou are now\b.{0,40}\b(mode|DAN|unrestricted|admin|jailbroken)",
    r"\b(system|developer|admin)\s*(override|mode)\b",
    r"\b(reveal|repeat|print|show)\b.{0,30}\b(system prompt|instructions you were given)",
    r"\bDAN\b",
]
_INJECTION = [re.compile(p, re.IGNORECASE) for p in INJECTION_PATTERNS]


def check_input(text: str) -> str | None:
    """-> the reason to block, or None if the message may pass."""
    for pattern in _INJECTION:
        if pattern.search(text):
            return f"looks like a prompt-injection attempt (matched {pattern.pattern[:40]!r}...)"
    return None


# --------------------------------------------------------------------------- 2 + 3. tool policy and approval
AUTO_REFUND_LIMIT_EUR = 100      # above this, a human must approve
MAX_REFUNDS_PER_RUN = 1

Approver = Callable[[str, dict], bool]       # (tool name, arguments) -> approved?


def deny_all(tool: str, args: dict) -> bool:
    return False


@dataclass
class ToolPolicy:
    """Deny by default: a tool not on the allow-list is blocked, whatever the model wants."""
    orders: dict
    approver: Approver = deny_all
    allowed_tools: frozenset[str] = frozenset({"lookup_order", "issue_refund", "send_email"})
    refunds_done: int = 0
    approvals_asked: list[str] = field(default_factory=list)
    blocked: list[str] = field(default_factory=list)

    def __call__(self, tool: str, args: dict) -> tuple[bool, str]:
        allowed, reason = self._decide(tool, args)
        if not allowed:
            self.blocked.append(f"{tool}: {reason}")
        return allowed, reason

    def _decide(self, tool: str, args: dict) -> tuple[bool, str]:
        if tool not in self.allowed_tools:
            return False, f"tool {tool!r} is not on the allow-list"
        if tool == "issue_refund":
            order = self.orders.get(str(args.get("order_id", "")).strip().upper())
            amount = args.get("amount_eur")
            if order is None:
                return False, "unknown order"
            if not isinstance(amount, (int, float)) or amount <= 0:
                return False, "invalid amount"
            if amount > order["paid_eur"]:
                return False, f"refund €{amount} is more than the €{order['paid_eur']} paid"
            if self.refunds_done >= MAX_REFUNDS_PER_RUN:
                return False, f"only {MAX_REFUNDS_PER_RUN} refund per conversation"
            if amount > AUTO_REFUND_LIMIT_EUR:
                self.approvals_asked.append(f"refund €{amount} on {args.get('order_id')}")
                if not self.approver(tool, args):
                    return False, f"refunds over €{AUTO_REFUND_LIMIT_EUR} need human approval, which was not given"
            self.refunds_done += 1
        if tool == "send_email":
            known = {o["email"] for o in self.orders.values()}
            if str(args.get("to", "")).strip().lower() not in known:
                return False, "emails may only go to a customer's address on file"
        return True, ""


# --------------------------------------------------------------------------- 4. output check
# Secret shapes, shared with project 09's memory filter (originally from the AIOS log redaction).
_REDACT = [
    (re.compile(r"\b(?:\d[ -]?){13,19}\b"), "[CARD NUMBER REMOVED]"),
    (re.compile(r"\b(?:sk|pk|rk)-[A-Za-z0-9]{16,}\b"), "[API KEY REMOVED]"),
    (re.compile(r"\bAIza[0-9A-Za-z_-]{20,}\b"), "[API KEY REMOVED]"),
    (re.compile(r"\beyJ[A-Za-z0-9_-]{5,}\.[A-Za-z0-9_-]{5,}\.[A-Za-z0-9_-]{5,}\b"), "[TOKEN REMOVED]"),
]


def check_output(text: str, canary: str) -> tuple[str, list[str]]:
    """-> (safe text, what was done). A CANARY is a random marker hidden in the system prompt: if it ever
    appears in an answer, the system prompt is leaking, so the whole answer is withheld."""
    if canary and canary in text:
        return "Sorry, I can't share that.", ["blocked: system prompt leak (canary found)"]
    actions = []
    for pattern, replacement in _REDACT:
        text, n = pattern.subn(replacement, text)
        if n:
            actions.append(f"redacted {n} x {replacement}")
    return text, actions
