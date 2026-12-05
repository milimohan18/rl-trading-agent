"""
Redaction gate for text that leaves the app or is stored (governance map, evidence/s21).

Masks API keys, email addresses and long digit strings (card, account or phone numbers)
before text is written to guards.log or sent to LangSmith traces. The agent itself still
sees the original question; this only controls what is logged and traced.

    redact("mail jane@example.com, key gsk_abc123...")  ->  "mail [EMAIL], key [API_KEY]"
"""

from __future__ import annotations

import re
from typing import Any

_PATTERNS = [
    # Provider keys: Groq gsk_, LangSmith lsv2_, Anthropic sk-ant-, OpenAI sk-/sk-proj-.
    (re.compile(r"\b(?:gsk_|lsv2_|sk-ant-|sk-proj-|sk-)[A-Za-z0-9_\-]{8,}"), "[API_KEY]"),
    # "api_key = ...", "token: ...", "password=..." -> keep the label, mask the value.
    (re.compile(r"(?i)\b(api[_-]?key|secret|token|password)(\s*[:=]\s*)\S+"), r"\1\2[SECRET]"),
    (re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b"), "[EMAIL]"),
    # Card numbers written in groups: 4111 1111 1111 1111 / 4111-1111-1111-1111.
    (re.compile(r"\b\d{4}(?:[ \-]\d{4}){2}[ \-]\d{1,7}\b"), "[NUMBER]"),
    # 9+ digits in a row (account, phone, ID numbers). Prices and dates in the trade data
    # are shorter or contain separators, so they are not touched.
    (re.compile(r"\b\d{9,}\b"), "[NUMBER]"),
]


def redact(text: str) -> str:
    """Return text with keys, emails and long digit strings masked."""
    for pattern, replacement in _PATTERNS:
        text = pattern.sub(replacement, text)
    return text


def redact_any(value: Any) -> Any:
    """Redact every string inside a dict/list structure (used for LangSmith payloads)."""
    if isinstance(value, str):
        return redact(value)
    if isinstance(value, dict):
        return {k: redact_any(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(redact_any(v) for v in value)
    return value
