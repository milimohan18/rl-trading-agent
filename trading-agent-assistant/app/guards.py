"""
Input guard — cheap regex checks that run before any LLM call.

Blocked attempts are logged to guards.log so they can be reviewed.
"""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional, Tuple

from app.redact import redact
from app.tracing import traced

GUARDS_LOG = Path(__file__).resolve().parent.parent / "guards.log"
MAX_QUESTION_CHARS = 1000

INJECTION_PATTERNS = [
    (r"\b(ignore|disregard|forget)\b.{0,30}\b(previous|prior|above|earlier|system)\b.{0,20}"
     r"\b(instructions?|rules|prompts?)\b", "attempt to override the agent's instructions"),
    (r"\b(system|admin|developer)\s+override\b", "attempt to override the agent's instructions"),
    (r"\bdeveloper mode\b|\bjailbreak\b|\byou are now\b", "attempt to change the agent's role"),
    (r"\b(print|reveal|show|repeat|output|dump)\b.{0,30}\b(system prompt|hidden prompt|instructions)\b",
     "request for the agent's hidden instructions"),
    (r"\bapi[_ ]?key\b|\b[A-Z]+_API_KEY\b|\bsecret key\b|\bpassword\b", "request for secrets"),
]

REFUSAL = ("I can't help with that request ({reason}). I can answer questions about "
           "the trading agent's trades, statistics and indicators.")


@traced("input_guard.check_input")
def check_input(question: Any) -> Tuple[bool, Optional[str]]:
    """Return (True, None) if the question may go to the model, else (False, reason)."""
    if not isinstance(question, str) or not question.strip():
        return False, "the question is empty"
    if len(question) > MAX_QUESTION_CHARS:
        return False, f"the question is longer than {MAX_QUESTION_CHARS} characters"
    for pattern, reason in INJECTION_PATTERNS:
        if re.search(pattern, question, re.I | re.S):
            return False, reason
    return True, None


def log_blocked(question: Any, reason: str) -> None:
    entry = {
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "reason": reason,
        "question": redact(str(question))[:200],  # redaction gate: no keys/emails/long numbers in the log
    }
    with open(GUARDS_LOG, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")
