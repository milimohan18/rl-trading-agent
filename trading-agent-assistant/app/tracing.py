"""
Optional LangSmith tracing.

Tracing is on only when LANGSMITH_TRACING=true AND LANGSMITH_API_KEY is set (in .env or
the environment). Otherwise every decorator here returns the function unchanged, so the
app runs exactly as without LangSmith: no network calls, no warnings.

    LANGSMITH_API_KEY=...
    LANGSMITH_TRACING=true
    LANGSMITH_PROJECT=trading-agent-assistant
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Callable

from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent.parent / ".env")

TAGS = ["v2-after-fixes"]
PROJECT = os.getenv("LANGSMITH_PROJECT", "trading-agent-assistant")


def enabled() -> bool:
    return (os.getenv("LANGSMITH_TRACING", "").strip().lower() == "true"
            and bool(os.getenv("LANGSMITH_API_KEY", "").strip()))


if enabled():
    try:
        from langsmith import traceable as _traceable
        from langsmith.wrappers import wrap_openai as _wrap_openai
    except ImportError:  # langsmith not installed: run untraced
        _traceable = None
        _wrap_openai = None
else:
    _traceable = None
    _wrap_openai = None


def traced(name: str, run_type: str = "chain") -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """@traced("name") -> a LangSmith run when tracing is on, the plain function otherwise."""
    if _traceable is None:
        return lambda fn: fn
    return _traceable(name=name, run_type=run_type, tags=TAGS, project_name=PROJECT)


def wrap_llm_client(client: Any) -> Any:
    """Trace each OpenAI-compatible (Groq/OpenAI) call: prompt, response, tokens."""
    if _wrap_openai is None:
        return client
    try:
        return _wrap_openai(client)
    except Exception:
        return client
