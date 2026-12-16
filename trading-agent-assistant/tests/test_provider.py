"""LLM_PROVIDER picks the provider; without it, Anthropic is preferred when its key is set."""

import os
from unittest.mock import patch

import pytest

from app.agent import choose_provider

NO_KEYS = {"ANTHROPIC_API_KEY": "", "GROQ_API_KEY": "", "OPENAI_API_KEY": "", "LLM_PROVIDER": ""}


def test_provider_choice():
    with patch.dict(os.environ, {**NO_KEYS, "GROQ_API_KEY": "g", "ANTHROPIC_API_KEY": "a"}):
        assert choose_provider() == "anthropic"              # default prefers Claude
    with patch.dict(os.environ, {**NO_KEYS, "GROQ_API_KEY": "g", "ANTHROPIC_API_KEY": "a",
                                 "LLM_PROVIDER": "groq"}):
        assert choose_provider() == "groq"                   # explicit setting wins
    with patch.dict(os.environ, {**NO_KEYS, "GROQ_API_KEY": "g", "LLM_PROVIDER": "anthropic"}):
        with pytest.raises(RuntimeError, match="ANTHROPIC_API_KEY is not set"):
            choose_provider()                                # chosen provider needs its key
    with patch.dict(os.environ, {**NO_KEYS, "GROQ_API_KEY": "g", "LLM_PROVIDER": "gemini"}):
        with pytest.raises(RuntimeError, match="must be one of"):
            choose_provider()
