"""AnthropicCaller credential-check tests.

Verifies the up-front credential check accepts either API key or OAuth
bearer token, and fails loudly otherwise. No network calls.

Note: these tests force `_DOTENV_LOADED=True` so that constructing
AnthropicCaller does NOT read the real project `.env` (which would
re-populate the env vars monkeypatch just deleted).
"""

from __future__ import annotations

import pytest

import liquid_org.composition.llm as llm_mod
from liquid_org.composition.llm import AnthropicCaller


@pytest.fixture(autouse=True)
def _disable_dotenv_load(monkeypatch):
    """Pin _DOTENV_LOADED so AnthropicCaller doesn't read the real .env."""
    monkeypatch.setattr(llm_mod, "_DOTENV_LOADED", True)


def test_raises_when_no_credentials(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_AUTH_TOKEN", raising=False)
    with pytest.raises(RuntimeError, match="No Anthropic credentials"):
        AnthropicCaller()


def test_raises_when_only_template_placeholder(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setenv("ANTHROPIC_AUTH_TOKEN", "sk-ant-oat01-REPLACE_ME")
    with pytest.raises(RuntimeError, match="Ignored placeholder"):
        AnthropicCaller()


def test_accepts_api_key(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_AUTH_TOKEN", raising=False)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-api-fake")
    # Constructor should succeed; we never invoke .messages.create().
    caller = AnthropicCaller()
    assert caller is not None


def test_accepts_oauth_token(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setenv("ANTHROPIC_AUTH_TOKEN", "sk-ant-oat-fake")
    caller = AnthropicCaller()
    assert caller is not None


def test_accepts_both_credentials_present(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-api-fake")
    monkeypatch.setenv("ANTHROPIC_AUTH_TOKEN", "sk-ant-oat-fake")
    caller = AnthropicCaller()
    assert caller is not None
