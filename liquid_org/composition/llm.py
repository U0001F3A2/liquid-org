"""Thin Anthropic client wrapper for composition-layer LLM calls.

We use Claude directly (not a separate embedding model) for matcher ranking
and signature extraction. This is plan decision: Claude-as-matcher, no new
embedding dependency. See `pre_registration.md` for the v0.1 commitment.

Credentials lookup order (when AnthropicCaller is constructed):
  1. Already-set env vars (`ANTHROPIC_API_KEY` or `ANTHROPIC_AUTH_TOKEN`).
  2. A `.env` file at the project root (auto-loaded once, lazily).

Tests inject a fake `LLMCaller` via the `client` argument and never reach
the credential check, so test runs don't need credentials.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Protocol

# Default model for composition-layer LLM calls. Haiku is the right fit for
# ranking and extraction: strict JSON output, no deep reasoning needed, cheap.
DEFAULT_MATCHER_MODEL = "claude-haiku-4-5-20251001"


class LLMCaller(Protocol):
    """Callable contract — any object that takes (prompt, **kw) -> str."""

    def __call__(self, prompt: str, *, max_tokens: int = 2048) -> str: ...


def _find_project_root(start: Path | None = None) -> Path | None:
    """Walk up from `start` (default: cwd) until we find pyproject.toml."""
    p = (start or Path.cwd()).resolve()
    while True:
        if (p / "pyproject.toml").exists():
            return p
        if p == p.parent:
            return None
        p = p.parent


def _maybe_unwrap_claude_code_blob(key: str, value: str) -> str:
    """Extract the OAuth access token from a Claude Code Keychain JSON blob.

    macOS Keychain entry 'Claude Code-credentials' stores a JSON object
    shaped like ``{"claudeAiOauth": {"accessToken": "sk-ant-oat...", ...}}``.
    Most users will paste the whole blob into ANTHROPIC_AUTH_TOKEN (it's the
    natural output of `security find-generic-password -w`). Unwrap it
    transparently so they don't need a separate extraction step.

    Non-JSON values pass through unchanged. Anything but
    ANTHROPIC_AUTH_TOKEN passes through unchanged.
    """
    if key != "ANTHROPIC_AUTH_TOKEN" or not value.startswith("{"):
        return value
    try:
        data = json.loads(value)
    except json.JSONDecodeError:
        return value
    inner = data.get("claudeAiOauth")
    if not isinstance(inner, dict):
        return value
    token = inner.get("accessToken")
    return token if isinstance(token, str) and token else value


def load_dotenv(path: Path | None = None) -> int:
    """Populate os.environ from a `.env` file. Existing env vars are NOT
    overwritten — shell exports take precedence over the file.

    Format: one `KEY=VALUE` per line. Lines starting with `#` are comments.
    Surrounding single or double quotes on the value are stripped. Blank
    lines are ignored. Values cannot span multiple lines.

    If `ANTHROPIC_AUTH_TOKEN` contains a Claude Code Keychain JSON blob,
    the access token is auto-extracted (see `_maybe_unwrap_claude_code_blob`).

    Returns the count of keys actually written to os.environ.
    """
    if path is None:
        root = _find_project_root()
        path = (root / ".env") if root else Path(".env")
    if not path.exists():
        return 0
    written = 0
    for raw in path.read_text().splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
            value = value[1:-1]
        if key and key not in os.environ:
            os.environ[key] = _maybe_unwrap_claude_code_blob(key, value)
            written += 1
    return written


_DOTENV_LOADED = False


def _load_dotenv_once() -> None:
    global _DOTENV_LOADED
    if _DOTENV_LOADED:
        return
    load_dotenv()
    _DOTENV_LOADED = True


class AnthropicCaller:
    """Default LLMCaller backed by the Anthropic Python SDK.

    Accepts either of:
      - ``ANTHROPIC_API_KEY`` — standard API key (``sk-ant-api...``).
      - ``ANTHROPIC_AUTH_TOKEN`` — OAuth bearer token (``sk-ant-oat...``),
        as issued by Claude Code login.

    On construction, auto-loads a `.env` file from the project root (once
    per process) so credentials don't need to be re-exported every session.
    The SDK reads both env vars natively; we only check up-front so failures
    surface here with a clear message rather than at the first request.
    """

    def __init__(self, model: str = DEFAULT_MATCHER_MODEL) -> None:
        from anthropic import Anthropic

        _load_dotenv_once()
        if not (
            os.environ.get("ANTHROPIC_API_KEY")
            or os.environ.get("ANTHROPIC_AUTH_TOKEN")
        ):
            raise RuntimeError(
                "No Anthropic credentials found. Set ANTHROPIC_API_KEY "
                "(sk-ant-api...) or ANTHROPIC_AUTH_TOKEN (sk-ant-oat...) "
                "in your environment, or write them to a `.env` file at "
                "the project root. Tests should inject a fake LLMCaller "
                "instead."
            )
        self._client = Anthropic()
        self._model = model

    @property
    def model(self) -> str:
        return self._model

    def __call__(self, prompt: str, *, max_tokens: int = 2048) -> str:
        resp = self._client.messages.create(
            model=self._model,
            max_tokens=max_tokens,
            messages=[{"role": "user", "content": prompt}],
        )
        return resp.content[0].text


class ModelFallbackCaller:
    """Try a chain of models, falling back on rate-limit errors.

    Use when the deployment can't reliably reach a single preferred model
    (e.g. Claude.ai OAuth tokens that work for Haiku but 429 on Sonnet/Opus
    under tier-restricted quotas). Each `__call__` tries the chain in order
    and returns on the first success; if every model in the chain rate-limits,
    the LAST error is raised so the caller still sees a `RateLimitError`.

    Non-rate-limit exceptions are not caught — they propagate immediately
    on the first failing call (we don't want to mask 500s, auth errors,
    or context-too-long errors as fallback candidates).

    Tests can construct with a `caller_factory` to inject fakes.
    """

    def __init__(
        self,
        models: list[str],
        *,
        caller_factory=None,
    ) -> None:
        if not models:
            raise ValueError("ModelFallbackCaller requires at least one model")
        self._models = models
        self._factory = caller_factory or (lambda m: AnthropicCaller(model=m))
        self._callers: list | None = None
        self.last_used_model: str | None = None

    def _ensure_callers(self) -> list:
        if self._callers is None:
            self._callers = [self._factory(m) for m in self._models]
        return self._callers

    def __call__(self, prompt: str, *, max_tokens: int = 2048) -> str:
        from anthropic import RateLimitError

        callers = self._ensure_callers()
        last_err: Exception | None = None
        for model, caller in zip(self._models, callers, strict=False):
            try:
                result = caller(prompt, max_tokens=max_tokens)
                self.last_used_model = model
                return result
            except RateLimitError as e:
                last_err = e
                continue
        raise last_err  # type: ignore[misc]


def build_default_fallback_chain(preferred: str) -> list[str]:
    """Standard fallback chain: preferred -> Sonnet -> Haiku.

    Skips duplicates if the preferred model is already Sonnet or Haiku.
    Haiku at the tail is the always-available safety net for users on
    Claude.ai subscriptions where Sonnet/Opus aren't accessible.
    """
    sonnet = "claude-sonnet-4-6"
    haiku = "claude-haiku-4-5-20251001"
    chain = [preferred]
    if preferred != sonnet:
        chain.append(sonnet)
    if preferred != haiku:
        chain.append(haiku)
    return chain


def parse_json_response(text: str) -> dict[str, Any]:
    """Parse a JSON object from an LLM response. Tolerates ``` fences."""
    text = text.strip()
    if text.startswith("```"):
        # strip the opening fence (with or without 'json' language tag)
        text = text.split("\n", 1)[1] if "\n" in text else text[3:]
        # strip the closing fence
        if text.endswith("```"):
            text = text[: -3].rstrip()
    return json.loads(text)
