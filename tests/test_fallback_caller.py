"""ModelFallbackCaller tests — uses fake per-model callers (no network)."""

from __future__ import annotations

from dataclasses import dataclass, field

import pytest

from liquid_org.composition.llm import (
    ModelFallbackCaller,
    build_default_fallback_chain,
)


@dataclass
class FakeCaller:
    """Returns canned response, or raises RateLimitError to simulate quota."""

    response: str | None
    raises_rate_limit: bool = False
    calls: list[str] = field(default_factory=list)
    model: str = ""

    def __call__(self, prompt: str, *, max_tokens: int = 2048) -> str:
        self.calls.append(prompt)
        if self.raises_rate_limit:
            from anthropic import APIStatusError, RateLimitError

            # Construct a RateLimitError the way the SDK does at runtime.
            try:
                raise RateLimitError(
                    message="fake rate limit",
                    response=_FakeResponse(),
                    body=None,
                )
            except TypeError:
                # Fallback for SDK API changes; build via APIStatusError if needed.
                raise APIStatusError(
                    "fake rate limit", response=_FakeResponse(), body=None
                )
        return self.response or ""


class _FakeResponse:
    status_code = 429
    headers: dict = {}

    def __init__(self) -> None:
        self.request = self


def _factory_with_results(per_model: dict[str, FakeCaller]):
    """Build a caller_factory that maps model name -> a prepared FakeCaller."""

    def factory(model: str):
        c = per_model[model]
        c.model = model
        return c

    return factory


def test_first_model_succeeds_returns_immediately():
    fakes = {
        "m-1": FakeCaller(response="from-m-1"),
        "m-2": FakeCaller(response="from-m-2"),
    }
    caller = ModelFallbackCaller(
        ["m-1", "m-2"], caller_factory=_factory_with_results(fakes)
    )
    result = caller("hi")
    assert result == "from-m-1"
    assert caller.last_used_model == "m-1"
    assert fakes["m-1"].calls == ["hi"]
    assert fakes["m-2"].calls == []  # never invoked


def test_falls_through_on_rate_limit():
    fakes = {
        "m-1": FakeCaller(response=None, raises_rate_limit=True),
        "m-2": FakeCaller(response="from-m-2"),
    }
    caller = ModelFallbackCaller(
        ["m-1", "m-2"], caller_factory=_factory_with_results(fakes)
    )
    result = caller("hi")
    assert result == "from-m-2"
    assert caller.last_used_model == "m-2"
    assert fakes["m-1"].calls == ["hi"]
    assert fakes["m-2"].calls == ["hi"]


def test_raises_when_every_model_rate_limited():
    from anthropic import APIStatusError

    fakes = {
        "m-1": FakeCaller(response=None, raises_rate_limit=True),
        "m-2": FakeCaller(response=None, raises_rate_limit=True),
    }
    caller = ModelFallbackCaller(
        ["m-1", "m-2"], caller_factory=_factory_with_results(fakes)
    )
    with pytest.raises(APIStatusError):
        caller("hi")


def test_non_rate_limit_errors_are_not_caught():
    """Auth errors, validation errors, etc. should NOT trigger fallback —
    they're not transient, falling back would mask the real issue."""

    def factory(model: str):
        def _c(prompt, *, max_tokens=2048):
            raise ValueError("not a rate limit")

        return _c

    caller = ModelFallbackCaller(["m-1", "m-2"], caller_factory=factory)
    with pytest.raises(ValueError, match="not a rate limit"):
        caller("hi")


def test_empty_chain_rejected_at_construction():
    with pytest.raises(ValueError, match="at least one model"):
        ModelFallbackCaller([])


def test_default_fallback_chain_for_opus():
    chain = build_default_fallback_chain("claude-opus-4-7")
    assert chain == ["claude-opus-4-7", "claude-sonnet-4-6", "claude-haiku-4-5-20251001"]


def test_default_fallback_chain_for_sonnet_dedupes():
    chain = build_default_fallback_chain("claude-sonnet-4-6")
    assert chain == ["claude-sonnet-4-6", "claude-haiku-4-5-20251001"]


def test_default_fallback_chain_for_haiku_is_just_haiku():
    chain = build_default_fallback_chain("claude-haiku-4-5-20251001")
    assert chain == ["claude-haiku-4-5-20251001", "claude-sonnet-4-6"]
