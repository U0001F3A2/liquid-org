"""v1.5 ANTI-OVERFIT-1 — pin the contract of
``liquid_org.composition.bridge.build_claude_code_seams``.

The helper is the canonical builder for the 5-seam Claude-Code bridge
(llm_factory + signature_client + matcher_client + signature_cache +
judge_client). Every external-task CLI calls it; a drift here ripples
into every entry point. These tests pin:

1. The dict shape — keys are stable, values have the expected types.
2. The model parameter forwarding — the alias the caller passes is the
   alias the underlying `claude_code_llm_factory` receives.
"""

from __future__ import annotations

import pytest

from liquid_org.composition.bridge import build_claude_code_seams
from liquid_org.composition.llm import ClaudeCodeCaller
from liquid_org.composition.signature import SignatureCache


_EXPECTED_KEYS = frozenset({
    "llm_factory",
    "signature_client",
    "matcher_client",
    "signature_cache",
    "judge_client",
})


def test_build_claude_code_seams_returns_5_key_dict():
    """The bridge contract is a dict with exactly five stable keys
    and the right types — adding a new seam should land here AND in
    the canonical key set; renaming/removing one would break every
    call site."""
    seams = build_claude_code_seams()

    assert isinstance(seams, dict), (
        f"contract: build_claude_code_seams returns a dict; got "
        f"{type(seams).__name__}"
    )
    assert set(seams.keys()) == _EXPECTED_KEYS, (
        f"contract: keys must be exactly {_EXPECTED_KEYS!r}; got "
        f"{set(seams.keys())!r}"
    )

    # Type contract — clients are ClaudeCodeCaller, cache is
    # SignatureCache, factory is a callable.
    assert isinstance(seams["signature_client"], ClaudeCodeCaller)
    assert isinstance(seams["matcher_client"], ClaudeCodeCaller)
    assert isinstance(seams["judge_client"], ClaudeCodeCaller)
    assert isinstance(seams["signature_cache"], SignatureCache)
    assert callable(seams["llm_factory"]), (
        "llm_factory must be a callable (LLMFactory protocol); "
        "compose_and_run treats it as `factory(talent_dict)`."
    )

    # All three JSON-bound clients should be json_only (signature,
    # matcher, judge all parse structured output). The CLI's
    # json_only system prompt is what keeps the output parseable.
    for key in ("signature_client", "matcher_client", "judge_client"):
        client = seams[key]
        # ClaudeCodeCaller stores the resolved system prompt; checking
        # for the JSON sentinel substring is the stable observable.
        assert "JSON" in client._system_prompt or "json" in client._system_prompt, (
            f"{key} should be json_only (its system prompt must mention "
            f"JSON output); got {client._system_prompt[:120]!r}"
        )


def test_build_claude_code_seams_signature_and_matcher_share_instance():
    """v1.5 invariant carried over from the inline self_mod_attempt.py
    block: signature_client and matcher_client are the SAME instance
    (ClaudeCodeCaller is stateless; sharing is a deliberate
    micro-optimization that callers may rely on for monkeypatch
    convenience)."""
    seams = build_claude_code_seams()
    assert seams["matcher_client"] is seams["signature_client"], (
        "matcher_client must alias signature_client (shared instance "
        "pattern from the self_mod_attempt.py inline block)"
    )


def test_build_claude_code_seams_judge_is_separate_instance():
    """The judge_client is a SEPARATE ClaudeCodeCaller from the
    signature/matcher pair. The bridge contract is 'no shared state
    across the apply-grade boundary' — even though ClaudeCodeCaller
    is stateless today, the separation guards against a future
    stateful field leaking compose-time context into the grader."""
    seams = build_claude_code_seams()
    assert seams["judge_client"] is not seams["signature_client"], (
        "judge_client must be a separate instance from signature/"
        "matcher — no shared state across the apply-grade boundary"
    )


@pytest.mark.parametrize("model", ["opus", "sonnet", "haiku"])
def test_build_claude_code_seams_model_param(monkeypatch, model):
    """v1.5 ANTI-OVERFIT-1: the model kwarg flows through to
    `claude_code_llm_factory`. Without this contract, a CLI passing
    `model="haiku"` for a cheap dogfood would still get Opus billing.
    """
    captured: list[str] = []

    # Track what model `claude_code_llm_factory` was called with.
    # The bridge does `from liquid_org.orchestrator import
    # claude_code_llm_factory` inside the function — patch the
    # orchestrator module so the LAZY import sees our spy.
    import liquid_org.orchestrator as orch

    real_factory = orch.claude_code_llm_factory

    def _spy(m: str = "opus"):
        captured.append(m)
        return real_factory(m)

    monkeypatch.setattr(orch, "claude_code_llm_factory", _spy)

    build_claude_code_seams(model=model)

    assert captured == [model], (
        f"build_claude_code_seams(model={model!r}) should call "
        f"claude_code_llm_factory({model!r}); got call args {captured!r}"
    )


def test_build_claude_code_seams_default_model_is_opus(monkeypatch):
    """The default model is 'opus' — the standing preference. Pinning
    so a default-change requires touching this test, not just the
    helper signature."""
    captured: list[str] = []
    import liquid_org.orchestrator as orch
    real_factory = orch.claude_code_llm_factory

    def _spy(m: str = "opus"):
        captured.append(m)
        return real_factory(m)

    monkeypatch.setattr(orch, "claude_code_llm_factory", _spy)
    build_claude_code_seams()  # no model arg
    assert captured == ["opus"], (
        f"default model should be 'opus'; got {captured!r}"
    )


def test_build_claude_code_seams_returns_fresh_instances_each_call():
    """No module-level singletons — every call constructs fresh seams.
    Tests rely on this for isolation; monkeypatching one call's
    ClaudeCodeCaller wouldn't carry into the next if instances
    weren't re-created."""
    s1 = build_claude_code_seams()
    s2 = build_claude_code_seams()
    assert s1["signature_client"] is not s2["signature_client"]
    assert s1["judge_client"] is not s2["judge_client"]
    assert s1["signature_cache"] is not s2["signature_cache"]
