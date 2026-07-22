"""AutoScientists import #3 — proposal-critic tests.

All tests use a fake `LLMCaller` — never the real API. Covers:
  - `critique_proposal` parses a well-formed verdict;
  - the LOAD-BEARING anti-starvation property: FAIL-OPEN on a raising
    client / unparseable response (returns keep, NOT veto);
  - unknown prompt_version raises KeyError (typo-protection, no LLM call);
  - bridge mode: with `set_bridge_mode` active + a fake factory,
    `critique_proposal` routes to it (no AnthropicCaller construction),
    and with NO factory it FAILS OPEN (a non-veto pass-through — the
    opposite of the judge's fail-closed bridge behavior);
  - the critic-prompt registry contract (LATEST resolvable, unknown
    version raises, prompt renders without KeyError).
"""

from __future__ import annotations

import pytest

from liquid_org.composition.critic_prompts import (
    LATEST,
    available_versions,
    get_critic_prompt,
)
from liquid_org.composition.proposal_critic import (
    ProposalCritique,
    _parse_critique,
    critique_proposal,
)
from liquid_org.eval.judge import set_bridge_mode


# The critic honors the SAME process-wide bridge-mode hook as the judge.
# Reset BEFORE and AFTER every test so a leaked bridge_mode=True cannot
# bleed into unrelated cases (mirrors tests/test_judge.py's autouse fixture).
@pytest.fixture(autouse=True)
def _reset_bridge_mode():
    set_bridge_mode(False)
    yield
    set_bridge_mode(False)


class FakeLLM:
    """Records the prompt it was called with so tests can assert the
    critic built the right prompt."""

    def __init__(self, response: str) -> None:
        self.response = response
        self.last_prompt: str | None = None
        self.last_temperature: float | None = None
        self.call_count = 0

    def __call__(
        self, prompt: str, *, max_tokens: int = 2048, temperature=None
    ) -> str:
        self.last_prompt = prompt
        self.last_temperature = temperature
        self.call_count += 1
        return self.response


class RaisingLLM:
    """Always raises — used to assert the critic FAILS OPEN (keep), the
    opposite of the judge which fails closed."""

    def __call__(self, prompt: str, *, max_tokens: int = 2048, temperature=None) -> str:
        raise RuntimeError("simulated upstream 502")


# ---------- happy paths ----------


def test_critique_parses_well_formed_keep():
    response = (
        '{"decision": "keep", "confidence": 0.7, '
        '"predicted_effect": 0.4, "reason": "plausible local rewiring"}'
    )
    c = critique_proposal(
        "operator=edge_pattern_flip; ...", "task", client=FakeLLM(response)
    )
    assert c.decision == "keep"
    assert c.is_veto is False
    assert c.confidence == pytest.approx(0.7)
    assert c.predicted_effect == pytest.approx(0.4)
    assert c.reason == "plausible local rewiring"
    assert c.prompt_version == LATEST


def test_critique_parses_well_formed_veto():
    response = (
        '{"decision": "veto", "confidence": 0.9, '
        '"predicted_effect": -0.8, "reason": "drops the only reviewer"}'
    )
    c = critique_proposal("operator=slot_drop; ...", "task", client=FakeLLM(response))
    assert c.decision == "veto"
    assert c.is_veto is True
    assert c.predicted_effect == pytest.approx(-0.8)


def test_critique_runs_at_temperature_zero():
    fake = FakeLLM('{"decision": "keep", "confidence": 0.5, "predicted_effect": 0.0, "reason": "x"}')
    critique_proposal("p", "t", client=fake)
    assert fake.last_temperature == 0.0
    assert fake.call_count == 1


def test_critique_clamps_out_of_range_fields():
    response = (
        '{"decision": "keep", "confidence": 5.0, '
        '"predicted_effect": -9.0, "reason": "x"}'
    )
    c = critique_proposal("p", "t", client=FakeLLM(response))
    assert c.confidence == 1.0  # clamped to [0,1]
    assert c.predicted_effect == -1.0  # clamped to [-1,1]


def test_critique_tolerates_fenced_and_trailing_prose():
    response = (
        "```json\n"
        '{"decision": "veto", "confidence": 0.8, "predicted_effect": -0.5, '
        '"reason": "loser"}\n'
        "```\nTrailing commentary the model should not have added."
    )
    c = critique_proposal("p", "t", client=FakeLLM(response))
    assert c.decision == "veto"
    assert c.reason == "loser"


# ---------- LOAD-BEARING: FAIL-OPEN anti-starvation ----------


def test_critique_fails_open_on_raising_client():
    """THE load-bearing property: a critic outage MUST NOT veto. A raising
    transport returns a non-veto pass-through (decision='keep') so the
    mutation pipeline is never starved by a flaky critic — the opposite of
    `judge_diff`, which fails CLOSED (decision=False) on the same input."""
    c = critique_proposal("p", "t", client=RaisingLLM())
    assert c.decision == "keep"
    assert c.is_veto is False
    assert c.confidence == 0.0
    assert c.predicted_effect == 0.0
    assert c.reason.startswith("critic_error:")


def test_critique_fails_open_on_unparseable_response():
    """A garbage response FAILS OPEN to keep — a bad parse must never
    silently veto. (Contrast: the judge's _parse_verdict fails CLOSED.)"""
    c = critique_proposal("p", "t", client=FakeLLM("not json at all"))
    assert c.decision == "keep"
    assert c.predicted_effect == 0.0
    assert c.reason.startswith("critic_error:")


def test_critique_fails_open_on_unknown_decision_token():
    """A decision that is neither 'keep' nor 'veto' FAILS OPEN to keep —
    a malformed decision field must never be read as a veto."""
    response = '{"decision": "maybe", "confidence": 0.9, "predicted_effect": 0.3, "reason": "x"}'
    c = critique_proposal("p", "t", client=FakeLLM(response))
    assert c.decision == "keep"
    assert c.reason.startswith("critic_error:")


def test_parse_critique_fail_open_on_no_json():
    c = _parse_critique("prose with no brace")
    assert c.decision == "keep"
    assert c.is_veto is False


# ---------- prompt versioning ----------


def test_critique_unknown_prompt_version_raises_before_llm():
    """A bad prompt_version raises KeyError BEFORE any LLM call — typo
    protection, and no wasted compute. Mirrors judge_diff."""
    fake = FakeLLM("unused")
    with pytest.raises(KeyError, match="unknown critic prompt version"):
        critique_proposal("p", "t", client=fake, prompt_version="v999")
    assert fake.call_count == 0


def test_critic_prompt_registry_contract():
    assert LATEST in available_versions()
    body = get_critic_prompt(LATEST)
    assert "{task_context}" in body and "{proposal}" in body
    # Renders without KeyError on arbitrary content (no stray { } in body).
    rendered = body.format(task_context="some task", proposal="op=slot_drop")
    assert "{proposal}" not in rendered and "{task_context}" not in rendered


# ---------- bridge mode (OAuth-safe, but FAIL-OPEN) ----------


def test_bridge_mode_routes_to_registered_factory():
    """With bridge_mode True + a factory, `critique_proposal(client=None)`
    builds the client via the factory and uses it. AnthropicCaller MUST
    NOT be constructed (the OAuth-safe contract shared with the judge)."""
    fake = FakeLLM(
        '{"decision": "keep", "confidence": 0.6, "predicted_effect": 0.2, "reason": "routed"}'
    )
    factory_calls = {"n": 0}

    def _factory():
        factory_calls["n"] += 1
        return fake

    set_bridge_mode(True, client_factory=_factory)

    from liquid_org.composition import llm as llm_mod
    original = llm_mod.AnthropicCaller.__init__

    def _no_sdk(self, *_a, **_kw):  # pragma: no cover - assertion fixture
        raise AssertionError(
            "bridge_mode + factory must route to the factory, NOT "
            "construct AnthropicCaller."
        )

    try:
        llm_mod.AnthropicCaller.__init__ = _no_sdk
        c = critique_proposal("p", "t", client=None)
    finally:
        llm_mod.AnthropicCaller.__init__ = original

    assert c.decision == "keep"
    assert c.predicted_effect == pytest.approx(0.2)
    assert fake.call_count == 1
    assert factory_calls["n"] == 1


def test_bridge_mode_no_factory_fails_open_not_closed():
    """Critic-specific divergence from the judge: bridge_mode True with NO
    factory FAILS OPEN (decision='keep') instead of fail-closed. A missing
    factory is a misconfiguration that must not veto / starve the pipeline.
    AnthropicCaller MUST NOT be constructed either."""
    set_bridge_mode(True, client_factory=None)

    from liquid_org.composition import llm as llm_mod
    original = llm_mod.AnthropicCaller.__init__

    def _no_sdk(self, *_a, **_kw):  # pragma: no cover - assertion fixture
        raise AssertionError(
            "bridge_mode must NOT construct AnthropicCaller (the 401-on-"
            "OAuth path)."
        )

    try:
        llm_mod.AnthropicCaller.__init__ = _no_sdk
        c = critique_proposal("p", "t", client=None)
    finally:
        llm_mod.AnthropicCaller.__init__ = original

    assert c.decision == "keep"
    assert c.is_veto is False
    assert c.confidence == 0.0
    assert c.reason.startswith("critic_error:")


# ---------- dataclass shape ----------


def test_to_dict_shape():
    c = ProposalCritique(
        decision="veto", confidence=0.9, predicted_effect=-0.5, reason="r"
    )
    d = c.to_dict()
    assert d == {
        "decision": "veto",
        "confidence": 0.9,
        "predicted_effect": -0.5,
        "reason": "r",
        "prompt_version": LATEST,
    }
