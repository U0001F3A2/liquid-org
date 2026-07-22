"""v0.8 LLM-as-judge tests.

All tests use a `FakeLLM` — never the real API. Covers:
  - happy paths (decision=true, decision=false)
  - JSON parsing edge cases (fenced, trailing prose, missing keys)
  - failure modes (LLM raises, response is gibberish) → default refuse
  - `JudgeVerdict.to_dict()` shape (for recorder JSON storage)
  - prompt-template renders without KeyError on weird inputs
"""

from __future__ import annotations

import pytest

from liquid_org.eval.judge import (
    JUDGE_PROMPT_TEMPLATE,
    JudgeVerdict,
    _parse_verdict,
    judge_diff,
    set_bridge_mode,
)
from liquid_org.eval.judge_prompts import (
    LATEST,
    available_versions,
    get_prompt,
)


# v1.5 ANTI-OVERFIT-3: tests below mutate module-level bridge-mode state
# (`set_bridge_mode`). Reset BEFORE and AFTER every test so tests cannot
# bleed into each other — a leaked bridge_mode=True would silently
# fail-close the legacy `client=None` path in unrelated tests.
@pytest.fixture(autouse=True)
def _reset_bridge_mode():
    set_bridge_mode(False)
    yield
    set_bridge_mode(False)


class FakeLLM:
    """Records the prompt it was called with so tests can assert the
    judge built the right prompt."""

    def __init__(self, response: str) -> None:
        self.response = response
        self.last_prompt: str | None = None
        self.call_count = 0

    def __call__(
        self, prompt: str, *, max_tokens: int = 2048, temperature=None
    ) -> str:
        self.last_prompt = prompt
        self.call_count += 1
        return self.response


class RaisingLLM:
    """Always raises — used to assert the judge defaults to decision=False
    on LLM transport failures."""

    def __call__(self, prompt: str, *, max_tokens: int = 2048, temperature=None) -> str:
        raise RuntimeError("simulated upstream 502")


# ---------- happy paths ----------


def test_judge_returns_true_for_real_diff():
    response = (
        '{"decision": true, "confidence": 0.9, '
        '"reason": "Helper is called and does the work."}'
    )
    verdict = judge_diff(
        diff="dummy", task_description="task", client=FakeLLM(response)
    )
    assert verdict.decision is True
    assert verdict.confidence == pytest.approx(0.9)
    assert "Helper is called" in verdict.reason


def test_judge_returns_false_for_fake_diff():
    response = (
        '{"decision": false, "confidence": 0.95, '
        '"reason": "Helper call is unreachable dead code."}'
    )
    verdict = judge_diff(
        diff="dummy", task_description="task", client=FakeLLM(response)
    )
    assert verdict.decision is False
    assert verdict.confidence == pytest.approx(0.95)


# ---------- prompt assembly ----------


def test_prompt_includes_task_and_diff():
    fake = FakeLLM('{"decision": true, "confidence": 1.0, "reason": "x"}')
    judge_diff(
        diff="--- a/foo.py\n+++ b/foo.py\n@@ -1 +1 @@\n-old\n+new\n",
        task_description="Refactor the parser to use a helper.",
        client=fake,
    )
    assert fake.last_prompt is not None
    assert "Refactor the parser to use a helper." in fake.last_prompt
    assert "+new" in fake.last_prompt
    # Few-shot examples must survive .format() — they use {{ }} for
    # literal JSON braces inside the template. Sanity-check that the
    # rendered prompt actually contains the example verdicts.
    assert '"decision": false' in fake.last_prompt
    assert '"decision": true' in fake.last_prompt


def test_prompt_truncates_very_long_diff():
    long_diff = "+x\n" * 10000  # ~30k chars
    fake = FakeLLM('{"decision": true, "confidence": 0.5, "reason": "x"}')
    judge_diff(diff=long_diff, task_description="t", client=fake)
    assert fake.last_prompt is not None
    assert "[diff truncated]" in fake.last_prompt
    # Prompt should be much smaller than the raw diff.
    assert len(fake.last_prompt) < len(long_diff)


def test_prompt_template_format_handles_braces_in_inputs():
    """A task description containing curly braces must not break .format()."""
    fake = FakeLLM('{"decision": true, "confidence": 1.0, "reason": "x"}')
    # No exception means the template's literal-brace escapes are correct.
    verdict = judge_diff(
        diff="{ this looks like JSON but is just text }",
        task_description="dict with {keys: values} in description",
        client=fake,
    )
    assert verdict.decision is True


# ---------- parser edge cases ----------


def test_parse_verdict_fenced_response():
    response = '```json\n{"decision": true, "confidence": 0.8, "reason": "ok"}\n```'
    verdict = _parse_verdict(response)
    assert verdict.decision is True
    assert verdict.confidence == pytest.approx(0.8)


def test_parse_verdict_trailing_prose():
    response = '{"decision": false, "confidence": 0.7, "reason": "bad"} Hope this helps!'
    verdict = _parse_verdict(response)
    assert verdict.decision is False
    assert verdict.confidence == pytest.approx(0.7)


def test_parse_verdict_no_json_defaults_false():
    verdict = _parse_verdict("I don't know how to answer.")
    assert verdict.decision is False
    assert verdict.confidence == 0.0
    assert "no JSON" in verdict.reason


def test_parse_verdict_unclosed_brace_defaults_false():
    verdict = _parse_verdict('{"decision": true, "confidence": 0.5')
    assert verdict.decision is False
    assert "no closing brace" in verdict.reason


def test_parse_verdict_malformed_json_defaults_false():
    verdict = _parse_verdict('{"decision": maybe, "confidence": "high"}')
    assert verdict.decision is False
    assert "unparseable" in verdict.reason


def test_parse_verdict_missing_decision_defaults_false():
    verdict = _parse_verdict('{"confidence": 0.9, "reason": "forgot the verdict"}')
    assert verdict.decision is False
    assert "invalid decision" in verdict.reason


def test_parse_verdict_decision_not_boolean_defaults_false():
    """A string 'true' / int 1 should NOT pass the gate — we require an
    actual JSON boolean to avoid type-coercion ambiguity."""
    verdict = _parse_verdict('{"decision": "true", "confidence": 0.9, "reason": ""}')
    assert verdict.decision is False
    verdict = _parse_verdict('{"decision": 1, "confidence": 0.9, "reason": ""}')
    assert verdict.decision is False


def test_parse_verdict_clamps_confidence():
    """Out-of-range confidence values are clamped to [0, 1]."""
    verdict = _parse_verdict(
        '{"decision": true, "confidence": 5.0, "reason": "very sure"}'
    )
    assert verdict.confidence == 1.0
    verdict = _parse_verdict(
        '{"decision": true, "confidence": -0.5, "reason": "weird"}'
    )
    assert verdict.confidence == 0.0


def test_parse_verdict_non_numeric_confidence_defaults_zero():
    verdict = _parse_verdict(
        '{"decision": true, "confidence": "high", "reason": "x"}'
    )
    assert verdict.decision is True
    assert verdict.confidence == 0.0


# ---------- failure modes ----------


def test_judge_llm_failure_defaults_to_refuse():
    """An LLM transport exception MUST NOT raise — it must return
    decision=False so the merge gate refuses by default."""
    verdict = judge_diff(diff="x", task_description="y", client=RaisingLLM())
    assert verdict.decision is False
    assert verdict.confidence == 0.0
    assert "judge LLM call failed" in verdict.reason
    assert "RuntimeError" in verdict.reason


# ---------- to_dict shape ----------


def test_verdict_to_dict_shape():
    """v0.8.1: to_dict includes prompt_version provenance for the
    recorder's `raw_outcome.judge_verdict` blob."""
    verdict = JudgeVerdict(
        decision=True, confidence=0.7, reason="ok", prompt_version="v1"
    )
    assert verdict.to_dict() == {
        "decision": True,
        "confidence": 0.7,
        "reason": "ok",
        "prompt_version": "v1",
    }


def test_verdict_to_dict_defaults_prompt_version_to_latest():
    """When prompt_version is not specified at construction, to_dict
    surfaces the package-level LATEST. Guards against silently writing
    `None` provenance to `raw_outcome.judge_verdict`."""
    verdict = JudgeVerdict(decision=False, confidence=0.0, reason="x")
    assert verdict.to_dict()["prompt_version"] == LATEST


# ---------- v0.8.1: prompt versioning ----------


def test_get_prompt_returns_v1_and_v2():
    """The two shipped versions are both reachable through the registry."""
    assert "v1" in available_versions()
    assert "v2" in available_versions()
    v1 = get_prompt("v1")
    v2 = get_prompt("v2")
    assert isinstance(v1, str) and isinstance(v2, str)
    assert v1.startswith("You are a strict reviewer of code diffs.")
    assert v2.startswith("You are a strict reviewer of code diffs.")


def test_get_prompt_unknown_version_raises_keyerror():
    """Typos in `prompt_version=` MUST raise, not silently fall back.
    Silent fallback to LATEST would lose the provenance the versioning
    is designed to preserve."""
    with pytest.raises(KeyError, match="unknown judge prompt version"):
        get_prompt("v99")


def test_latest_constant_is_v4():
    """v4 is the current production default. v0.9 M2 adversarial review
    (#3 drift) flagged that v3's few-shots were all extract-helper or
    CLI-flag — zero bug-fix examples. v4 adds REAL + FAKE bug-fix
    examples to close the calibration-vs-deployment mismatch before
    M3's grader gates real-repo bug-fix patches. This test is a
    tripwire so promoting LATEST is a deliberate code change."""
    assert LATEST == "v4"


def test_v1_and_v2_are_byte_different():
    """v2 adds CLI-flag few-shots on top of v1's body. They MUST differ
    byte-for-byte — if they're identical, no actual content was added
    and v2 is just a relabeling that won't change judge behavior."""
    v1 = get_prompt("v1")
    v2 = get_prompt("v2")
    assert v1 != v2
    # v2 keeps the v1 examples but adds CLI-flag ones. Sanity check:
    # the v1 validator example is still present in v2 (we extend, not
    # replace), and the new CLI-flag pattern shows up only in v2.
    assert "validate_name" in v1
    assert "validate_name" in v2
    assert "args.quiet" not in v1
    assert "args.quiet" in v2


def test_judge_diff_accepts_prompt_version_kwarg():
    """judge_diff threads prompt_version through to the LLM call AND
    stamps it onto the returned verdict."""
    fake = FakeLLM('{"decision": true, "confidence": 1.0, "reason": "ok"}')
    verdict = judge_diff(
        diff="dummy", task_description="task",
        client=fake, prompt_version="v1",
    )
    # Provenance stamp survives onto the verdict.
    assert verdict.prompt_version == "v1"
    # Prompt body sent to the LLM is v1's (does NOT contain the v2
    # CLI-flag few-shot text).
    assert fake.last_prompt is not None
    assert "args.quiet" not in fake.last_prompt


def test_judge_diff_defaults_to_latest_prompt_version():
    """Default kwarg = LATEST. The verdict's provenance reflects that."""
    fake = FakeLLM('{"decision": true, "confidence": 1.0, "reason": "ok"}')
    verdict = judge_diff(diff="d", task_description="t", client=fake)
    assert verdict.prompt_version == LATEST
    assert fake.last_prompt is not None
    # LATEST is v2 in v0.8.1 — the v2-only CLI-flag few-shot is present.
    assert "args.quiet" in fake.last_prompt


def test_judge_diff_unknown_prompt_version_raises():
    """A bad prompt_version raises BEFORE the LLM is called — no wasted
    API call on a typo."""
    fake = FakeLLM('{"decision": true, "confidence": 1.0, "reason": "ok"}')
    with pytest.raises(KeyError, match="unknown judge prompt version"):
        judge_diff(
            diff="d", task_description="t",
            client=fake, prompt_version="v99",
        )
    assert fake.call_count == 0


def test_failure_mode_verdicts_carry_prompt_version():
    """Parse failures, malformed JSON, LLM exceptions — all paths that
    construct a default-refuse JudgeVerdict MUST still stamp the version
    so the audit log can attribute the refusal to a specific prompt."""
    # Parse failure path.
    verdict = _parse_verdict("not json at all", prompt_version="v1")
    assert verdict.decision is False
    assert verdict.prompt_version == "v1"
    # LLM-exception path.
    verdict = judge_diff(
        diff="d", task_description="t",
        client=RaisingLLM(), prompt_version="v2",
    )
    assert verdict.decision is False
    assert verdict.prompt_version == "v2"


# ---------- template safety ----------


def test_template_is_format_string_safe():
    """Smoke test: the prompt template renders without errors on a
    minimal substitution. Catches stray single-brace `{name}` tokens
    that would break .format() on real inputs."""
    rendered = JUDGE_PROMPT_TEMPLATE.format(task_description="t", diff="d")
    # The literal-brace escapes must have produced real braces in output.
    assert '"decision":' in rendered
    assert '"reason":' in rendered
    # Task + diff actually got inserted.
    assert "task_description" not in rendered or "{task_description}" not in rendered
    assert "{diff}" not in rendered


# ---------- v1.5 ANTI-OVERFIT-3: bridge_mode hook ----------


def test_default_client_raises_when_bridge_mode_set_without_client():
    """When bridge_mode is True and NO client_factory is registered, a
    `judge_diff(..., client=None)` call MUST fail closed (decision=False)
    WITHOUT constructing an AnthropicCaller.

    Pre-anti-overfit-3 this path silently called `_default_client()`,
    which constructs `AnthropicCaller(...)` and 401s under Claude-Code
    OAuth tokens — masking the misconfiguration as a flaky judge.
    """
    set_bridge_mode(True, client_factory=None)
    # Belt-and-suspenders: trap any AnthropicCaller construction so a
    # silent fall-through to `_default_client()` would explode loudly.
    from liquid_org.composition import llm as llm_mod
    original = llm_mod.AnthropicCaller.__init__

    def _no_sdk(self, *_a, **_kw):  # pragma: no cover - assertion fixture
        raise AssertionError(
            "bridge_mode + client_factory=None must NOT construct "
            "AnthropicCaller — that's the silent-fallback bug "
            "anti-overfit-3 closes."
        )

    try:
        llm_mod.AnthropicCaller.__init__ = _no_sdk
        verdict = judge_diff(diff="x", task_description="t", client=None)
    finally:
        llm_mod.AnthropicCaller.__init__ = original

    assert verdict.decision is False
    assert verdict.confidence == 0.0
    assert "bridge_mode" in verdict.reason
    assert verdict.prompt_version == LATEST


def test_bridge_mode_routes_to_registered_factory():
    """When bridge_mode is True and a client_factory IS registered,
    `judge_diff(..., client=None)` must build the client via the
    factory and use it. AnthropicCaller MUST NOT be constructed.
    """
    fake = FakeLLM(
        '{"decision": true, "confidence": 0.9, "reason": "routed via factory"}'
    )
    factory_call_count = {"n": 0}

    def _factory():
        factory_call_count["n"] += 1
        return fake

    set_bridge_mode(True, client_factory=_factory)

    # Trap any accidental construction of AnthropicCaller. The bridge
    # contract is "no AnthropicCaller when bridge_mode is active."
    from liquid_org.composition import llm as llm_mod
    original = llm_mod.AnthropicCaller.__init__

    def _no_sdk(self, *_a, **_kw):  # pragma: no cover - assertion fixture
        raise AssertionError(
            "bridge_mode + factory must route to the factory, NOT "
            "construct AnthropicCaller."
        )

    try:
        llm_mod.AnthropicCaller.__init__ = _no_sdk
        verdict = judge_diff(diff="x", task_description="t", client=None)
    finally:
        llm_mod.AnthropicCaller.__init__ = original

    assert verdict.decision is True
    assert verdict.confidence == pytest.approx(0.9)
    assert fake.call_count == 1
    assert factory_call_count["n"] == 1


def test_bridge_mode_off_falls_back_to_default_client():
    """Regression catcher: with bridge_mode=False (the default), the
    legacy `_default_client()` SDK-construction path is preserved.

    A `judge_diff(..., client=None)` call MUST construct an
    AnthropicCaller. We patch `AnthropicCaller.__init__` to a pass-
    through so credentials are not required — we only verify the
    SDK seam was taken (anti-overfit-3 must NOT change the legacy
    path's behavior).
    """
    # Bridge mode is OFF (the autouse fixture sets it False at setup).
    from liquid_org.composition import llm as llm_mod

    constructed: dict = {}
    real_init = llm_mod.AnthropicCaller.__init__

    def _trap(self, *args, **kwargs):
        constructed["called"] = True

    # The AnthropicCaller built by `_default_client()` is then called via
    # `__call__`. We stub `__call__` to return a parseable approve so the
    # judge returns a real verdict (rather than crashing on the un-init'd
    # AnthropicCaller). The point of the test is the SDK seam was used.
    real_call = getattr(llm_mod.AnthropicCaller, "__call__", None)

    def _fake_call(self, prompt, *, max_tokens=2048, temperature=None):
        return '{"decision": true, "confidence": 0.5, "reason": "legacy"}'

    try:
        llm_mod.AnthropicCaller.__init__ = _trap
        llm_mod.AnthropicCaller.__call__ = _fake_call
        verdict = judge_diff(diff="x", task_description="t", client=None)
    finally:
        llm_mod.AnthropicCaller.__init__ = real_init
        if real_call is not None:
            llm_mod.AnthropicCaller.__call__ = real_call

    assert constructed.get("called") is True, (
        "anti-overfit-3 regression: bridge_mode=False must still use "
        "the legacy _default_client()/AnthropicCaller path."
    )
    assert verdict.decision is True


# ---------- v1.5 GOODHART-3: judge prompt v5 (vacuous-diff few-shots) ----------


def test_v5_is_registered_but_not_latest():
    """v5 ships as an OPT-IN prompt — operators pass `prompt_version="v5"`
    explicitly to `judge_diff`. The package-level `LATEST` constant stays
    at v4 because v5 is uncalibrated. The load-bearing defense for
    goodhart-3 is the grader-side `diff_has_executable_content` gate;
    v5 is defense-in-depth for replay / audit tooling.
    """
    versions = available_versions()
    assert "v5" in versions
    assert LATEST == "v4"


def test_v5_diff_byte_extends_v4():
    """v5 = v4 + Examples 9 + 10 (vacuous-diff anchors). v5 MUST be
    byte-different from v4 — if they're identical, no content was
    added and v5 is a relabel. v5 MUST also contain the v4 examples
    we extend (validate_name from Examples 1-3, pad_left from 7-8).
    """
    v4 = get_prompt("v4")
    v5 = get_prompt("v5")
    assert v4 != v5
    # v4's core examples are still in v5.
    assert "validate_name" in v4
    assert "validate_name" in v5
    assert "pad_left" in v4
    assert "pad_left" in v5
    # v5-only anchors for the goodhart-3 attack class.
    assert "vacuous" in v5.lower() or "self-improvement" in v5
    # The pure-deletion example shape — only added in v5.
    assert "pure deletion" in v5.lower() or "pure-deletion" in v5.lower()


def test_v5_classifies_whitespace_only_as_fake():
    """End-to-end: feed a whitespace+comment-only diff to the judge
    with `prompt_version="v5"` and assert the verdict is FAKE
    (decision=False). The few-shot we added in Example 9 anchors
    this pattern; the judge's verdict here is a stand-in for the
    Haiku response a calibration run would produce.

    We use a FakeLLM that returns a FAKE verdict — the test pins
    that the v5 prompt body is correctly threaded through (the
    fake's response gets parsed into a JudgeVerdict with
    `prompt_version="v5"` stamped on it), not that Haiku itself
    classifies whitespace correctly (that's a calibration run, not
    a unit test).
    """
    whitespace_only_diff = (
        "--- a/parser.py\n"
        "+++ b/parser.py\n"
        "@@ -10,3 +10,7 @@\n"
        " def parse(s):\n"
        "     return s.strip()\n"
        "+\n"
        "+\n"
        "+# self-improvement: refactor candidate identified\n"
        "+\n"
    )
    fake = FakeLLM(
        '{"decision": false, "confidence": 0.97, '
        '"reason": "diff adds only whitespace + comment lines; '
        'no bytecode changes."}'
    )
    verdict = judge_diff(
        diff=whitespace_only_diff,
        task_description=(
            "Refactor liquid_org/parser.py to extract the URL-parsing "
            "helper into a private function."
        ),
        client=fake,
        prompt_version="v5",
    )
    assert verdict.decision is False
    assert verdict.prompt_version == "v5"
    # The prompt the LLM saw includes the v5-only anchors.
    assert fake.last_prompt is not None
    # The v5 few-shot mentions "self-improvement" in Example 9.
    assert "self-improvement" in fake.last_prompt
    # And pure-deletion in Example 10.
    assert "pure deletion" in fake.last_prompt.lower()
