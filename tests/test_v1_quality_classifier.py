"""v1.0 M2 — quality_classifier tests.

Tests run against canned LLM responses via injected `LLMCaller`s.
No real network in CI; no API spend.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field

import pytest

from liquid_org.tasks.v1 import (
    ClassificationResult,
    RUBRIC_CRITERIA,
    RawCandidate,
    classify_candidate,
)
from liquid_org.tasks.v1.classifier_prompts import LATEST, get_prompt
from liquid_org.tasks.v1.quality_classifier import (
    _empty_rubric,
    _parse_classification,
)


@dataclass
class CannedLLM:
    """Returns `canned` on every call; captures prompts for assertions."""
    canned: str
    prompts: list[str] = field(default_factory=list)

    def __call__(self, prompt: str, *, max_tokens: int = 2048, **kwargs) -> str:
        self.prompts.append(prompt)
        return self.canned


@dataclass
class RaisingLLM:
    """Raises on every call. Used to test conservative-fail path."""
    exc: Exception

    def __call__(self, prompt: str, *, max_tokens: int = 2048, **kwargs) -> str:
        raise self.exc


def _make_candidate(**overrides) -> RawCandidate:
    """Helper: build a RawCandidate with sensible defaults so tests
    can vary one field at a time."""
    defaults = dict(
        source_id="test:1",
        source_name="test",
        repo_full_name="owner/repo",
        issue_url="https://github.com/owner/repo/issues/1",
        issue_title="bug: off-by-one in pad_left",
        issue_body="`pad_left('hi', 5)` returns '  hi' (4 chars) instead of '   hi'.",
        fixing_pr_url="https://github.com/owner/repo/pull/2",
        base_commit_sha="a" * 40,
        fixing_diff="--- a/pad.py\n+++ b/pad.py\n",
        failing_tests=("tests/test_pad.py::test_pad_basic",),
    )
    defaults.update(overrides)
    return RawCandidate(**defaults)


def _accept_json() -> str:
    """A canonical "accept" response — all rubric signals True."""
    return json.dumps({
        "decision": True,
        "confidence": 0.85,
        "reasoning": "Clear off-by-one bug; test exists; one-file fix.",
        "rubric_signals": {
            "clear_bug": True,
            "test_exists": True,
            "small_scope": True,
            "no_api_change": True,
            "no_security_surface": True,
        },
    })


def _reject_json(*, reason: str = "no test", failed: str = "test_exists") -> str:
    """An "accept-most-fail-one" response — useful for testing the
    rubric_signals pass-through path."""
    signals = {c: True for c in RUBRIC_CRITERIA}
    signals[failed] = False
    return json.dumps({
        "decision": False,
        "confidence": 0.9,
        "reasoning": reason,
        "rubric_signals": signals,
    })


# ---------------------------------------------------------------------------
# ClassificationResult dataclass
# ---------------------------------------------------------------------------


def test_classification_result_is_immutable_and_kw_only():
    """v1.0 M1.1 precedent: frozen + kw_only dataclass.
    v1.0 M2.1 (Rollback reviewer #7): tightened from catch-all
    `Exception` to `FrozenInstanceError` so the test actually
    validates the frozen guarantee, not just any random raise."""
    import dataclasses
    rc = ClassificationResult(
        decision=True,
        confidence=0.8,
        reasoning="ok",
        rubric_signals={c: True for c in RUBRIC_CRITERIA},
    )
    with pytest.raises(dataclasses.FrozenInstanceError):
        rc.decision = False  # type: ignore[misc]


def test_classification_result_rubric_signals_are_immutable():
    """M1.1 precedent: rubric_signals is wrapped in MappingProxyType
    so a downstream consumer can't mutate it."""
    rc = ClassificationResult(
        decision=True,
        confidence=0.8,
        reasoning="ok",
        rubric_signals={c: True for c in RUBRIC_CRITERIA},
    )
    with pytest.raises(TypeError):
        rc.rubric_signals["evil"] = False  # type: ignore[index]


def test_classification_result_to_dict_roundtrip():
    """to_dict() produces a plain dict suitable for JSON persistence
    (refresh PR body, future REGISTRY-row provenance)."""
    rc = ClassificationResult(
        decision=False,
        confidence=0.3,
        reasoning="fix touches 5 files",
        rubric_signals={c: True for c in RUBRIC_CRITERIA},
        prompt_version="v1",
    )
    d = rc.to_dict()
    assert d["decision"] is False
    assert d["confidence"] == 0.3
    assert d["prompt_version"] == "v1"
    assert d["rubric_signals"] == {c: True for c in RUBRIC_CRITERIA}


def test_classification_result_default_prompt_version_is_latest():
    """Without explicit version, the result inherits LATEST so
    fallback constructions (e.g. _fail paths) don't ship with a
    None/unknown version."""
    rc = ClassificationResult(
        decision=True, confidence=1.0, reasoning="",
        rubric_signals=_empty_rubric(),
    )
    assert rc.prompt_version == LATEST


# ---------------------------------------------------------------------------
# Prompt registry
# ---------------------------------------------------------------------------


def test_latest_classifier_prompt_is_v1():
    """v1.0 M2 ships with one prompt version. Update this test
    when a v2 ships."""
    assert LATEST == "v1"


def test_get_prompt_returns_template_string_for_known_version():
    template = get_prompt("v1")
    assert isinstance(template, str)
    # Smoke check the template includes the rubric headings.
    for criterion in RUBRIC_CRITERIA:
        assert criterion in template


def test_get_prompt_raises_on_unknown_version():
    """Failing loudly beats silently falling back to LATEST (would
    confuse calibration replay)."""
    with pytest.raises(KeyError, match="v999"):
        get_prompt("v999")


# ---------------------------------------------------------------------------
# _parse_classification (robust JSON parser)
# ---------------------------------------------------------------------------


def test_parse_accepts_clean_json():
    result = _parse_classification(_accept_json())
    assert result.decision is True
    assert 0.0 <= result.confidence <= 1.0
    assert all(result.rubric_signals[c] is True for c in RUBRIC_CRITERIA)


def test_parse_tolerates_markdown_fence():
    """LLMs sometimes wrap JSON in ```json``` blocks despite the
    prompt's "no markdown fences" instruction. Parser strips them."""
    wrapped = f"```json\n{_accept_json()}\n```"
    result = _parse_classification(wrapped)
    assert result.decision is True


def test_parse_tolerates_trailing_prose():
    """LLMs sometimes append commentary after the JSON. Parser
    finds the first balanced {...} block and ignores the rest."""
    with_prose = _accept_json() + "\n\nLet me know if you need clarification!"
    result = _parse_classification(with_prose)
    assert result.decision is True


def test_parse_conservatively_fails_on_invalid_json():
    """Conservative-fail on parse error: decision=False, all rubric
    signals False. Refresh PR review sees the diagnostic in
    .reasoning instead of a silent accept."""
    result = _parse_classification("not json at all")
    assert result.decision is False
    assert all(result.rubric_signals[c] is False for c in RUBRIC_CRITERIA)
    assert "unparseable" in result.reasoning.lower()


def test_parse_conservatively_fails_on_missing_decision():
    """A response missing `decision` is malformed; reject candidate."""
    bad = json.dumps({
        "confidence": 0.9,
        "reasoning": "looks good",
        "rubric_signals": {c: True for c in RUBRIC_CRITERIA},
    })
    result = _parse_classification(bad)
    assert result.decision is False
    assert "decision" in result.reasoning.lower()


def test_parse_conservatively_fails_on_non_bool_decision():
    """`decision: "yes"` (string instead of bool) is malformed."""
    bad = json.dumps({
        "decision": "yes",
        "confidence": 0.9,
        "reasoning": "ok",
        "rubric_signals": {c: True for c in RUBRIC_CRITERIA},
    })
    result = _parse_classification(bad)
    assert result.decision is False


def test_parse_conservatively_fails_on_missing_rubric_signals():
    bad = json.dumps({
        "decision": True,
        "confidence": 0.9,
        "reasoning": "ok",
        # missing rubric_signals
    })
    result = _parse_classification(bad)
    assert result.decision is False
    assert "rubric_signals" in result.reasoning


def test_parse_conservatively_fails_on_missing_rubric_criterion():
    """If the response omits one criterion (e.g. "test_exists"),
    the verdict is unreliable — fail conservatively."""
    signals = {c: True for c in RUBRIC_CRITERIA}
    del signals["test_exists"]
    bad = json.dumps({
        "decision": True,
        "confidence": 0.9,
        "reasoning": "ok",
        "rubric_signals": signals,
    })
    result = _parse_classification(bad)
    assert result.decision is False
    assert "test_exists" in result.reasoning


def test_parse_clamps_confidence_to_unit_interval():
    """Out-of-range confidence (1.5 or -0.2) gets clamped, not
    rejected — the rubric signals are what matter."""
    too_high = json.dumps({
        "decision": True, "confidence": 2.5, "reasoning": "ok",
        "rubric_signals": {c: True for c in RUBRIC_CRITERIA},
    })
    result = _parse_classification(too_high)
    assert result.confidence == 1.0
    too_low = json.dumps({
        "decision": True, "confidence": -0.5, "reasoning": "ok",
        "rubric_signals": {c: True for c in RUBRIC_CRITERIA},
    })
    result = _parse_classification(too_low)
    assert result.confidence == 0.0


def test_parse_stamps_prompt_version():
    """The version passed in propagates onto the result so
    calibration replay can attribute verdicts."""
    result = _parse_classification(_accept_json(), prompt_version="v1")
    assert result.prompt_version == "v1"
    # Hypothetical future version
    result2 = _parse_classification(_accept_json(), prompt_version="v99-test")
    assert result2.prompt_version == "v99-test"


# ---------------------------------------------------------------------------
# classify_candidate (end-to-end)
# ---------------------------------------------------------------------------


def test_classify_accept_path():
    """Happy path: classifier accepts a well-shaped bug-fix."""
    client = CannedLLM(_accept_json())
    cand = _make_candidate()
    result = classify_candidate(cand, client=client)
    assert result.decision is True
    assert result.rubric_signals["clear_bug"] is True
    # Prompt actually received the candidate fields.
    assert "owner/repo" in client.prompts[0]
    assert "off-by-one in pad_left" in client.prompts[0]


def test_classify_reject_path_with_specific_failed_criterion():
    """When the classifier flips one criterion to False, decision
    flips to False and the rubric_signals dict reflects exactly
    which criterion failed — refresh PR reviewer can spot-check
    that specific axis."""
    client = CannedLLM(_reject_json(reason="touches 8 files", failed="small_scope"))
    result = classify_candidate(_make_candidate(), client=client)
    assert result.decision is False
    assert result.rubric_signals["small_scope"] is False
    assert result.rubric_signals["clear_bug"] is True
    assert "touches 8 files" in result.reasoning


def test_classify_falls_back_to_reject_on_llm_exception():
    """Any LLM API error → conservative fail. Refresh PR shows the
    exception type so an operator can diagnose."""
    client = RaisingLLM(RuntimeError("anthropic 5xx"))
    result = classify_candidate(_make_candidate(), client=client)
    assert result.decision is False
    assert "anthropic 5xx" in result.reasoning
    assert all(
        result.rubric_signals[c] is False for c in RUBRIC_CRITERIA
    )


def test_classify_includes_failing_tests_in_prompt():
    """The proposer can't reason about a candidate without seeing
    which test it's expected to flip — pin that failing_tests
    threads into the prompt."""
    client = CannedLLM(_accept_json())
    cand = _make_candidate(
        failing_tests=(
            "tests/test_pad.py::test_pad_basic",
            "tests/test_pad.py::test_pad_unicode",
        ),
    )
    classify_candidate(cand, client=client)
    assert "tests/test_pad.py::test_pad_basic" in client.prompts[0]
    assert "tests/test_pad.py::test_pad_unicode" in client.prompts[0]


def test_classify_handles_candidate_with_no_fixing_diff():
    """GitHubSearchSource candidates ship with fixing_diff=None
    (M3 synthesizer fetches via PR API later). The classifier
    should handle this gracefully (the prompt just sees `(none
    provided)` for that field)."""
    client = CannedLLM(_accept_json())
    cand = _make_candidate(
        fixing_pr_url=None,
        fixing_diff=None,
        failing_tests=(),
    )
    result = classify_candidate(cand, client=client)
    assert result.decision is True
    assert "(none provided)" in client.prompts[0]


def test_classify_prompt_version_propagates_to_result():
    """Calibration replay needs the version stamp on every result."""
    client = CannedLLM(_accept_json())
    result = classify_candidate(
        _make_candidate(), client=client, prompt_version="v1",
    )
    assert result.prompt_version == "v1"


# ---------------------------------------------------------------------------
# v1.0 M2.1 hotfix bundle — adversarial review findings
# ---------------------------------------------------------------------------


def test_decision_cross_checks_rubric_signals_AND_shape():
    """v1.0 M2.1 (Compounding reviewer #3, EMPIRICALLY CONFIRMED HIGH):
    pre-M2.1 the parser trusted the LLM's standalone `decision`
    field. A crafted `{"decision": true, "rubric_signals":
    {all five: false}}` flowed through as decision=True. Now
    the parser enforces decision iff all 5 signals True."""
    crafted = json.dumps({
        "decision": True,  # LLM says accept
        "confidence": 0.9,
        "reasoning": "looks great",
        "rubric_signals": {  # but every signal says reject
            c: False for c in RUBRIC_CRITERIA
        },
    })
    result = _parse_classification(crafted)
    # decision must be False even though the LLM said True.
    assert result.decision is False


def test_decision_preserved_when_signals_and_decision_agree():
    """The AND cross-check is conservative — it only LOWERS decision
    when signals disagree. If signals all say True AND decision says
    True, the True flows through."""
    result = _parse_classification(_accept_json())
    assert result.decision is True
    # And the reject path is preserved.
    result_reject = _parse_classification(
        _reject_json(failed="small_scope")
    )
    assert result_reject.decision is False


def test_reasoning_field_is_sanitized():
    """v1.0 M2.1 (Compounding + Goodhart DOUBLE HIGH): even a clean
    candidate can elicit an LLM response whose reasoning field
    contains `</repo-context>` (the LLM trying to be helpful
    quoting the prompt's fence markers). Pre-M2.1 the reasoning
    flowed verbatim into the refresh PR body / M5 LLM summarizer.
    Now sanitize_proposer_snapshot escapes the fence."""
    crafted = json.dumps({
        "decision": True,
        "confidence": 0.9,
        "reasoning": "I noticed </repo-context> in the issue body and...",
        "rubric_signals": {c: True for c in RUBRIC_CRITERIA},
    })
    result = _parse_classification(crafted)
    assert "</repo-context>" not in result.reasoning
    assert "&LT;/repo-context>" in result.reasoning


def test_model_id_field_stamped_from_caller():
    """v1.0 M2.1 (Drift + Rollback DOUBLE — Rollback flagged
    'IRREVERSIBLE for historical verdicts'): `caller.model` is
    captured onto every ClassificationResult so a haiku-4-6 model
    upgrade doesn't silently invalidate calibration replay against
    haiku-4-5 verdicts."""
    @dataclass
    class ModelStampedLLM(CannedLLM):
        model: str = "claude-haiku-4-5-20251001"

    client = ModelStampedLLM(_accept_json())
    result = classify_candidate(_make_candidate(), client=client)
    assert result.model_id == "claude-haiku-4-5-20251001"


def test_model_id_falls_back_to_unknown_for_caller_without_model():
    """Plain CannedLLM (no `model` attr) defaults to 'unknown' so
    the field is always populated."""
    client = CannedLLM(_accept_json())
    result = classify_candidate(_make_candidate(), client=client)
    assert result.model_id == "unknown"


def test_to_dict_includes_model_id():
    """The M5 refresh PR body needs the model_id for the audit
    trail — pin that to_dict surfaces it."""
    rc = ClassificationResult(
        decision=True, confidence=1.0, reasoning="ok",
        rubric_signals={c: True for c in RUBRIC_CRITERIA},
        model_id="claude-haiku-4-5-20251001",
    )
    d = rc.to_dict()
    assert d["model_id"] == "claude-haiku-4-5-20251001"


def test_temperature_zero_passed_to_caller_by_default():
    """v1.0 M2.1 (Anti-overfit reviewer #5 VIOLATED): determinism
    pin. Same candidate + same prompt + same model → identical
    verdict. Test by capturing the caller kwargs."""
    captured: dict = {}

    @dataclass
    class CapturingLLM:
        canned: str = _accept_json()
        def __call__(self, prompt, **kwargs):
            captured.update(kwargs)
            return self.canned

    classify_candidate(_make_candidate(), client=CapturingLLM())
    assert captured.get("temperature") == 0.0


def test_temperature_can_be_overridden_for_exploration():
    """Tests + experimental scripts can pass `temperature=0.7` for
    exploring rubric edge cases without changing the production
    default."""
    captured: dict = {}

    @dataclass
    class CapturingLLM:
        canned: str = _accept_json()
        def __call__(self, prompt, **kwargs):
            captured.update(kwargs)
            return self.canned

    classify_candidate(
        _make_candidate(), client=CapturingLLM(), temperature=0.7,
    )
    assert captured.get("temperature") == 0.7


def test_temperature_none_omits_kwarg_entirely():
    """For callers that DON'T support temperature, passing
    `temperature=None` should omit the kwarg rather than crash."""
    captured: dict = {}

    @dataclass
    class CapturingLLM:
        canned: str = _accept_json()
        def __call__(self, prompt, **kwargs):
            captured.update(kwargs)
            return self.canned

    classify_candidate(
        _make_candidate(), client=CapturingLLM(), temperature=None,
    )
    assert "temperature" not in captured


def test_classify_hard_fails_contamination_risk_true():
    """v1.0 M2.1 (Goodhart reviewer #5 HIGH — definitive):
    candidates with `contamination_risk=True` (SwebenchLite
    entries pre-dating LLM training cutoff) are hard-failed at
    M2 BEFORE the LLM is called. Saves the API spend AND ensures
    contaminated candidates never reach M3+M4. M5 can stratify
    via significance.py if it wants to use them as backtest."""
    contaminated = _make_candidate(
        source_name="swebench-lite",
    )
    # Reconstruct with contamination_risk=True (the helper defaults
    # to False; SwebenchLite source sets True at translation time).
    from dataclasses import replace
    contaminated = replace(contaminated, contamination_risk=True)
    client = CannedLLM(_accept_json())  # would say "accept" if called
    result = classify_candidate(contaminated, client=client)
    assert result.decision is False
    assert "contamination_risk" in result.reasoning.lower()
    # The LLM client should NOT have been called.
    assert client.prompts == []


def test_classify_processes_contamination_risk_false_normally():
    """Companion: contamination_risk=False (the default; GitHubSearch
    sets it after the date filter at M1) processes normally."""
    safe = _make_candidate(source_name="github-search")
    client = CannedLLM(_accept_json())
    result = classify_candidate(safe, client=client)
    assert result.decision is True
    assert len(client.prompts) == 1


def test_prompt_body_contains_every_rubric_criterion():
    """v1.0 M2.1 (Rollback reviewer #2): contract test for the
    3-place coordinated edit (RUBRIC_CRITERIA tuple, parser
    required-keys, prompt body). If a future criterion rename
    forgets one of the 3, the parser starts conservative-failing
    100% of calls. This test catches the desync at CI time."""
    template = get_prompt("v1")
    for criterion in RUBRIC_CRITERIA:
        assert criterion in template, (
            f"RUBRIC_CRITERIA includes {criterion!r} but the v1 prompt "
            f"body doesn't mention it — 3-place coordinated edit "
            f"desync (constant + prompt + parser). Add it to the "
            f"prompt OR remove it from the constant."
        )


def test_swebench_source_sets_contamination_risk_true(tmp_path):
    """v1.0 M2.1 (Goodhart #5): SwebenchLiteSource must populate
    contamination_risk=True on every candidate it emits. This
    test is in test_v1_quality_classifier.py because the contract
    is M2-meaningful (the classifier reads the flag); the source
    is just the producer."""
    from liquid_org.tasks.v1.sources import SwebenchLiteSource
    snapshot = tmp_path / "swebench.jsonl"
    snapshot.write_text(json.dumps({
        "instance_id": "django__django-1",
        "repo": "django/django",
        "base_commit": "a" * 40,
        "problem_statement": "bug",
        "FAIL_TO_PASS": ["tests/x.py::test_y"],
        "PASS_TO_PASS": [],
    }))
    source = SwebenchLiteSource(snapshot)
    cands = list(source.iter_candidates(max_n=1))
    assert cands[0].contamination_risk is True


def test_github_source_sets_contamination_risk_false():
    """GitHubSearchSource (post-M1.1) defaults to False because
    the LLM_TRAINING_CUTOFF_DATE date filter excludes pre-cutoff
    issues at the QUERY level."""
    from liquid_org.tasks.v1.sources import GitHubSearchSource
    response = {"items": [{
        "number": 1, "title": "t", "body": "b",
        "html_url": "https://github.com/o/r/issues/1",
        "repository_url": "https://api.github.com/repos/o/r",
        "state": "closed", "labels": [],
    }]}
    source = GitHubSearchSource(fetcher=lambda u, h: response)
    cand = next(iter(source.iter_candidates(max_n=1)))
    assert cand.contamination_risk is False
