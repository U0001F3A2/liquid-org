"""Matcher tests — uses a fake LLMCaller; no network calls."""

from __future__ import annotations

import json

from liquid_org.composition.matcher import (
    MatchedGraph,
    OrgGraphCandidate,
    match_signature,
)
from liquid_org.composition.signature import TaskSignature


def _sig(embedding: str, depth: str = "multi-step") -> TaskSignature:
    return TaskSignature(
        embedding=embedding,
        tool_requirements=["pytest", "ruff"],
        decision_depth=depth,
        output_modality="code-patch",
    )


class FakeLLM:
    """Deterministic stand-in for AnthropicCaller. Returns canned text."""

    def __init__(self, response: str) -> None:
        self.response = response
        self.calls: list[str] = []

    def __call__(self, prompt: str, *, max_tokens: int = 2048, **kwargs) -> str:
        self.calls.append(prompt)
        return self.response


def test_empty_candidate_list_returns_empty():
    result = match_signature(_sig("anything"), candidates=[], client=FakeLLM("{}"))
    assert result == []


def test_returns_topk_in_order():
    target = _sig("refactor the auth module")
    candidates = [
        OrgGraphCandidate("g-auth", _sig("refactor auth module")),
        OrgGraphCandidate("g-db", _sig("rewrite db layer")),
        OrgGraphCandidate("g-doc", _sig("document the api")),
    ]
    response = json.dumps(
        {
            "rankings": [
                {"graph_id": "g-auth", "score": 0.92, "reasoning": "near-identical"},
                {"graph_id": "g-db", "score": 0.41, "reasoning": "different domain"},
                {"graph_id": "g-doc", "score": 0.18, "reasoning": "different modality"},
            ]
        }
    )
    result = match_signature(target, candidates, k=2, client=FakeLLM(response))
    assert len(result) == 2
    assert result[0] == MatchedGraph("g-auth", 0.92, "near-identical")
    assert result[1].graph_id == "g-db"


def test_tolerates_markdown_fences():
    target = _sig("x")
    candidates = [OrgGraphCandidate("g-1", _sig("y"))]
    response = (
        "```json\n"
        + json.dumps({"rankings": [{"graph_id": "g-1", "score": 0.5, "reasoning": "."}]})
        + "\n```"
    )
    result = match_signature(target, candidates, k=1, client=FakeLLM(response))
    assert result[0].graph_id == "g-1"


def test_skips_rows_missing_fields_without_raising():
    target = _sig("x")
    candidates = [
        OrgGraphCandidate("g-1", _sig("y")),
        OrgGraphCandidate("g-2", _sig("z")),
    ]
    response = json.dumps(
        {
            "rankings": [
                {"graph_id": "g-1", "reasoning": "missing score"},  # dropped
                {"graph_id": "g-2", "score": 0.7, "reasoning": "ok"},
            ]
        }
    )
    result = match_signature(target, candidates, k=3, client=FakeLLM(response))
    assert [m.graph_id for m in result] == ["g-2"]


def test_deduplicates_repeated_graph_ids():
    target = _sig("x")
    candidates = [OrgGraphCandidate("g-1", _sig("y"))]
    response = json.dumps(
        {
            "rankings": [
                {"graph_id": "g-1", "score": 0.9, "reasoning": "first"},
                {"graph_id": "g-1", "score": 0.1, "reasoning": "duplicate"},
            ]
        }
    )
    result = match_signature(target, candidates, k=3, client=FakeLLM(response))
    assert len(result) == 1
    assert result[0].reasoning == "first"


def test_invalid_response_raises():
    target = _sig("x")
    candidates = [OrgGraphCandidate("g-1", _sig("y"))]
    response = json.dumps({"results": "wrong key"})  # missing 'rankings'
    try:
        match_signature(target, candidates, client=FakeLLM(response))
    except ValueError as e:
        assert "rankings" in str(e)
    else:
        raise AssertionError("expected ValueError")


def test_match_signature_passes_temperature_zero():
    """Determinism: same (target, candidates) must always produce the same
    ranking. match_signature MUST pass temperature=0.0 to the LLM."""

    seen_kwargs = {}

    class Recording:
        def __call__(self, prompt, *, max_tokens=2048, **kwargs):
            seen_kwargs.update(kwargs)
            return json.dumps({"rankings": []})

    target = _sig("x")
    candidates = [OrgGraphCandidate("g-1", _sig("y"))]
    match_signature(target, candidates, client=Recording())
    assert seen_kwargs.get("temperature") == 0.0


def test_prompt_includes_traces_when_present():
    """v0.2: when an OrgGraphCandidate carries `traces`, the ranking prompt
    must include them so the matcher can use richer evidence."""
    target = _sig("x")
    candidates = [
        OrgGraphCandidate(
            "g-with-traces",
            _sig("y"),
            traces="--- proposer ---\nMARKER_PROPOSER_OUTPUT_X9Q\n",
        ),
        OrgGraphCandidate("g-no-traces", _sig("z")),  # no traces field set
    ]
    response = json.dumps(
        {
            "rankings": [
                {"graph_id": "g-with-traces", "score": 0.9, "reasoning": "."},
                {"graph_id": "g-no-traces", "score": 0.5, "reasoning": "."},
            ]
        }
    )
    fake = FakeLLM(response)
    match_signature(target, candidates, client=fake)

    # The fake captured exactly one prompt.
    assert len(fake.calls) == 1
    prompt = fake.calls[0]
    # Trace marker from the rich candidate is in the prompt.
    assert "MARKER_PROPOSER_OUTPUT_X9Q" in prompt
    # The TRACES section header appears once for the rich candidate.
    assert prompt.count("### TRACES for g-with-traces") == 1
    # The bare candidate's id appears but with no TRACES section.
    assert "g-no-traces" in prompt
    assert "### TRACES for g-no-traces" not in prompt
