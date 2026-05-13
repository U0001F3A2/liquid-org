"""Task-signature matcher (Claude-as-matcher).

Given an incoming `TaskSignature` and a list of candidate past `OrgGraphs`
(each with their stored signature + optional outcome z-score), rank by
similarity across all 4 axes in a single Haiku call. Return top-k.

Why one LLM call instead of separate embedding + RRF fusion:
- v0.1 scale (N<50 stored graphs) — fits easily in one Haiku context.
- Uses the existing Anthropic subscription; no new embedding API key.
- Single model judges all 4 axes coherently rather than fusing 4 indep ranks.
- Schema (TaskSignature, OrgGraphCandidate) is identical to what a future
  embedding-based matcher would consume, so swap is local to this file.

Contract: pure function w.r.t. the stores. Composition layer (W3) is
responsible for fetching candidates and calling this.
"""

from __future__ import annotations

import json
from dataclasses import dataclass

from liquid_org.composition.llm import (
    AnthropicCaller,
    LLMCaller,
    parse_json_response,
)
from liquid_org.composition.signature import TaskSignature


@dataclass(frozen=True)
class OrgGraphCandidate:
    """A retrievable past org graph, packaged for the matcher."""

    graph_id: str
    signature: TaskSignature
    outcome_z_score: float | None = None  # optional past performance hint


@dataclass(frozen=True)
class MatchedGraph:
    graph_id: str
    score: float  # 0.0 (no similarity) -> 1.0 (identical)
    reasoning: str


_RANK_PROMPT_TEMPLATE = """You are a task-similarity ranker. Compare a TARGET task signature \
against each CANDIDATE past task signature, and rank the candidates by how similar \
they are across all four axes:

1. embedding: free-text description — semantic meaning of the task.
2. tool_requirements: list of tools needed (pytest, ruff, etc.) — overlap matters.
3. decision_depth: one-shot | multi-step | debate — matching depth signals similar workflow shape.
4. output_modality: code-patch | report | diff+tests — same modality is a strong signal.

Higher overlap across MORE axes = higher score. A match on embedding alone is weak; \
a match on 3+ axes is strong. If a candidate has an outcome_z_score, prefer ones with \
higher (more positive) scores when other things are equal, but do NOT let outcome \
override poor signature match.

TARGET:
{target_json}

CANDIDATES:
{candidates_json}

Return STRICT JSON (no markdown fences, no prose before or after) matching this schema:

{{
  "rankings": [
    {{"graph_id": "<id>", "score": <0.0-1.0>, "reasoning": "<one short sentence>"}},
    ...
  ]
}}

The list MUST contain every candidate exactly once, sorted by score DESCENDING."""


def _build_rank_prompt(
    target: TaskSignature,
    candidates: list[OrgGraphCandidate],
) -> str:
    candidates_payload = [
        {
            "graph_id": c.graph_id,
            "signature": dict(c.signature),
            "outcome_z_score": c.outcome_z_score,
        }
        for c in candidates
    ]
    return _RANK_PROMPT_TEMPLATE.format(
        target_json=json.dumps(dict(target), indent=2),
        candidates_json=json.dumps(candidates_payload, indent=2),
    )


def match_signature(
    target: TaskSignature,
    candidates: list[OrgGraphCandidate],
    *,
    k: int = 3,
    client: LLMCaller | None = None,
) -> list[MatchedGraph]:
    """Rank candidates by similarity to `target`. Return top-k.

    `client` defaults to `AnthropicCaller()` (reads ANTHROPIC_API_KEY).
    Tests should inject a fake.
    """
    if not candidates:
        return []
    if k <= 0:
        return []

    caller = client or AnthropicCaller()
    prompt = _build_rank_prompt(target, candidates)
    response_text = caller(prompt, max_tokens=4096)
    data = parse_json_response(response_text)

    rankings = data.get("rankings")
    if not isinstance(rankings, list):
        raise ValueError(
            f"Matcher response missing 'rankings' list. Got: {data!r}"
        )

    # Validate each row defensively — the LLM occasionally drops a field.
    out: list[MatchedGraph] = []
    seen: set[str] = set()
    for row in rankings:
        gid = row.get("graph_id")
        score = row.get("score")
        reasoning = row.get("reasoning", "")
        if gid is None or score is None or gid in seen:
            continue
        seen.add(gid)
        try:
            score_f = float(score)
        except (TypeError, ValueError):
            continue
        out.append(
            MatchedGraph(graph_id=gid, score=score_f, reasoning=str(reasoning))
        )
        if len(out) >= k:
            break
    return out
