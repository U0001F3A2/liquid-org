"""v1.1-m4 — Talent inventor (failure-driven new personas).

Reads a CLUSTER of gate-failure trace excerpts grouped by the talent
whose output was the proximate cause, plus the current TalentSeed
roster, and asks an "inventor" LLM to propose a single new
`TalentSeed` whose persona would fill the observed gap.

# Why this exists

EvoMAC's "updating team" pattern + ADAS (arXiv:2408.08435, vendored)
archive-conditioned agent generation. The seed roster covers code-
refactor + finance-analysis but the dogfood loop keeps producing
failure clusters that no existing talent owns. Hand-curating new
talents N=1 doesn't scale; the inventor closes that loop.

# Design

- Mirrors `liquid_org.composition.picker` shape:
  - Versioned prompt (`inventor_prompts/vN`).
  - `TalentProposal` frozen+kw_only dataclass with `prompt_version`
    + `model_id` provenance (v1.0 M2.1 precedent).
  - Conservative-fail: returns `kind="no_change"` on LLM error,
    parse failure, id collision, or any drift-guard violation.
  - Sanitizes every failure excerpt + each existing-talent
    persona_prompt via `sanitize_proposer_snapshot` (v0.9.1 + v1.0
    M2.1 precedent) before prompt assembly. Excerpts come from
    real LLM traces; existing personas live in code today but the
    LLM-generated ones from this very module will eventually go
    back through this same pipe.
- Returns a single `TalentProposal` (NEVER raises in the happy or
  conservative-fail paths — only invalid argument types raise).

# What this module does NOT do

- Cluster failures. The caller hands in a `FailureCluster` already
  grouped by proximate-cause talent. Clustering is a future m4.1.
- Persist proposals to SEED_TALENTS or the talents table. Promotion
  needs human review + a gate; that's a future m4.2.
- Wire into the dogfood loop. Pure module + tests.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal

from liquid_org.security import sanitize_proposer_snapshot
from liquid_org.talents.inventor_prompts import LATEST, get_prompt
from liquid_org.talents.seeds import TalentSeed

if TYPE_CHECKING:
    from liquid_org.composition.llm import LLMCaller

# Inventor needs to DESIGN persona prompts — a strong-reasoning task.
# The talent substrate is load-bearing for self-modification quality, so the
# default favors a capable reasoning model over a low-cost fallback.
DEFAULT_INVENTOR_MODEL = "claude-opus-4-7"

# v1.1-m4 drift guards. The existing seed personas are all >100
# characters; anything below 80 is almost certainly a degenerate
# truncation from the LLM rather than a real persona body.
MIN_PERSONA_LENGTH = 80

# Provenance tags the inventor must include so promoted talents stay
# distinguishable from hand-authored seeds.
PROVENANCE_TAGS = ("v1.1-invented", "seed")


@dataclass(frozen=True, kw_only=True)
class FailureCluster:
    """A cluster of gate-failure trace excerpts grouped by the talent
    whose output was the proximate cause of the failures.

    The caller is responsible for building this — the inventor just
    consumes it. v1.1-m4 ships the consumer; a future m4.1 will ship
    the clustering pass over `raw_outcome.judge_verdict.decision=False`
    rows.

    `failure_excerpts` are already-sanitized snippets, one per
    observed failure in the cluster. The inventor sanitizes again on
    the way in (defense in depth — the cluster-builder might forget).
    """

    proximate_talent_id: str
    failure_excerpts: tuple[str, ...]
    cluster_size: int


@dataclass(frozen=True, kw_only=True)
class TalentProposal:
    """The inventor's structured output.

    `kind="propose"` means a new talent is proposed; all of
    `id_hint`, `persona_prompt`, `tools`, `model_preference`, `tags`
    are populated.

    `kind="no_change"` means the inventor saw no clear gap (failure
    cluster too diverse, or an existing talent already covers the
    role). Conservative-fail signal — also returned on any LLM
    error, parse failure, or drift-guard violation. In this case
    `id_hint`, `persona_prompt`, `tools`, `model_preference`, `tags`
    are all None and `confidence` is 0.0.

    `prompt_version` + `model_id` are the calibration anchors —
    same role as v1.0 M2.1's `ClassificationResult` fields. A
    proposal made under v1/opus is replayable + comparable against
    a proposal made under v2/sonnet later.
    """

    kind: Literal["propose", "no_change"]
    id_hint: str | None
    persona_prompt: str | None
    tools: tuple[str, ...] | None
    model_preference: str | None
    tags: tuple[str, ...] | None
    rationale: str
    confidence: float
    prompt_version: str = field(default=LATEST)
    model_id: str = field(default="unknown")

    def to_dict(self) -> dict:
        return {
            "kind": self.kind,
            "id_hint": self.id_hint,
            "persona_prompt": self.persona_prompt,
            "tools": list(self.tools) if self.tools is not None else None,
            "model_preference": self.model_preference,
            "tags": list(self.tags) if self.tags is not None else None,
            "rationale": self.rationale,
            "confidence": self.confidence,
            "prompt_version": self.prompt_version,
            "model_id": self.model_id,
        }


def _default_client() -> "LLMCaller":
    """Construct the production inventor client. Lazy import so test
    runs that always inject a fake never need credentials."""
    from liquid_org.composition.llm import AnthropicCaller

    return AnthropicCaller(model=DEFAULT_INVENTOR_MODEL)


def _no_change(
    rationale: str, *, prompt_version: str, model_id: str
) -> TalentProposal:
    """Build the conservative-fail TalentProposal. All gap fields
    None, confidence 0.0 — the caller can pattern-match on
    `kind == "no_change"` without having to inspect every field."""
    return TalentProposal(
        kind="no_change",
        id_hint=None,
        persona_prompt=None,
        tools=None,
        model_preference=None,
        tags=None,
        rationale=rationale,
        confidence=0.0,
        prompt_version=prompt_version,
        model_id=model_id,
    )


def _format_existing_talents(existing: list[TalentSeed]) -> str:
    """Compact roster the inventor reads. One block per talent with
    id, tags, tools, and the sanitized persona body — so the
    inventor sees both the shape (tags/tools) and the substance
    (persona_prompt) of what already exists."""
    if not existing:
        return "(roster empty)"
    blocks: list[str] = []
    for talent in existing:
        # Sanitize every persona body — these are static strings
        # today but the LLM-generated ones from this very module
        # will eventually round-trip through here. Defense in depth.
        safe_persona = sanitize_proposer_snapshot(
            talent.get("persona_prompt", ""), max_bytes=4_000
        )
        tools_str = ", ".join(talent.get("tools", []) or []) or "(none)"
        tags_str = ", ".join(talent.get("tags", []) or []) or "(none)"
        blocks.append(
            f"id: {talent.get('id', '<unknown>')}\n"
            f"  tags: {tags_str}\n"
            f"  tools: {tools_str}\n"
            f"  persona: {safe_persona}"
        )
    return "\n\n".join(blocks)


def _format_excerpts(excerpts: tuple[str, ...]) -> str:
    """Numbered failure-excerpt blocks. Each excerpt is sanitized
    again here (defense in depth — the cluster-builder might forget,
    and these snippets come from real LLM traces which can carry
    prompt-injection payloads)."""
    if not excerpts:
        return "(no excerpts)"
    blocks: list[str] = []
    for idx, excerpt in enumerate(excerpts, start=1):
        safe = sanitize_proposer_snapshot(str(excerpt), max_bytes=4_000)
        blocks.append(f"[failure {idx}]\n{safe}")
    return "\n\n".join(blocks)


# Match the first balanced { ... } block in a string. Tolerates
# leading prose + fences even though the prompt forbids them — the
# LLM occasionally adds an apology line or wraps in ```json.
_JSON_BLOCK_RE = re.compile(r"\{.*\}", re.DOTALL)


def _parse_proposal(
    text: str,
    *,
    existing_ids: set[str],
    prompt_version: str,
    model_id: str,
) -> TalentProposal:
    """Parse the LLM JSON response into a `TalentProposal`.

    Conservative-fail: any failure (no JSON, wrong shape, drift-guard
    violation, id collision) returns a `no_change` proposal with a
    descriptive rationale rather than raising. The caller treats
    `kind == "no_change"` as "inventor declined; don't promote
    anything from this cluster."
    """
    if not text or not text.strip():
        return _no_change(
            "inventor returned empty response",
            prompt_version=prompt_version,
            model_id=model_id,
        )
    match = _JSON_BLOCK_RE.search(text)
    if match is None:
        return _no_change(
            "inventor response had no JSON object",
            prompt_version=prompt_version,
            model_id=model_id,
        )
    try:
        obj = json.loads(match.group(0))
    except json.JSONDecodeError:
        return _no_change(
            "inventor response was not valid JSON",
            prompt_version=prompt_version,
            model_id=model_id,
        )
    if not isinstance(obj, dict):
        return _no_change(
            "inventor response was not a JSON object",
            prompt_version=prompt_version,
            model_id=model_id,
        )

    kind = obj.get("kind")
    rationale_raw = obj.get("rationale", "")
    rationale = sanitize_proposer_snapshot(str(rationale_raw), max_bytes=2_000)
    try:
        conf = float(obj.get("confidence", 0.0))
    except (TypeError, ValueError):
        conf = 0.0
    conf = max(0.0, min(1.0, conf))

    if kind == "no_change":
        # The LLM explicitly declined. Honor it; carry the rationale.
        return _no_change(
            rationale or "inventor declined (no_change)",
            prompt_version=prompt_version,
            model_id=model_id,
        )

    if kind != "propose":
        return _no_change(
            f"inventor returned unknown kind {kind!r}",
            prompt_version=prompt_version,
            model_id=model_id,
        )

    # ----- drift guards on a "propose" -----
    id_hint = obj.get("id_hint")
    if not isinstance(id_hint, str) or not id_hint.startswith("t-"):
        return _no_change(
            "proposed id_hint missing or did not start with 't-'",
            prompt_version=prompt_version,
            model_id=model_id,
        )
    if id_hint in existing_ids:
        return _no_change(
            f"proposed id_hint {id_hint!r} collides with existing talent",
            prompt_version=prompt_version,
            model_id=model_id,
        )

    persona_raw = obj.get("persona_prompt")
    if not isinstance(persona_raw, str) or len(persona_raw.strip()) < MIN_PERSONA_LENGTH:
        return _no_change(
            "proposed persona_prompt missing or too short "
            f"(< {MIN_PERSONA_LENGTH} chars)",
            prompt_version=prompt_version,
            model_id=model_id,
        )
    # Sanitize the persona body — it will round-trip into future
    # inventor prompts via _format_existing_talents.
    persona_prompt = sanitize_proposer_snapshot(persona_raw, max_bytes=8_000)

    tools_raw = obj.get("tools", [])
    if not isinstance(tools_raw, list):
        return _no_change(
            "proposed tools must be a list",
            prompt_version=prompt_version,
            model_id=model_id,
        )
    if not all(isinstance(t, str) for t in tools_raw):
        return _no_change(
            "proposed tools must contain only strings",
            prompt_version=prompt_version,
            model_id=model_id,
        )
    tools = tuple(tools_raw)

    tags_raw = obj.get("tags", [])
    if not isinstance(tags_raw, list):
        return _no_change(
            "proposed tags must be a list",
            prompt_version=prompt_version,
            model_id=model_id,
        )
    if not all(isinstance(t, str) for t in tags_raw):
        return _no_change(
            "proposed tags must contain only strings",
            prompt_version=prompt_version,
            model_id=model_id,
        )
    # Provenance tag is mandatory so promoted talents stay
    # distinguishable from hand-authored seeds.
    if not any(t in PROVENANCE_TAGS for t in tags_raw):
        return _no_change(
            "proposed tags must contain 'v1.1-invented' or 'seed' "
            "for provenance",
            prompt_version=prompt_version,
            model_id=model_id,
        )
    # v1.3-m6 Fix #2 (3 reviewers): reject proposals that include
    # lifecycle-bypass tags. The promoter ALSO strips these at the
    # promotion boundary (defense in depth) but rejecting them
    # upfront keeps the buffer clean + gives the inventor's prompt
    # a clear "don't ask for self-immortality" signal in the
    # rejection rationale.
    forbidden_lifecycle_tags = {"pinned", "protected"}
    matched = [
        t for t in tags_raw if t.strip().lower() in forbidden_lifecycle_tags
    ]
    if matched:
        return _no_change(
            f"proposed tags must not include lifecycle-bypass "
            f"keywords ({sorted(forbidden_lifecycle_tags)}); "
            f"offending: {matched}",
            prompt_version=prompt_version,
            model_id=model_id,
        )
    tags = tuple(tags_raw)

    model_pref = obj.get("model_preference") or DEFAULT_INVENTOR_MODEL
    if not isinstance(model_pref, str):
        model_pref = DEFAULT_INVENTOR_MODEL

    return TalentProposal(
        kind="propose",
        id_hint=id_hint,
        persona_prompt=persona_prompt,
        tools=tools,
        model_preference=model_pref,
        tags=tags,
        rationale=rationale or "(no rationale)",
        confidence=conf,
        prompt_version=prompt_version,
        model_id=model_id,
    )


def invent(
    cluster: FailureCluster,
    existing_talents: list[TalentSeed],
    *,
    client: "LLMCaller | None" = None,
    prompt_version: str = LATEST,
    max_tokens: int = 1_200,
    temperature: float = 0.0,
) -> TalentProposal:
    """Propose a new talent to fill the gap implied by a failure cluster.

    Conservative-fail discipline (v0.9 + v1.0 M2.1 precedent):
      - Empty cluster (no excerpts) → no_change.
      - LLM call raises → no_change.
      - Parse failure → no_change.
      - Drift-guard violation (id shape, persona length, tools/tags
        shape, missing provenance tag) → no_change.
      - id_hint collision with any existing TalentSeed → no_change.

    Every failure_excerpt and every existing-talent persona body is
    re-sanitized via `sanitize_proposer_snapshot` on the way into
    the prompt — defense in depth against prompt-injection payloads
    that the cluster-builder might have missed.
    """
    if client is None:
        client = _default_client()
    model_id = str(getattr(client, "model", "unknown"))

    if not cluster.failure_excerpts:
        # Symmetric with picker's empty-templates path: refuse to
        # call the LLM when there's nothing to reason over.
        return _no_change(
            "cluster has no failure excerpts to reason over",
            prompt_version=prompt_version,
            model_id=model_id,
        )

    existing_ids = {t.get("id", "") for t in existing_talents}

    proximate = sanitize_proposer_snapshot(
        str(cluster.proximate_talent_id), max_bytes=500
    )
    excerpts_block = _format_excerpts(cluster.failure_excerpts)
    existing_block = _format_existing_talents(existing_talents)

    prompt = get_prompt(prompt_version).format(
        proximate_talent=proximate,
        failure_excerpts=excerpts_block,
        existing_talents=existing_block,
    )
    try:
        response = client(
            prompt, max_tokens=max_tokens, temperature=temperature
        )
    except Exception as e:
        # Conservative-fail: any LLM error → no_change. The caller
        # treats this as "inventor declined; don't promote anything
        # from this cluster."
        return _no_change(
            f"inventor LLM call raised: {type(e).__name__}",
            prompt_version=prompt_version,
            model_id=model_id,
        )

    return _parse_proposal(
        response,
        existing_ids=existing_ids,
        prompt_version=prompt_version,
        model_id=model_id,
    )


__all__ = [
    "DEFAULT_INVENTOR_MODEL",
    "MIN_PERSONA_LENGTH",
    "PROVENANCE_TAGS",
    "FailureCluster",
    "TalentProposal",
    "invent",
]
