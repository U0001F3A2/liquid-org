"""v1.1 M3 — Reflector: post-trace topology suggestions.

After a graph runs, an LLM reads the trace and proposes ONE
structural edit to the team's communication graph that — if applied
to the next run — would plausibly fix the problem observed.
Suggestions enter a candidate pool the M2 composer reads.

# Why this exists

The v1.1 design (§M3): the bandit + mutator stack EXPLORES random
structural mutations; the reflector explores GROUNDED structural
mutations — edits motivated by concrete trace evidence ("the
proposer kept asking the reader for context; add a feedback edge
reader←proposer"). Closest published shape: TextGrad (Nature 2025,
arXiv:2406.07496) for textual backprop through team graphs, and
EvoMAC (ICLR'25, arXiv:2410.16946) for failure-trace → textual-
backprop → topology edit. Neither paper is vendored as a runtime
dep — the reflector implements the SHAPE in our own style.

# Design

- Mirrors `liquid_org.composition.picker` shape:
  - Versioned prompt (reflector_prompts/vN).
  - `TopologySuggestion` frozen+kw_only dataclass with
    `prompt_version` + `model_id` provenance (v1.0 M2.1 precedent).
  - Conservative-fail: any LLM error / parse failure / invented
    slot label / invalid pattern returns a `no_change` suggestion.
    The composer treats `no_change` as a no-op.
  - Sanitizes the task description + each trace content snippet
    via `sanitize_proposer_snapshot` (v0.9.1 precedent — trace
    content may carry prompt-injection payloads from previous LLM
    outputs).
- Drift guard: `src` and `dst` MUST reference slot labels actually
  present in the input topology; invented labels → `no_change`.
  `pattern` MUST be one of the four `_VALID_EDGE_PATTERNS` the
  runtime compiler understands; invalid → `no_change`.

# What this module does NOT do

- It does NOT apply suggestions. A future milestone wires applied
  suggestions back to the `org_graphs` table.
- It does NOT persist suggestions to the database. The suggestion
  IS the return value.
- It does NOT wire into the orchestrator. Pure module + tests only.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal

from liquid_org.composition.mutator import _VALID_EDGE_PATTERNS
from liquid_org.composition.reflector_prompts import LATEST, get_prompt
from liquid_org.orgs.seeds import SeedTopology
from liquid_org.security import sanitize_proposer_snapshot

if TYPE_CHECKING:
    from liquid_org.composition.llm import LLMCaller

DEFAULT_REFLECTOR_MODEL = "claude-haiku-4-5-20251001"

SuggestionKind = Literal[
    "add_edge", "remove_edge", "swap_edge_pattern", "no_change",
]

_VALID_KINDS: frozenset[str] = frozenset(
    ("add_edge", "remove_edge", "swap_edge_pattern", "no_change")
)

# Cap each trace message's content at 2KB before assembly so a single
# runaway LLM output in the trace can't blow the reflector prompt
# budget. The full trace is also capped at 32KB downstream.
_PER_MESSAGE_CAP_BYTES = 2_000
_TRACE_CAP_BYTES = 32_000
_TASK_CAP_BYTES = 8_000


@dataclass(frozen=True, kw_only=True)
class TopologySuggestion:
    """One proposed topology edit + provenance.

    `kind` is the edit class. `no_change` is the conservative-fail
    signal (LLM error, parse failure, drift-guard rejection, or the
    LLM itself chose `no_change`). The composer treats it as a no-op.

    `src` / `dst` reference slot labels in the topology the reflector
    READ. They are None when `kind == "no_change"`.

    `pattern` is the edge-pattern label for `add_edge` /
    `swap_edge_pattern`. None for `remove_edge` / `no_change`.

    `rationale` is the reflector's one-sentence justification.
    Sanitized via `sanitize_proposer_snapshot` before storage so a
    malicious trace content that flowed into the rationale can't
    re-inject downstream.

    `prompt_version` + `model_id` are the calibration anchors —
    same role as v1.0 M2.1's `ClassificationResult` fields. A
    suggestion produced under v1/haiku is replayable + comparable
    against a suggestion produced under v2/sonnet later.
    """

    kind: SuggestionKind
    src: str | None
    dst: str | None
    pattern: str | None
    rationale: str
    confidence: float
    prompt_version: str = field(default=LATEST)
    model_id: str = field(default="unknown")

    def to_dict(self) -> dict:
        return {
            "kind": self.kind,
            "src": self.src,
            "dst": self.dst,
            "pattern": self.pattern,
            "rationale": self.rationale,
            "confidence": self.confidence,
            "prompt_version": self.prompt_version,
            "model_id": self.model_id,
        }


def _default_client() -> "LLMCaller":
    """Construct the production reflector client. Lazy import so test
    runs that always inject a fake never need credentials."""
    from liquid_org.composition.llm import AnthropicCaller

    return AnthropicCaller(model=DEFAULT_REFLECTOR_MODEL)


def _no_change(
    *,
    reason: str,
    prompt_version: str,
    model_id: str,
) -> TopologySuggestion:
    """Shorthand for the conservative-fail return shape. Centralizing
    here means every fail-path constructs an identical-shape
    suggestion — easier to assert in tests + analyze in production."""
    return TopologySuggestion(
        kind="no_change",
        src=None,
        dst=None,
        pattern=None,
        rationale=reason,
        confidence=0.0,
        prompt_version=prompt_version,
        model_id=model_id,
    )


def _format_topology(topology: SeedTopology) -> str:
    """Render the topology's slots + edges as a compact block the
    reflector reads. Slot labels are listed so the LLM's `src` / `dst`
    values are grounded; edges are listed so the LLM can see what
    already exists vs what's missing."""
    slot_lines = [
        f"  - {slot.label}  (role_hint: {slot.role_hint})"
        for slot in topology.slots
    ]
    if topology.edges:
        edge_lines = [
            f"  - {e.src} -> {e.dst}  (pattern: {e.pattern})"
            for e in topology.edges
        ]
    else:
        edge_lines = ["  (no edges)"]
    return (
        f"topology_name: {topology.name}\n"
        "slots:\n" + "\n".join(slot_lines) + "\n"
        "edges:\n" + "\n".join(edge_lines)
    )


def _format_trace(messages: list[dict]) -> str:
    """Render trace messages as a compact block. Each content snippet
    is sanitized + capped before assembly so a single runaway LLM
    output can't blow the prompt budget or inject a fence escape."""
    if not messages:
        return "(empty trace)"
    blocks: list[str] = []
    total_bytes = 0
    for i, msg in enumerate(messages):
        talent_id = str(msg.get("talent_id", "?"))
        node_label = str(msg.get("node_label", "?"))
        raw_content = str(msg.get("content", ""))
        clean_content = sanitize_proposer_snapshot(
            raw_content, max_bytes=_PER_MESSAGE_CAP_BYTES
        )
        block = (
            f"[{i}] node={node_label} talent={talent_id}\n"
            f"{clean_content}"
        )
        block_bytes = len(block.encode("utf-8"))
        if total_bytes + block_bytes > _TRACE_CAP_BYTES:
            blocks.append(
                f"[... trace truncated after {i} messages "
                f"to stay under {_TRACE_CAP_BYTES} bytes ...]"
            )
            break
        blocks.append(block)
        total_bytes += block_bytes
    return "\n\n".join(blocks)


# Match the first balanced { ... } block in a string. Tolerates
# leading prose + fences even though the prompt forbids them — the
# LLM occasionally adds an apology line or wraps in ```json.
_JSON_BLOCK_RE = re.compile(r"\{.*\}", re.DOTALL)


def _parse_suggestion(
    text: str,
    *,
    valid_labels: frozenset[str],
    prompt_version: str,
    model_id: str,
) -> TopologySuggestion:
    """Parse the LLM JSON response into a `TopologySuggestion`.

    Conservative-fail: any failure (no JSON, wrong shape, unknown
    kind, src/dst referencing labels NOT in `valid_labels`, pattern
    not in `_VALID_EDGE_PATTERNS`) returns a `no_change` suggestion
    with a descriptive rationale.
    """
    if not text or not text.strip():
        return _no_change(
            reason="reflector returned empty response",
            prompt_version=prompt_version,
            model_id=model_id,
        )
    match = _JSON_BLOCK_RE.search(text)
    if match is None:
        return _no_change(
            reason="reflector response had no JSON block",
            prompt_version=prompt_version,
            model_id=model_id,
        )
    try:
        obj = json.loads(match.group(0))
    except json.JSONDecodeError:
        return _no_change(
            reason="reflector response was not valid JSON",
            prompt_version=prompt_version,
            model_id=model_id,
        )
    if not isinstance(obj, dict):
        return _no_change(
            reason="reflector JSON was not an object",
            prompt_version=prompt_version,
            model_id=model_id,
        )

    kind = obj.get("kind")
    if kind not in _VALID_KINDS:
        return _no_change(
            reason=f"unknown suggestion kind {kind!r}",
            prompt_version=prompt_version,
            model_id=model_id,
        )

    src_raw = obj.get("src")
    dst_raw = obj.get("dst")
    pattern_raw = obj.get("pattern")
    rationale_raw = obj.get("rationale", "")
    confidence_raw = obj.get("confidence")

    # Coerce confidence to [0, 1].
    try:
        confidence = float(confidence_raw)
    except (TypeError, ValueError):
        confidence = 0.0
    confidence = max(0.0, min(1.0, confidence))

    # Sanitize rationale — the reflector is an LLM whose output reaches
    # future LLM consumers via the candidate catalog.
    clean_rationale = sanitize_proposer_snapshot(
        str(rationale_raw), max_bytes=2_000
    )

    if kind == "no_change":
        # LLM itself chose no-op; honor it but normalize the fields.
        return TopologySuggestion(
            kind="no_change",
            src=None,
            dst=None,
            pattern=None,
            rationale=clean_rationale or "reflector chose no_change",
            confidence=confidence,
            prompt_version=prompt_version,
            model_id=model_id,
        )

    # Drift guard: src + dst must be real slot labels.
    src = src_raw if isinstance(src_raw, str) else None
    dst = dst_raw if isinstance(dst_raw, str) else None
    if src is None or dst is None:
        return _no_change(
            reason=(
                f"suggestion kind {kind!r} missing src or dst"
            ),
            prompt_version=prompt_version,
            model_id=model_id,
        )
    if src not in valid_labels or dst not in valid_labels:
        return _no_change(
            reason=(
                f"suggestion referenced invented slot labels "
                f"src={src!r} dst={dst!r}"
            ),
            prompt_version=prompt_version,
            model_id=model_id,
        )

    # Pattern validation. `remove_edge` doesn't need one.
    pattern: str | None
    if kind == "remove_edge":
        pattern = None
    else:
        if not isinstance(pattern_raw, str):
            return _no_change(
                reason=(
                    f"suggestion kind {kind!r} missing pattern"
                ),
                prompt_version=prompt_version,
                model_id=model_id,
            )
        if pattern_raw not in _VALID_EDGE_PATTERNS:
            return _no_change(
                reason=(
                    f"suggestion pattern {pattern_raw!r} is not in "
                    f"the valid set {_VALID_EDGE_PATTERNS}"
                ),
                prompt_version=prompt_version,
                model_id=model_id,
            )
        pattern = pattern_raw

    return TopologySuggestion(
        kind=kind,  # type: ignore[arg-type]
        src=src,
        dst=dst,
        pattern=pattern,
        rationale=clean_rationale,
        confidence=confidence,
        prompt_version=prompt_version,
        model_id=model_id,
    )


def reflect(
    task_description: str,
    topology: SeedTopology,
    trace_messages: list[dict],
    outcome_decision: bool,
    *,
    client: "LLMCaller | None" = None,
    prompt_version: str = LATEST,
    max_tokens: int = 600,
    temperature: float = 0.0,
) -> TopologySuggestion:
    """Read a finished run and propose ONE structural topology edit.

    Conservative-fail discipline (v0.9 + v1.0 M2.1 precedent):
      - Empty `trace_messages` → no_change.
      - LLM call raises → no_change.
      - Parse failure → no_change.
      - LLM chose no_change → no_change.
      - LLM proposed src/dst not in the input topology → no_change.
      - LLM proposed pattern not in `_VALID_EDGE_PATTERNS` → no_change.

    `trace_messages` is the `messages` list from `OrgState`: each
    dict has `talent_id`, `node_label`, `content`. Content snippets
    are sanitized via `sanitize_proposer_snapshot` (v0.9.1
    precedent — trace content may carry prompt-injection payloads
    from previous LLM outputs).
    """
    model_id_default = "unknown"
    if client is None:
        client = _default_client()
    model_id = str(getattr(client, "model", model_id_default))

    if not trace_messages:
        return _no_change(
            reason="empty trace; nothing to reflect on",
            prompt_version=prompt_version,
            model_id=model_id,
        )

    valid_labels = frozenset(s.label for s in topology.slots)

    safe_task = sanitize_proposer_snapshot(
        task_description, max_bytes=_TASK_CAP_BYTES
    )
    topology_block = _format_topology(topology)
    trace_block = _format_trace(trace_messages)
    outcome_str = "decision=True (passed)" if outcome_decision else "decision=False (failed)"

    prompt = get_prompt(prompt_version).format(
        task_description=safe_task,
        topology_shape=topology_block,
        trace=trace_block,
        outcome=outcome_str,
    )

    try:
        response = client(
            prompt, max_tokens=max_tokens, temperature=temperature
        )
    except Exception:
        return _no_change(
            reason="reflector LLM call raised",
            prompt_version=prompt_version,
            model_id=model_id,
        )

    return _parse_suggestion(
        response,
        valid_labels=valid_labels,
        prompt_version=prompt_version,
        model_id=model_id,
    )


__all__ = [
    "DEFAULT_REFLECTOR_MODEL",
    "TopologySuggestion",
    "reflect",
]
