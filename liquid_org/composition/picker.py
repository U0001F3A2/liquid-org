"""v1.2-m2 — LLM-as-template-picker.

Replaces the hand-curated 1:1 task→template mapping that lived in
`scripts/v1_2_ablation_demo.py::CURATED_MAPPINGS` with an LLM call
that takes (task_description, template_catalog) and returns a
ranked list of `PickerDecision`s. The bandit + judge stack grade
the picks downstream — over time the picker can be re-calibrated on
what actually wins, not on hand-curation that overfits to ballot
preferences.

# Why this exists

User pushback after the v1.2-m1.5/m1.7 hand-tuned hints
(`~/.claude/projects/.../memory/dont-overfit-templates-to-ballots.md`):
patching individual hints to match individual ballot picks is
N=1 curve-fitting that doesn't generalize. The picker GENERALIZES
from the catalog of hand-curated examples rather than serving them
1:1.

# Design

- Mirrors `liquid_org.tasks.v1.quality_classifier` shape:
  - Versioned prompt (picker_prompts/vN).
  - `PickerDecision` frozen+kw_only dataclass with
    `prompt_version` + `model_id` provenance (v1.0 M2.1 precedent).
  - Conservative-fail (returns empty tuple on parse error or no-fit).
  - Sanitizes the task description + the reasoning field via
    `sanitize_proposer_snapshot` (v0.9.1 security precedent — task
    descriptions can come from user input, reasoning from LLM
    output; both could carry prompt-injection payloads).
- Returns a `tuple[PickerDecision, ...]` (ordered by descending
  confidence; may be empty). Tuple not list so callers can't mutate.

# What this module does NOT do

- It does NOT call `extract_subteam` on the picks. Callers run the
  extractor themselves; the picker is purely "which (template,
  task_type)." This separation lets the bandit + mutator pipeline
  upstream of `extract_subteam` use picker outputs without
  re-implementing.
- It does NOT touch the orchestrator. v1.2-m2 wiring into
  `_fetch_candidates` is gated behind `LIQUID_V1_2_EXTRACTOR_ENABLED`
  (default OFF) and is a separate landing.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from liquid_org.composition.picker_prompts import LATEST, get_prompt
from liquid_org.orgs.companies import CompanyTemplate
from liquid_org.security import sanitize_proposer_snapshot

if TYPE_CHECKING:
    from liquid_org.composition.llm import LLMCaller

DEFAULT_PICKER_MODEL = "claude-haiku-4-5-20251001"


@dataclass(frozen=True, kw_only=True)
class PickerDecision:
    """One ranked pick: (template_name, task_type) + provenance.

    `template_name` and `task_type` MUST reference a real
    `CompanyTemplate.name` + one of its `extraction_hints.task_type`
    values; the parser drops invented values silently rather than
    surface a None-extraction surprise to the caller.

    `confidence` is the picker's self-reported certainty in [0, 1].
    Diagnostic only — callers may threshold on it but the bandit /
    judge gate downstream judges OUTCOMES, not picker confidence.

    `reasoning` is the picker's one-sentence rationale. Sanitized
    via `sanitize_proposer_snapshot` before storage (v0.9.1
    precedent — the picker is an LLM whose output reaches future
    LLM consumers via traces).

    `prompt_version` + `model_id` are the calibration anchors —
    same role as v1.0 M2.1's `ClassificationResult` fields. A pick
    made under v1/haiku is replayable + comparable against a pick
    made under v2/sonnet later.
    """

    template_name: str
    task_type: str
    confidence: float
    reasoning: str
    prompt_version: str = field(default=LATEST)
    model_id: str = field(default="unknown")

    def to_dict(self) -> dict:
        return {
            "template_name": self.template_name,
            "task_type": self.task_type,
            "confidence": self.confidence,
            "reasoning": self.reasoning,
            "prompt_version": self.prompt_version,
            "model_id": self.model_id,
        }


def _default_client() -> "LLMCaller":
    """Construct the production picker client. Lazy import so test
    runs that always inject a fake never need credentials."""
    from liquid_org.composition.llm import AnthropicCaller

    return AnthropicCaller(model=DEFAULT_PICKER_MODEL)


def _format_catalog(templates: list[CompanyTemplate]) -> str:
    """Compact catalog the picker reads. One entry per template +
    one bullet per extraction_hint. Includes per-hint role count
    + pattern names so the picker has SHAPE signal, not just names.
    """
    if not templates:
        return "(catalog empty)"
    blocks: list[str] = []
    for tmpl in templates:
        if not tmpl.extraction_hints:
            continue
        hint_lines: list[str] = []
        for hint in tmpl.extraction_hints:
            hint_lines.append(
                f"  - task_type: {hint.task_type}\n"
                f"    roles ({len(hint.role_labels)}): "
                f"{', '.join(hint.role_labels)}\n"
                f"    patterns: {', '.join(hint.pattern_names)}"
            )
        blocks.append(
            f"template: {tmpl.name}  (industry: {tmpl.industry})\n"
            f"  why_interesting: {tmpl.why_interesting}\n"
            + "\n".join(hint_lines)
        )
    return "\n\n".join(blocks)


def _valid_pick_keys(templates: list[CompanyTemplate]) -> set[tuple[str, str]]:
    """Set of (template_name, task_type) pairs the picker is allowed
    to return. Used to drop hallucinated picks (the LLM occasionally
    invents plausible task_types that don't exist in the catalog —
    those would silently make `extract_subteam` return None, which
    burns a candidate slot)."""
    valid: set[tuple[str, str]] = set()
    for tmpl in templates:
        for hint in tmpl.extraction_hints:
            valid.add((tmpl.name, hint.task_type))
    return valid


# Match the first balanced { ... } block in a string. Tolerates
# leading prose + fences even though the prompt forbids them — the
# LLM occasionally adds an apology line or wraps in ```json.
_JSON_BLOCK_RE = re.compile(r"\{.*\}", re.DOTALL)


def _parse_picks(
    text: str,
    *,
    valid_keys: set[tuple[str, str]],
    prompt_version: str,
    model_id: str,
    top_k: int,
) -> tuple[PickerDecision, ...]:
    """Parse the LLM JSON response into a tuple of `PickerDecision`s.

    Conservative-fail: any failure (no JSON, wrong shape, no valid
    picks, all picks reference invalid keys) returns an EMPTY tuple.
    The caller treats empty as "no template fit; fall through to
    bandit / seed-topology path" — same semantics as
    `extract_subteam` returning None.

    Picks referencing (template, task_type) NOT in `valid_keys` are
    dropped silently per-pick (the picker may produce 3 valid picks
    + 1 hallucinated one; we keep the valid 3).
    """
    if not text or not text.strip():
        return ()
    match = _JSON_BLOCK_RE.search(text)
    if match is None:
        return ()
    try:
        obj = json.loads(match.group(0))
    except json.JSONDecodeError:
        return ()
    if not isinstance(obj, dict):
        return ()
    picks_raw = obj.get("picks")
    if not isinstance(picks_raw, list):
        return ()

    decisions: list[PickerDecision] = []
    for entry in picks_raw:
        if not isinstance(entry, dict):
            continue
        tmpl_name = entry.get("template")
        task_type = entry.get("task_type")
        conf = entry.get("confidence")
        reasoning = entry.get("reasoning", "")
        if not isinstance(tmpl_name, str) or not isinstance(task_type, str):
            continue
        if (tmpl_name, task_type) not in valid_keys:
            # Hallucinated pick — silently drop.
            continue
        # Coerce confidence to a float in [0, 1].
        try:
            conf_f = float(conf)
        except (TypeError, ValueError):
            conf_f = 0.0
        conf_f = max(0.0, min(1.0, conf_f))
        # Sanitize reasoning so prompt-injected text in the picker's
        # explanation can't propagate downstream as fence-escape or
        # giant blobs.
        clean_reasoning = sanitize_proposer_snapshot(
            str(reasoning), max_bytes=2_000
        )
        decisions.append(
            PickerDecision(
                template_name=tmpl_name,
                task_type=task_type,
                confidence=conf_f,
                reasoning=clean_reasoning,
                prompt_version=prompt_version,
                model_id=model_id,
            )
        )

    # Sort by descending confidence (the prompt asks for this but
    # the LLM doesn't always honor it). Stable sort preserves the
    # picker's original ordering for ties — useful for trace
    # determinism + bandit reproducibility.
    decisions.sort(key=lambda d: -d.confidence)
    return tuple(decisions[:top_k])


def pick_templates(
    task_description: str,
    templates: list[CompanyTemplate],
    *,
    client: "LLMCaller | None" = None,
    top_k: int = 3,
    prompt_version: str = LATEST,
    max_tokens: int = 800,
    temperature: float = 0.0,
) -> tuple[PickerDecision, ...]:
    """Return up to `top_k` `PickerDecision`s ranked by confidence.

    Conservative-fail discipline (v0.9 + v1.0 M2.1 precedent):
      - Empty `templates` → return ().
      - LLM call raises → return ().
      - Parse failure → return ().
      - All returned picks reference invalid (template, task_type) → ().

    The caller treats empty as "no template fit; fall through to
    bandit / seed-topology composition path."

    `task_description` is sanitized via `sanitize_proposer_snapshot`
    before prompt assembly — the v1.0 M2.1 + v0.9.1 precedent that
    user-supplied text can carry prompt-injection payloads. Cap at
    8KB so a 1MB task description can't blow up the prompt budget.
    """
    if not templates:
        return ()
    if top_k < 1:
        return ()
    valid_keys = _valid_pick_keys(templates)
    if not valid_keys:
        # Catalog has templates but zero extraction_hints to pick
        # from — refuse rather than call the LLM for nothing.
        return ()

    if client is None:
        client = _default_client()
    model_id = getattr(client, "model", "unknown")

    catalog = _format_catalog(templates)
    safe_task = sanitize_proposer_snapshot(task_description, max_bytes=8_000)
    prompt = get_prompt(prompt_version).format(
        task_description=safe_task, catalog=catalog, top_k=top_k
    )
    try:
        response = client(
            prompt, max_tokens=max_tokens, temperature=temperature
        )
    except Exception:
        # Conservative-fail: any LLM error → no picks. Caller falls
        # through to the bandit / seed-topology path.
        return ()
    return _parse_picks(
        response,
        valid_keys=valid_keys,
        prompt_version=prompt_version,
        model_id=str(model_id),
        top_k=top_k,
    )


__all__ = [
    "DEFAULT_PICKER_MODEL",
    "PickerDecision",
    "pick_templates",
]
