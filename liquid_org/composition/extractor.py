"""v1.2 — Sub-team extraction from CompanyTemplate.

Pure function: given a `CompanyTemplate` and either a `task_type`
(matched against the template's `extraction_hints`) or an explicit
`role_labels` filter, produce a runnable `ExtractionResult` holding
the SeedTopology + members + full provenance for the bandit.

Why pure (no LLM call): the composition layer already has a Thompson
bandit + mutator that introduce non-determinism. The extractor is
the DETERMINISTIC mapping from "this template + this task type →
this team." A future LLM-as-template-picker (v1.2-m2) sits ABOVE
this extractor and decides which template + which hint to use — but
the extraction itself is mechanical.

Conservative-fail discipline (v0.9, v1.0 M2.1 precedent): when the
pool can't satisfy a role's `talent_id_hint`, the extractor returns
None instead of raising. Callers (matcher / orchestrator) treat None
as "this template doesn't fit; fall through to the next composition
path."

# Changes from v1.2-m1 (v1.2-m1.1 fix bundle, post-adv-review)

- Returns an `ExtractionResult` dataclass (not a bare tuple) so
  template_name + version + task_type + role_labels + pattern_names
  flow as STRUCTURED provenance into `raw_outcome.extra_metadata`
  alongside v1.1's `mutation_op`/`op_params`. Fixes the "smuggled
  in topology.name string" finding from 4 of 5 adversarial reviews.
- `SeedSlot.role_hint` now uses the resolved talent's id-suffix (so
  `_assign_members` reuse + `topology_transplant` work) instead of
  the role label. Slot.label still carries the company-template
  role label for traceability.
- `name_hint` parameter is constrained to a `Literal` enum (was:
  freeform string). Prevents the Thompson bandit from accruing
  unbounded fresh arms via diversity-counter Goodhart.
- Edge dedup key changed from `(src, dst, pattern)` to `(src, dst)`.
  Two patterns declaring the same (src, dst) with DIFFERENT
  patterns now return None (template authoring error).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from liquid_org.orgs.companies import (
    CommunicationPattern,
    CompanyTemplate,
    ExtractionHint,
)
from liquid_org.orgs.seeds import SeedEdge, SeedSlot, SeedTopology
from liquid_org.talents.seeds import TalentSeed

NameHint = Literal["custom", "exploration", "ablation"]


@dataclass(frozen=True, kw_only=True)
class ExtractionResult:
    """One successful sub-team extraction.

    Mirrors the shape of `MutationResult` (`liquid_org/composition/
    mutator.py`) so the orchestrator can route both kinds of
    provenance into `raw_outcome.extra_metadata` uniformly.

    `task_type` is None when the caller used role_labels mode.
    `role_labels` and `pattern_names` are always populated (in
    task_type mode they're copied from the matched ExtractionHint).
    """

    topology: SeedTopology
    members: dict[str, TalentSeed]
    template_name: str
    template_version: int
    task_type: str | None
    role_labels: tuple[str, ...]
    pattern_names: tuple[str, ...]


def _find_hint(
    template: CompanyTemplate, task_type: str
) -> ExtractionHint | None:
    for hint in template.extraction_hints:
        if hint.task_type == task_type:
            return hint
    return None


def _find_pattern(
    template: CompanyTemplate, name: str
) -> CommunicationPattern | None:
    for pattern in template.communication_patterns:
        if pattern.name == name:
            return pattern
    return None


def _resolve_role_to_talent(
    template: CompanyTemplate,
    role_label: str,
    pool: list[TalentSeed],
) -> TalentSeed | None:
    role = template.role(role_label)
    if role is None:
        return None
    for talent in pool:
        if talent["id"] == role.talent_id_hint:
            return talent
    return None


def extract_subteam(
    template: CompanyTemplate,
    *,
    pool: list[TalentSeed],
    task_type: str | None = None,
    role_labels: tuple[str, ...] | None = None,
    pattern_names: tuple[str, ...] | None = None,
    name_hint: NameHint = "custom",
) -> ExtractionResult | None:
    """Extract a runnable sub-team from `template`.

    Two modes:

    1. `task_type` — look up the matching `ExtractionHint` and use
       its `role_labels` + `pattern_names`. Most common path.
       Returns None when no matching hint exists.

    2. `role_labels` (+ optional `pattern_names`) — caller specifies
       the exact role filter. `pattern_names=None` defaults to "all
       patterns in the template" (extractor still filters edges to
       only those whose endpoints survived the role filter).

    Either `task_type` OR `role_labels` must be supplied — not both,
    not neither. Returns None on either error (conservative-fail).

    `name_hint` is constrained to a Literal enum so the Thompson
    bandit can't be flooded with unbounded fresh arms via freeform
    name suffixes. Used as the topology.name suffix in role_labels
    mode; ignored in task_type mode (task_type is the suffix there).
    """
    if (task_type is None) == (role_labels is None):
        return None

    if task_type is not None:
        hint = _find_hint(template, task_type)
        if hint is None:
            return None
        resolved_role_labels = hint.role_labels
        resolved_pattern_names = hint.pattern_names
        suffix = task_type
    else:
        assert role_labels is not None
        resolved_role_labels = role_labels
        if pattern_names is None:
            # role_labels mode w/o explicit patterns: pull all template
            # patterns and let the edge-survival filter prune.
            resolved_pattern_names = tuple(
                p.name for p in template.communication_patterns
            )
        else:
            resolved_pattern_names = pattern_names
        suffix = name_hint

    # Validate roles exist in template.
    template_role_labels = set(template.role_labels())
    missing_roles = [
        lbl for lbl in resolved_role_labels if lbl not in template_role_labels
    ]
    if missing_roles:
        return None
    if not resolved_role_labels:
        return None

    # Resolve each role to a talent; bail on any miss + record the
    # resolved role_hint = talent's id suffix. This is what
    # `_assign_members` keys on, so future reuse paths
    # (`_load_reusable_graph`, `topology_transplant`) work without
    # bypass logic.
    members: dict[str, TalentSeed] = {}
    slots: list[SeedSlot] = []
    for role_label in resolved_role_labels:
        talent = _resolve_role_to_talent(template, role_label, pool)
        if talent is None:
            return None
        talent_role = talent["id"].removeprefix("t-")
        slots.append(SeedSlot(label=role_label, role_hint=talent_role))
        members[role_label] = talent

    # Resolve patterns. Bail on unknown name OR on contradictory
    # parallel edges (same (src, dst), different pattern).
    edges: list[SeedEdge] = []
    edge_by_pair: dict[tuple[str, str], str] = {}
    surviving = set(resolved_role_labels)
    for pattern_name in resolved_pattern_names:
        pattern = _find_pattern(template, pattern_name)
        if pattern is None:
            return None
        for edge in pattern.edges:
            if edge.src not in surviving or edge.dst not in surviving:
                # Edge touches a dropped role — drop silently; the
                # pattern stays valid as long as it exists in the
                # template.
                continue
            pair = (edge.src, edge.dst)
            existing_pattern = edge_by_pair.get(pair)
            if existing_pattern is None:
                edge_by_pair[pair] = edge.pattern
                edges.append(edge)
                continue
            if existing_pattern != edge.pattern:
                # Two patterns claim the same (src, dst) with
                # different shapes. That's a template authoring
                # error; we refuse rather than ship a runtime
                # graph with ambiguous edges.
                return None
            # Same (src, dst, pattern) — duplicate, drop.

    topology = SeedTopology(
        name=f"company:{template.name}:{suffix}",
        description=(
            f"Extracted from {template.name} ({template.industry}) "
            f"for {suffix}. Roles: {', '.join(resolved_role_labels)}."
        ),
        slots=tuple(slots),
        edges=tuple(edges),
    )
    return ExtractionResult(
        topology=topology,
        members=members,
        template_name=template.name,
        template_version=template.version,
        task_type=task_type,
        role_labels=tuple(resolved_role_labels),
        pattern_names=tuple(resolved_pattern_names),
    )


__all__ = ["ExtractionResult", "NameHint", "extract_subteam"]
