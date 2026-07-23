"""v1.1 M1 — mutation operators for organization graphs.

The v0.9 Thompson bandit converged on a tiny set of compositions (3
unique signature cells, 2 of 7 talents unused, `superseded_by` field
never fires). The bandit is exploiting a local minimum: it can only
pick from compositions that already exist in `org_graphs`.

This module gives the bandit something to EXPLORE over. Given a
parent `(SeedTopology, members)` pair (typically a Thompson winner),
`propose_mutants(...)` returns 1-N alternative org shapes that the
orchestrator can compose + evaluate via the existing gate stack.
Outcomes feed back to Thompson; winning mutations propagate via the
parent_graph_id lineage; the dead-code `superseded_by` field finally
gets a job (mutant beats parent → parent superseded).

# Mutation operators

Five operators, each cheap + locally-scoped:

  1. `talent_swap` — replace one slot's talent with another that
     shares the role_hint compatibility. Activates the unused
     `t-diff-summarizer` / `t-regression-checker` talents.

  2. `slot_insert` — add a new slot between two existing nodes
     in the edge graph. Lengthens the chain; gives a new talent
     a job in an established topology.

  3. `slot_drop` — remove a non-load-bearing slot (one whose
     out-edges are not the topology's only path forward).
     Shrinks the chain; tests whether a simpler composition wins.

  4. `edge_pattern_flip` — change ONE edge's communication
     pattern (handoff / broadcast / debate / feedback). Tests
     whether the same talents in the same slots, communicating
     differently, do better.

  5. `topology_transplant` — keep parent's talent assignments
     where possible, but reshape the edges to match a different
     seed topology (e.g. recast a LINEAR proposer pipeline as
     HUB_AND_SPOKE). Big-jump mutation.

# Safety invariants

Each operator returns None when the mutation would produce a
structurally invalid graph (orphaned node, no inbound edge to a
non-root slot, talent_id not in pool, etc.). Random walk skips
those silently; the orchestrator only sees valid alternatives.

# Provenance

`MutationResult.mutation_op` is the operator name; `op_params` is
the JSON-serializable kwargs. Both flow through to `raw_outcome.
extra_metadata` so downstream analysis can answer "which mutation
shapes produced the best outcomes."
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Any

from liquid_org.orgs.seeds import (
    DEBATE,
    HUB_AND_SPOKE,
    LINEAR,
    SEED_TOPOLOGIES,
    SeedEdge,
    SeedSlot,
    SeedTopology,
)
from liquid_org.talents.seeds import TalentSeed


# Edge patterns the runtime compiler understands. New patterns must
# also be supported by `liquid_org/runtime/compiler.py` (and likely
# the langgraph_adapter); adding here without the runtime support
# would produce a graph that compiles but fails at run time.
_VALID_EDGE_PATTERNS: tuple[str, ...] = (
    "handoff",
    "broadcast",
    "debate",
    "feedback",
)


@dataclass(frozen=True, kw_only=True)
class MutationResult:
    """One proposed org-graph mutation.

    `topology` and `members` are drop-in replacements for the
    `_pick_seed_topology(...)` + `_assign_members(...)` pair the
    orchestrator already calls. Plugging a MutationResult into
    `compile_org(...)` produces a runnable mutant.

    `mutation_op` is the operator name (used as a Thompson-bandit
    "arm" for per-mutation-class outcomes) and `op_params` is the
    JSON-serializable kwargs the operator was called with — both
    flow into `raw_outcome.extra_metadata` so per-mutation lift
    analysis is queryable.
    """

    topology: SeedTopology
    members: dict[str, TalentSeed]
    mutation_op: str
    op_params: dict[str, Any] = field(default_factory=dict)


# ===========================================================================
# Helpers
# ===========================================================================


def _talents_with_role(
    pool: list[TalentSeed], role_hint: str
) -> list[TalentSeed]:
    """Talents in `pool` whose id ends with the role_hint suffix
    (e.g. `code-reader` matches `t-code-reader`). The seed topology
    layer uses bare role_hints; the talent pool uses `t-` prefixed
    ids — this helper bridges them, mirroring orchestrator
    `_assign_members`'s convention.
    """
    return [
        t for t in pool
        if t["id"].removeprefix("t-") == role_hint
    ]


def _talent_by_id(
    pool: list[TalentSeed], talent_id: str
) -> TalentSeed | None:
    for t in pool:
        if t["id"] == talent_id:
            return t
    return None


def _label_in_topology(topology: SeedTopology, label: str) -> bool:
    return any(s.label == label for s in topology.slots)


def _edges_touching_label(
    topology: SeedTopology, label: str
) -> tuple[list[SeedEdge], list[SeedEdge]]:
    """Return (in_edges, out_edges) for a slot label."""
    in_edges = [e for e in topology.edges if e.dst == label]
    out_edges = [e for e in topology.edges if e.src == label]
    return in_edges, out_edges


# ===========================================================================
# Mutation operators
# ===========================================================================


def talent_swap(
    parent_topology: SeedTopology,
    parent_members: dict[str, TalentSeed],
    pool: list[TalentSeed],
    *,
    slot_label: str,
    new_talent_id: str,
) -> MutationResult | None:
    """Replace `slot_label`'s talent with `new_talent_id`.

    The new talent must exist in the pool. The slot's role_hint is
    relaxed — `talent_swap` is the mechanism for testing whether a
    different talent does better in the same structural role
    (e.g. swap `t-lint-auditor` for `t-regression-checker` in the
    `auditor` slot, even though strict role_hint doesn't match).

    Returns None when the slot doesn't exist or the talent isn't
    in the pool — random-walk callers skip those silently.
    """
    if not _label_in_topology(parent_topology, slot_label):
        return None
    new_talent = _talent_by_id(pool, new_talent_id)
    if new_talent is None:
        return None
    if parent_members.get(slot_label, {}).get("id") == new_talent_id:
        # No-op swap: same talent already in the slot.
        return None
    new_members = dict(parent_members)
    new_members[slot_label] = new_talent
    return MutationResult(
        topology=parent_topology,
        members=new_members,
        mutation_op="talent_swap",
        op_params={"slot_label": slot_label, "new_talent_id": new_talent_id},
    )


def slot_insert(
    parent_topology: SeedTopology,
    parent_members: dict[str, TalentSeed],
    pool: list[TalentSeed],
    *,
    new_label: str,
    new_talent_id: str,
    after_label: str,
    edge_pattern: str = "handoff",
) -> MutationResult | None:
    """Insert a new slot named `new_label` (filled by `new_talent_id`)
    immediately AFTER `after_label` in the topology.

    The new slot inherits all of `after_label`'s out-edges; a new
    `after_label -> new_label` edge with `edge_pattern` connects them.
    This preserves the existing graph's downstream connectivity while
    adding a checkpoint stage — typical use is inserting
    `t-diff-summarizer` between proposer and runner so the runner
    sees a summarized diff instead of the raw output.
    """
    if not _label_in_topology(parent_topology, after_label):
        return None
    new_talent = _talent_by_id(pool, new_talent_id)
    if new_talent is None:
        return None
    if _label_in_topology(parent_topology, new_label):
        # Label collision.
        return None
    if edge_pattern not in _VALID_EDGE_PATTERNS:
        return None
    # Role hint is taken from the talent's id suffix; the convention
    # in seeds.py is `t-<role-hint>`.
    new_role_hint = new_talent["id"].removeprefix("t-")
    new_slot = SeedSlot(label=new_label, role_hint=new_role_hint)
    # Rebuild edges: any edge whose src was `after_label` now goes
    # through the new slot first.
    rebuilt: list[SeedEdge] = []
    for edge in parent_topology.edges:
        if edge.src == after_label and edge.dst != after_label:
            # after_label -> X becomes after_label -> new -> X
            rebuilt.append(
                SeedEdge(src=new_label, dst=edge.dst, pattern=edge.pattern)
            )
        else:
            rebuilt.append(edge)
    # Connect after_label -> new_label.
    rebuilt.append(
        SeedEdge(src=after_label, dst=new_label, pattern=edge_pattern)
    )
    new_topology = SeedTopology(
        name=f"{parent_topology.name}+ins:{new_label}",
        description=(
            f"{parent_topology.description} "
            f"+ inserted {new_label} after {after_label}"
        ),
        slots=parent_topology.slots + (new_slot,),
        edges=tuple(rebuilt),
    )
    new_members = dict(parent_members)
    new_members[new_label] = new_talent
    return MutationResult(
        topology=new_topology,
        members=new_members,
        mutation_op="slot_insert",
        op_params={
            "new_label": new_label,
            "new_talent_id": new_talent_id,
            "after_label": after_label,
            "edge_pattern": edge_pattern,
        },
    )


def slot_drop(
    parent_topology: SeedTopology,
    parent_members: dict[str, TalentSeed],
    pool: list[TalentSeed],
    *,
    slot_label: str,
) -> MutationResult | None:
    """Remove `slot_label` from the topology.

    Safety: refuses to drop a slot that has IN-edges from multiple
    different sources OR is the only sink for an upstream node
    (would orphan it). The `pool` arg is unused but kept in the
    operator signature so all mutators share the same call shape
    — uniformity matters for `propose_mutants`'s random dispatch.
    """
    del pool  # unused; signature uniformity only
    if not _label_in_topology(parent_topology, slot_label):
        return None
    in_edges, out_edges = _edges_touching_label(parent_topology, slot_label)
    # Don't drop the only path forward from an upstream node.
    for in_edge in in_edges:
        upstream_outs = [
            e for e in parent_topology.edges
            if e.src == in_edge.src and e.dst != slot_label
        ]
        if not upstream_outs:
            return None  # upstream would have no other out-edge
    # Don't drop a slot whose dropping would leave any downstream
    # orphaned (no other in-edge).
    for out_edge in out_edges:
        downstream_ins = [
            e for e in parent_topology.edges
            if e.dst == out_edge.dst and e.src != slot_label
        ]
        if not downstream_ins and out_edge.dst != slot_label:
            return None
    new_slots = tuple(s for s in parent_topology.slots if s.label != slot_label)
    new_edges = tuple(
        e for e in parent_topology.edges
        if e.src != slot_label and e.dst != slot_label
    )
    new_topology = SeedTopology(
        name=f"{parent_topology.name}-drop:{slot_label}",
        description=(
            f"{parent_topology.description} - dropped {slot_label}"
        ),
        slots=new_slots,
        edges=new_edges,
    )
    new_members = {k: v for k, v in parent_members.items() if k != slot_label}
    return MutationResult(
        topology=new_topology,
        members=new_members,
        mutation_op="slot_drop",
        op_params={"slot_label": slot_label},
    )


def edge_pattern_flip(
    parent_topology: SeedTopology,
    parent_members: dict[str, TalentSeed],
    pool: list[TalentSeed],
    *,
    src: str,
    dst: str,
    new_pattern: str,
) -> MutationResult | None:
    """Change ONE edge's communication pattern. Same talents, same
    slots, different protocol. Tests whether the talents work better
    with debate-shaped or broadcast-shaped communication vs the
    default handoff.
    """
    del pool  # unused; signature uniformity
    if new_pattern not in _VALID_EDGE_PATTERNS:
        return None
    new_edges = []
    found = False
    for edge in parent_topology.edges:
        if edge.src == src and edge.dst == dst:
            if edge.pattern == new_pattern:
                # No-op flip.
                return None
            new_edges.append(SeedEdge(src=src, dst=dst, pattern=new_pattern))
            found = True
        else:
            new_edges.append(edge)
    if not found:
        return None
    new_topology = SeedTopology(
        name=f"{parent_topology.name}~edge:{src}->{dst}={new_pattern}",
        description=(
            f"{parent_topology.description} "
            f"~ {src}->{dst} flipped to {new_pattern}"
        ),
        slots=parent_topology.slots,
        edges=tuple(new_edges),
    )
    return MutationResult(
        topology=new_topology,
        members=parent_members,
        mutation_op="edge_pattern_flip",
        op_params={"src": src, "dst": dst, "new_pattern": new_pattern},
    )


def topology_transplant(
    parent_topology: SeedTopology,
    parent_members: dict[str, TalentSeed],
    pool: list[TalentSeed],
    *,
    target_topology_name: str,
) -> MutationResult | None:
    """Big-jump mutation: keep parent's talent assignments where
    possible, but reshape edges to match a different seed topology.

    The target topology's slots are filled with parent's members
    if the role_hint matches; otherwise pulled fresh from the pool
    (or returns None if the pool has no talent for that role).
    Used to test "would this task succeed better as HUB instead of
    LINEAR?" without restarting from scratch.
    """
    targets = [t for t in SEED_TOPOLOGIES if t.name == target_topology_name]
    if not targets:
        return None
    target = targets[0]
    if target.name == parent_topology.name:
        return None  # no-op
    # Build members for the target's slots — prefer parent's assignment
    # if the role_hint matches, else fall back to pool.
    new_members: dict[str, TalentSeed] = {}
    for slot in target.slots:
        # Look up the parent's member for the same role_hint
        parent_match = None
        for plabel, pmember in parent_members.items():
            parent_slot = next(
                (s for s in parent_topology.slots if s.label == plabel), None
            )
            if parent_slot and parent_slot.role_hint == slot.role_hint:
                parent_match = pmember
                break
        if parent_match is not None:
            new_members[slot.label] = parent_match
        else:
            # Pool fallback.
            candidates = _talents_with_role(pool, slot.role_hint)
            if not candidates:
                return None  # pool has no talent for this slot
            new_members[slot.label] = candidates[0]
    return MutationResult(
        topology=target,
        members=new_members,
        mutation_op="topology_transplant",
        op_params={"target_topology_name": target_topology_name},
    )


# ===========================================================================
# Random-mutation dispatcher
# ===========================================================================


def propose_mutants(
    parent_topology: SeedTopology,
    parent_members: dict[str, TalentSeed],
    pool: list[TalentSeed],
    *,
    n: int = 2,
    rng: random.Random | None = None,
    max_attempts: int = 20,
) -> list[MutationResult]:
    """Return up to `n` valid mutants of (parent_topology,
    parent_members) via random operator + random arg selection.

    `max_attempts` caps total tries — a mutation can return None
    (invalid combination) and we re-roll. If we exhaust attempts
    before reaching `n` valid mutants, we return what we have.

    `rng` is injectable for deterministic tests; production
    callers leave it None (uses module-level Random()).
    """
    sampler = rng if rng is not None else random.Random()
    out: list[MutationResult] = []
    attempts = 0
    while len(out) < n and attempts < max_attempts:
        attempts += 1
        op = sampler.choice([
            talent_swap, slot_insert, slot_drop,
            edge_pattern_flip, topology_transplant,
        ])
        kwargs = _sample_kwargs(
            op, parent_topology, parent_members, pool, sampler,
        )
        if kwargs is None:
            continue
        result = op(parent_topology, parent_members, pool, **kwargs)
        if result is None:
            continue
        out.append(result)
    return out


def _sample_kwargs(
    op,
    parent_topology: SeedTopology,
    parent_members: dict[str, TalentSeed],
    pool: list[TalentSeed],
    sampler: random.Random,
) -> dict[str, Any] | None:
    """Pick random valid kwargs for `op`. Returns None when the op
    has no admissible kwargs given the parent state (e.g. swap when
    the pool only has one talent, drop when the topology has 1
    slot)."""
    labels = [s.label for s in parent_topology.slots]
    if not labels:
        return None
    if op is talent_swap:
        slot_label = sampler.choice(labels)
        other_talents = [t for t in pool if t["id"] != parent_members.get(slot_label, {}).get("id")]
        if not other_talents:
            return None
        return {
            "slot_label": slot_label,
            "new_talent_id": sampler.choice(other_talents)["id"],
        }
    if op is slot_insert:
        if not pool:
            # No talent to insert. Mirror the other ops' empty-admissible-
            # set contract (talent_swap/slot_drop return None) so the
            # dispatcher re-rolls instead of crashing on sampler.choice([]).
            return None
        new_label = f"mut_{sampler.randrange(10_000)}"
        return {
            "new_label": new_label,
            "new_talent_id": sampler.choice(pool)["id"],
            "after_label": sampler.choice(labels),
            "edge_pattern": sampler.choice(_VALID_EDGE_PATTERNS),
        }
    if op is slot_drop:
        if len(labels) < 2:
            return None
        return {"slot_label": sampler.choice(labels)}
    if op is edge_pattern_flip:
        if not parent_topology.edges:
            return None
        edge = sampler.choice(parent_topology.edges)
        other_patterns = [p for p in _VALID_EDGE_PATTERNS if p != edge.pattern]
        return {
            "src": edge.src,
            "dst": edge.dst,
            "new_pattern": sampler.choice(other_patterns),
        }
    if op is topology_transplant:
        targets = [
            t.name for t in SEED_TOPOLOGIES
            if t.name != parent_topology.name
        ]
        if not targets:
            return None
        return {"target_topology_name": sampler.choice(targets)}
    return None


__all__ = [
    "DEBATE",
    "HUB_AND_SPOKE",
    "LINEAR",
    "MutationResult",
    "edge_pattern_flip",
    "propose_mutants",
    "slot_drop",
    "slot_insert",
    "talent_swap",
    "topology_transplant",
]
