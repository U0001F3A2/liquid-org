"""AutoScientists import #2 — the DEAD-END REGISTRY.

A per-task-class store, keyed by a deterministic *mutation signature*,
that records mutations the system already TRIED and that already FAILED.
Three consumers read it; one producer writes it:

  - PRODUCER (recorder): when a FAILED mutant is recorded — it has a
    `parent_graph_id`, a `mutation_op` in scope, and a composite that is
    a failure (below the parent / below MIN_PARENT_COMPOSITE) — the
    recorder computes the mutation_signature and UPSERTs a dead-end row
    (`record_dead_end`). The signature is ALSO persisted into the row's
    `raw_outcome` (via the M5-A `extra_metadata` pipe) so it is queryable
    even with the registry table absent.

  - CONSUMERS (mutator / inventor / reflector via `proposal_filter`):
    before a proposed mutation is composed + evaluated, the proposal
    layer drops proposals whose signature is a KNOWN dead-end so the
    same losing mutation is not re-proposed every cycle.

  - CONSUMER (matcher / `_fetch_candidates`): a candidate row whose
    `raw_outcome.mutation_signature` is a known dead-end is dropped from
    the retrieval pool so the matcher never re-seeds a known-dead
    lineage.

# Why a SIGNATURE and not a graph id

A graph id identifies one *instance*. A dead-end is a *class* of
mutation: "applying operator X to a parent of this STRUCTURE, producing
a mutant of this STRUCTURE, fails on axis Y." Two different cycles that
re-derive the same losing edit must collide on the same key — so the key
is a hash over the (operator, parent structure, mutant structure,
failing axis) tuple, NOT over the run-specific graph id or the
human-readable topology NAME (which is not a stable structural key: a
machine-mutated topology can carry any name, and two structurally
identical topologies can carry different names).

# min_dead_count (Q5)

`load_dead_ends` defaults `min_dead_count=2`: a signature must have been
seen dead at least TWICE before it blocks re-proposal. A SINGLE failure
can be a fluke (a flaky test, a transient infra error, a noisy grader),
and permanently blocking a mutation on one bad sample is exactly the
over-culling the global working agreement warns against. Two independent
failures of the identical mutation class is the (documented, tunable)
evidence bar for "this is a real dead-end."

# FLAG GATE

The whole feature is gated by ``LIQUID_DEAD_END_REGISTRY``. With the flag
OFF (the default) NOTHING here runs on any hot path: the recorder writes
no registry rows, the matcher issues no registry query, and the proposal
filter is the identity function. Behavior is byte-identical to a build
without this module.
"""

from __future__ import annotations

import hashlib
import os
from datetime import datetime, timezone
from typing import TYPE_CHECKING

import sqlalchemy as sa

from liquid_org.feedback.dead_end_schema import dead_end_registry

if TYPE_CHECKING:
    from sqlalchemy.engine import Engine

    from liquid_org.orgs.seeds import SeedTopology


# ---------------------------------------------------------------------------
# Flag gate
# ---------------------------------------------------------------------------

DEAD_END_REGISTRY_ENV = "LIQUID_DEAD_END_REGISTRY"


def dead_end_registry_enabled() -> bool:
    """v1.5 AutoScientists-import-2: read the env flag FRESH on every call
    (mirrors the v1.5 ``LIQUID_ALLOW_*`` flags) so tests can monkeypatch
    ``os.environ`` between cases without a module reload. Default OFF —
    flag unset / empty / any value other than ``"1"`` disables the whole
    feature."""
    return os.environ.get(DEAD_END_REGISTRY_ENV, "").strip() == "1"


# ---------------------------------------------------------------------------
# Structural hashing
# ---------------------------------------------------------------------------

# Real v0.1 grader axes that compose into `composite`. `failing_axis`
# ranks over THESE — the diagnostic / additive axes (diff_lines,
# coverage_changed_lines, …) are never a "failing axis" because they
# never enter a composite. Kept in lockstep with
# `liquid_org.feedback.recorder.axes.grader_result_to_axes`.
_GRADER_AXES: tuple[str, ...] = ("ruff", "pytest", "ast")

# Field separator for canonical joins. A control char that cannot occur
# inside a topology label / role_hint / operator name, so the join is
# unambiguous (no "a|b" vs "a" + "|b" collision).
_SEP = "\x1f"


def _canonical(*parts: str) -> str:
    """sha256[:16] of the parts joined on an unambiguous separator.

    16 hex chars = 64 bits of the digest — collision-negligible for the
    registry's scale while keeping the stored key compact. Deterministic:
    same parts in the same order → same hash, on any machine, any run."""
    joined = _SEP.join(parts)
    return hashlib.sha256(joined.encode("utf-8")).hexdigest()[:16]


def topology_structural_hash(topology: "SeedTopology") -> str:
    """Deterministic sha256[:16] over a topology's STRUCTURE — NOT its
    name.

    Structure = the set of (node_label, role_hint) slot tuples plus the
    set of (src, dst, pattern) edge tuples, each SORTED so the hash is
    invariant to declaration order. Two topologies with the same slots +
    edges but different ``name``/``description`` hash IDENTICALLY (the
    name is a label, not a structural key — a machine-mutated topology
    can carry an arbitrary name). Two topologies that differ in any slot
    or edge hash differently.

    `SeedSlot` is (label, role_hint); `SeedEdge` is (src, dst, pattern)
    — see `liquid_org.orgs.seeds`.
    """
    slot_parts = sorted(
        f"{s.label}:{s.role_hint}" for s in topology.slots
    )
    edge_parts = sorted(
        f"{e.src}>{e.dst}:{e.pattern}" for e in topology.edges
    )
    # Tag the two sections so a label that looks like an edge (or vice
    # versa) can't migrate across the boundary and forge a collision.
    canon = ["slots", *slot_parts, "edges", *edge_parts]
    return _canonical(*canon)


def mutation_signature(
    *,
    operator: str,
    parent_topology_hash: str,
    mutant_topology_hash: str,
    failing_axis: str,
) -> str:
    """Deterministic sha256[:16] of the canonical 4-tuple
    (operator, parent_topology_hash, mutant_topology_hash, failing_axis).

    This is the registry key. Same 4-tuple → same signature, so two
    cycles that re-derive the identical losing edit collide; any
    difference (different operator, different parent/mutant structure, or
    a failure on a different axis) is a DIFFERENT signature.
    """
    return _canonical(
        operator,
        parent_topology_hash,
        mutant_topology_hash,
        failing_axis,
    )


def failing_axis(raw_axes: dict) -> str | None:
    """The grader axis with the LOWEST value among the real v0.1 axes
    (`ruff`, `pytest`, `ast`) — the axis the mutation failed on.

    Returns ``None`` when ``composite`` is ``None`` (GOODHART-1: the
    self_mod no-AST path reports composite=None as an honest "no signal"
    — there is nothing to attribute a failure to, so the mutation must
    NOT be indexed as a dead-end). Also returns None when none of the
    grader axes are present / numeric (defensive: an unexpected axis
    payload should not crash the recorder).

    Ties (e.g. ruff==pytest both 0.0) break deterministically toward the
    earlier axis in `_GRADER_AXES` — `min` over a stable ordering.
    """
    if raw_axes.get("composite") is None:
        return None
    scored: list[tuple[int, str, float]] = []
    for idx, axis in enumerate(_GRADER_AXES):
        val = raw_axes.get(axis)
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            scored.append((idx, axis, float(val)))
    if not scored:
        return None
    # Sort by (value asc, declaration-order asc) so ties are stable.
    scored.sort(key=lambda t: (t[2], t[0]))
    return scored[0][1]


# ---------------------------------------------------------------------------
# Registry read / write
# ---------------------------------------------------------------------------


def record_dead_end(
    engine: "Engine",
    *,
    signature: str,
    operator: str,
    parent_topology_hash: str,
    mutant_topology_hash: str,
    failing_axis: str,
    task_class: str,
    now: str | None = None,
) -> None:
    """UPSERT a dead-end row keyed by ``signature``.

    First sighting INSERTs with ``dead_count=1`` and stamps both
    ``first_seen`` and ``last_seen``. A repeat sighting INCREMENTs
    ``dead_count`` and refreshes ``last_seen`` (``first_seen`` is
    immutable). ``now`` is an injectable ISO-8601 string for deterministic
    tests; production callers leave it None and the library stamps
    ``datetime.now(timezone.utc)`` ONCE per call (the wall-clock read is
    confined to this default — it never leaks into the hashed key, so a
    None timestamp cannot make the signature non-deterministic).

    Conservative-by-construction: the row is keyed on the structural
    signature, so re-recording the same failure is idempotent on every
    column except the (monotone) ``dead_count`` + ``last_seen``.
    """
    ts = now if now is not None else datetime.now(timezone.utc).isoformat()
    with engine.begin() as conn:
        existing = conn.execute(
            sa.select(dead_end_registry.c.dead_count).where(
                dead_end_registry.c.signature == signature
            )
        ).scalar_one_or_none()
        if existing is None:
            conn.execute(
                dead_end_registry.insert().values(
                    signature=signature,
                    operator=operator,
                    parent_topology_hash=parent_topology_hash,
                    mutant_topology_hash=mutant_topology_hash,
                    failing_axis=failing_axis,
                    task_class=task_class,
                    dead_count=1,
                    first_seen=ts,
                    last_seen=ts,
                )
            )
        else:
            conn.execute(
                sa.update(dead_end_registry)
                .where(dead_end_registry.c.signature == signature)
                .values(
                    dead_count=existing + 1,
                    last_seen=ts,
                )
            )


def load_dead_ends(
    engine: "Engine",
    task_class: str,
    *,
    min_dead_count: int = 2,
) -> set[str]:
    """Prefetch the set of signatures that are CONFIRMED dead for
    ``task_class`` — i.e. seen dead at least ``min_dead_count`` times.

    Default ``min_dead_count=2`` (Q5): a single fluke failure does NOT
    permanently block re-proposal; two independent failures of the
    identical mutation class is the evidence bar. The matcher / proposal
    filter call this ONCE per pass (never per row) and membership-test
    against the returned set.

    Returns an empty set when the table does not exist (a DB that never
    ran the v15003 migration AND never created the registry via
    `create_all`) — degrades to "no known dead-ends" rather than raising,
    so a partially-migrated DB never crashes a retrieval pass.
    """
    if not sa.inspect(engine).has_table(dead_end_registry.name):
        return set()
    with engine.begin() as conn:
        rows = conn.execute(
            sa.select(dead_end_registry.c.signature).where(
                sa.and_(
                    dead_end_registry.c.task_class == task_class,
                    dead_end_registry.c.dead_count >= min_dead_count,
                )
            )
        ).all()
    return {r.signature for r in rows}


def is_dead_end(signature: str, dead_set: set[str]) -> bool:
    """True iff ``signature`` is in the prefetched ``dead_set``.

    A trivial membership test, named so the three consumers share one
    spelling of the check (and so the intent reads at the call site)."""
    return signature in dead_set
