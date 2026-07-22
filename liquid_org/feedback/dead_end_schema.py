"""AutoScientists import #2 — `dead_end_registry` table definition.

Lives on the SHARED `liquid_org.store.db.metadata` so BOTH schema paths
agree on the table shape:

  - `metadata.create_all(engine)` (the test / fresh-bootstrap path)
    creates `dead_end_registry` because the Table is registered here.
  - the alembic migration `v15003_dead_end_registry` creates the SAME
    table on an upgraded production DB.

Keeping the canonical Table here (not inside the migration) is the same
convention `org_graphs` / `runs` follow in `liquid_org.orgs.schema`: the
migration is the *delta*, this is the *truth*. The dead-end registry
feature is flag-gated OFF by default — defining the Table is inert (no
rows written, no query issued) until ``LIQUID_DEAD_END_REGISTRY=1``.
"""

from __future__ import annotations

import sqlalchemy as sa

from liquid_org.store.db import metadata

# Per-task-class store of mutation signatures that already FAILED. Keyed
# by the structural mutation signature (see
# `liquid_org.feedback.dead_end_registry.mutation_signature`). One row per
# distinct (operator, parent-structure, mutant-structure, failing-axis)
# class; `dead_count` accumulates repeat sightings so `load_dead_ends`
# can apply a min-evidence threshold (Q5: default 2).
dead_end_registry = sa.Table(
    "dead_end_registry",
    metadata,
    # The structural mutation signature — sha256[:16] of
    # (operator, parent_topology_hash, mutant_topology_hash, failing_axis).
    sa.Column("signature", sa.String(32), primary_key=True),
    # The mutation operator name (talent_swap / slot_insert / ...).
    sa.Column("operator", sa.String(64), nullable=True),
    # Structural hashes of the parent + mutant topologies (NOT names).
    sa.Column("parent_topology_hash", sa.String(32), nullable=True),
    sa.Column("mutant_topology_hash", sa.String(32), nullable=True),
    # The grader axis the mutation failed on (ruff / pytest / ast).
    sa.Column("failing_axis", sa.String(32), nullable=True),
    # Task-class scoping — a dead-end is per task_class (a mutation that
    # fails on self_mod may be fine on code_refactor).
    sa.Column("task_class", sa.String(64), nullable=True),
    # How many times this exact mutation class has been seen dead. Starts
    # at 1 on first sighting; `load_dead_ends(min_dead_count=2)` requires
    # >= 2 before the signature blocks re-proposal.
    sa.Column(
        "dead_count",
        sa.Integer,
        nullable=False,
        default=1,
        server_default=sa.text("1"),
    ),
    # ISO-8601 first / last sighting timestamps (strings, injectable for
    # deterministic tests — see `record_dead_end(now=...)`).
    sa.Column("first_seen", sa.String(64), nullable=True),
    sa.Column("last_seen", sa.String(64), nullable=True),
)
