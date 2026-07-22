"""v1.5 AutoScientists-import-2 — dead_end_registry table

Revision ID: v15003_dead_end_registry
Revises: v15002_org_graph_reverted
Create Date: 2026-06-03 12:00:00.000000

Creates the `dead_end_registry` table: a per-task-class store, keyed by
a structural mutation signature, of mutations that already FAILED. The
mutator / inventor / reflector consult it (via the proposal filter) so
they do not re-propose a known-dead mutation; `_fetch_candidates`
consults it so the matcher does not re-seed a known-dead lineage.

# Why

Until this import, a mutation that failed left no first-class record that
the PROPOSAL layer could see. The losing edit was re-proposed every
cycle, re-composed, re-evaluated, and re-failed — wasted budget plus a
noisier candidate pool. This table records the failure once (keyed on the
structural signature, so re-derivations of the same edit collide) and
accumulates a `dead_count` so a single fluke does not permanently block a
mutation (the reader applies a min-evidence threshold; Q5 default 2).

# Schema parity

The canonical Table lives on the shared metadata in
`liquid_org.feedback.dead_end_schema` so `metadata.create_all` (test /
fresh-bootstrap path) ALSO creates it. This migration creates the SAME
table on an upgraded production DB. The two paths agree by construction.

# Idempotent create

`create_table` is guarded on `inspector.has_table` so a DB whose
`create_all` already materialized the table (test bootstrap) upgrades
cleanly without a duplicate-table error. `batch_alter_table` is NOT
needed for a fresh `create_table` (it is the ALTER-COLUMN recreate idiom;
irrelevant when creating a brand-new table).

# Feature gate

The table is inert until ``LIQUID_DEAD_END_REGISTRY=1``: no writes, no
reads, byte-identical behavior with the flag off. Creating the (empty)
table is harmless on a flag-off deploy.

# Downgrade

Drops the table. The dead-end registry is an optimization / audit store,
not load-bearing user data — its loss only re-admits known-dead mutations
to re-proposal, which the system tolerated before this import.
"""

from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = "v15003_dead_end_registry"
down_revision: Union[str, Sequence[str], None] = "v15002_org_graph_reverted"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


_TABLE = "dead_end_registry"


def upgrade() -> None:
    bind = op.get_bind()
    inspector = sa.inspect(bind)
    if inspector.has_table(_TABLE):
        # Idempotent: `create_all` (test bootstrap) may have already
        # materialized the table via the schema definition. Nothing to
        # do — the shape is identical (both sourced from the shared
        # metadata Table in `dead_end_schema`).
        return
    op.create_table(
        _TABLE,
        sa.Column("signature", sa.String(32), primary_key=True),
        sa.Column("operator", sa.String(64), nullable=True),
        sa.Column("parent_topology_hash", sa.String(32), nullable=True),
        sa.Column("mutant_topology_hash", sa.String(32), nullable=True),
        sa.Column("failing_axis", sa.String(32), nullable=True),
        sa.Column("task_class", sa.String(64), nullable=True),
        sa.Column(
            "dead_count",
            sa.Integer,
            nullable=False,
            server_default=sa.text("1"),
        ),
        sa.Column("first_seen", sa.String(64), nullable=True),
        sa.Column("last_seen", sa.String(64), nullable=True),
    )


def downgrade() -> None:
    bind = op.get_bind()
    inspector = sa.inspect(bind)
    if not inspector.has_table(_TABLE):
        return
    op.drop_table(_TABLE)
