"""v1.3-m1 candidate buffer tables

Revision ID: v13001_candidate_buffer
Revises: v09001_org_graphs_index_and_runs
Create Date: 2026-05-27 14:00:00.000000

Adds two append-mostly tables that give the v1.1-m3 reflector +
v1.1-m4 inventor a persistent destination — without this they're
test-only modules (per `references/hermes_synthesis.md`):

  - `candidate_topology_suggestions` — TopologySuggestion records
    keyed by run_id + source. Status lifecycle: pending → promoted
    | rejected | expired. Full payload kept as JSON so dataclass
    shape can evolve under prompt_version control without a
    migration on every field add.
  - `candidate_talent_proposals` — same shape for TalentProposal
    records; separate table so cohort queries don't need
    WHERE kind=... and so per-class indexes stay tight.

Composite indexes on (status, created_at) make the promoter's hot
query ("give me K oldest pending") an index walk, not a scan.

Idempotent: skips creation if SQLAlchemy `create_all` already ran
on the DB (same pattern as v09001 for `runs`).

Downgrade drops both tables. Buffer contents are work-in-progress
suggestions, not load-bearing user data, so loss on revert is
acceptable.
"""

from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = "v13001_candidate_buffer"
down_revision: Union[str, Sequence[str], None] = (
    "v09001_org_graphs_index_and_runs"
)
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def _create_buffer_table(name: str, distinct_cols: list) -> None:
    """Shared body. `distinct_cols` is the small set of columns
    that differ between the two tables (source_graph_id for
    topology, proximate_talent_id + proposed_talent_id_hint for
    talent)."""
    op.create_table(
        name,
        sa.Column("id", sa.Integer, primary_key=True, autoincrement=True),
        sa.Column("run_id", sa.String(64), nullable=True),
        sa.Column("source", sa.String(32), nullable=False),
        *distinct_cols,
        sa.Column("kind", sa.String(32), nullable=False),
        sa.Column(
            "status", sa.String(16), nullable=False, server_default="pending"
        ),
        sa.Column("confidence", sa.Float, nullable=True),
        sa.Column("prompt_version", sa.String(16), nullable=False),
        sa.Column("model_id", sa.String(64), nullable=False),
        sa.Column("payload", sa.JSON, nullable=False),
        sa.Column("rationale", sa.Text, nullable=True),
        sa.Column("promotion_evidence", sa.JSON, nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime,
            nullable=False,
            server_default=sa.func.now(),
        ),
        sa.Column(
            "last_inspected_at",
            sa.DateTime,
            nullable=False,
            server_default=sa.func.now(),
        ),
    )
    op.create_index(f"ix_{name}_run_id", name, ["run_id"])
    for col in distinct_cols:
        # Index every distinct column — they're the cohort-join surface.
        op.create_index(f"ix_{name}_{col.name}", name, [col.name])
    # Compound (status, created_at) is the promoter's hot path.
    op.create_index(
        f"ix_{name.replace('candidate_', '')}_status_created",
        name,
        ["status", "created_at"],
    )


def upgrade() -> None:
    bind = op.get_bind()
    inspector = sa.inspect(bind)
    existing = set(inspector.get_table_names())

    if "candidate_topology_suggestions" not in existing:
        _create_buffer_table(
            "candidate_topology_suggestions",
            [
                sa.Column(
                    "source_graph_id", sa.String(64), nullable=True
                ),
            ],
        )

    if "candidate_talent_proposals" not in existing:
        _create_buffer_table(
            "candidate_talent_proposals",
            [
                sa.Column(
                    "proximate_talent_id", sa.String(64), nullable=True
                ),
                sa.Column(
                    "proposed_talent_id_hint",
                    sa.String(64),
                    nullable=True,
                ),
            ],
        )


def downgrade() -> None:
    bind = op.get_bind()
    inspector = sa.inspect(bind)
    existing = set(inspector.get_table_names())
    for name in (
        "candidate_topology_suggestions",
        "candidate_talent_proposals",
    ):
        if name in existing:
            op.drop_table(name)
