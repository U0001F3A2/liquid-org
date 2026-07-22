"""v0.6 integration: BM25 cascade + explicit Revise + Thompson sampling

Revision ID: v06000_integration
Revises: e07060d96841
Create Date: 2026-05-20 11:50:00.000000

Bundles three v0.6 experiments into one schema change:

  - v0.6-A (BM25 cascade): adds the `org_graphs_fts` FTS5 virtual table.
    The matcher-skip short-circuit from A's prototype is intentionally
    NOT shipped — it caused the dict-key-ordering apply-fail in the N=10
    dogfood (agg −0.089). The narrowing alone is kept; the matcher still
    scores every surviving candidate.

  - v0.6-B (Revise): adds `superseded_by` + `revise_reason` to
    `org_graphs`. The recorder marks parents superseded when a child
    outperforms them; the retrieval pool excludes superseded parents.

  - v0.6-C (Thompson): adds `alpha` + `beta` integer counters to
    `org_graphs`, both NOT NULL DEFAULT 1 so Beta(1,1) is the uniform
    prior for every existing row. The orchestrator samples from
    Beta(alpha, beta) per row at retrieval time.

Batch mode is used because SQLite cannot ALTER TABLE to add NOT NULL
columns in-place. The FTS5 step is plain `op.execute` because Alembic
doesn't model virtual tables.
"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


revision: str = "v06000_integration"
down_revision: Union[str, Sequence[str], None] = "e07060d96841"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Upgrade schema."""
    with op.batch_alter_table("org_graphs", schema=None) as batch_op:
        # v0.6-B
        batch_op.add_column(
            sa.Column("superseded_by", sa.String(length=64), nullable=True)
        )
        batch_op.add_column(
            sa.Column("revise_reason", sa.Text(), nullable=True)
        )
        batch_op.create_foreign_key(
            "fk_org_graphs_superseded_by",
            "org_graphs",
            ["superseded_by"],
            ["id"],
        )
        # v0.6-C
        batch_op.add_column(
            sa.Column(
                "alpha",
                sa.Integer(),
                nullable=False,
                server_default=sa.text("1"),
            )
        )
        batch_op.add_column(
            sa.Column(
                "beta",
                sa.Integer(),
                nullable=False,
                server_default=sa.text("1"),
            )
        )

    # v0.6-A: FTS5 virtual table. SQLite-only; on other dialects this is a
    # no-op and `liquid_org.store.fts_index` falls back to empty results.
    bind = op.get_bind()
    if bind.dialect.name == "sqlite":
        op.execute(
            "CREATE VIRTUAL TABLE IF NOT EXISTS org_graphs_fts "
            "USING fts5(graph_id UNINDEXED, embedding, trace_excerpt)"
        )

        # Back-fill: existing org_graphs rows pre-date the FTS5 indexing
        # hook in `_persist_new_graph`. Without this back-fill the BM25
        # cascade would degrade to full-bucket fallback for every historical
        # graph (no FTS row → no lexical match → fallback path). One pass
        # over the existing rows seeds the index with the embedding from
        # each row's `task_signature_v2.embedding` JSON field.
        existing = bind.exec_driver_sql(
            "SELECT id, json_extract(task_signature_v2, '$.embedding') AS emb "
            "FROM org_graphs"
        ).fetchall()
        for row in existing:
            graph_id, embedding = row[0], row[1] or ""
            bind.exec_driver_sql(
                "INSERT INTO org_graphs_fts (graph_id, embedding, trace_excerpt) "
                "VALUES (?, ?, ?)",
                (graph_id, embedding, ""),
            )


def downgrade() -> None:
    """Downgrade schema."""
    bind = op.get_bind()
    if bind.dialect.name == "sqlite":
        op.execute("DROP TABLE IF EXISTS org_graphs_fts")

    with op.batch_alter_table("org_graphs", schema=None) as batch_op:
        batch_op.drop_column("beta")
        batch_op.drop_column("alpha")
        batch_op.drop_constraint(
            "fk_org_graphs_superseded_by", type_="foreignkey"
        )
        batch_op.drop_column("revise_reason")
        batch_op.drop_column("superseded_by")
