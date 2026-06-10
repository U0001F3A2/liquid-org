"""v1.5 ROLLBACK-1 — reverted flag on org_graphs

Revision ID: v15002_org_graph_reverted
Revises: v15001_signature_prompt_version
Create Date: 2026-06-01 13:00:00.000000

Adds the `reverted` column to `org_graphs` and back-fills existing
rows to False (0).

# Why

When an auto-merged self-mod is rolled back via
``scripts/tools/self_mod_revert.py`` (the v1.5 rollback-1 tool), the
git history is reverted AND the originating org graph must be flagged
so the matcher never resurfaces it as a parent. Without this column a
reverted (known-bad) self-mod stays in the `_fetch_candidates` pool and
the matcher can re-seed from it — re-introducing the exact change a
human just rejected.

The orchestrator filters `_fetch_candidates` to exclude
``reverted IS TRUE`` rows (NULL / False legacy rows are accepted — only
an affirmative True excludes a row). See
``liquid_org.orchestrator._fetch_candidates``.

# SQLite compat

SQLite cannot ALTER columns directly; ``op.batch_alter_table`` emits
the recreate-table-and-copy idiom transparently. PostgreSQL uses the
normal ALTER path. Mirrors the v15001 (drift-2) migration shape.

# Downgrade

Drops the column. Loss is acceptable — the column is an audit /
exclusion flag, not load-bearing user data. A reverted self-mod's git
revert survives the downgrade; only the matcher-exclusion hint is lost.
"""

from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = "v15002_org_graph_reverted"
down_revision: Union[str, Sequence[str], None] = "v15001_signature_prompt_version"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    bind = op.get_bind()
    inspector = sa.inspect(bind)
    columns = {c["name"] for c in inspector.get_columns("org_graphs")}
    if "reverted" in columns:
        # Idempotent: `create_all` (test bootstrap) may have already
        # added the column via the schema definition. Skip the ADD
        # COLUMN but still back-fill any NULL rows so the invariant
        # (NULL == never-reverted == False) holds explicitly.
        pass
    else:
        with op.batch_alter_table("org_graphs") as batch_op:
            batch_op.add_column(
                sa.Column(
                    "reverted",
                    sa.Boolean,
                    nullable=True,
                    server_default=sa.text("0"),
                )
            )

    # Back-fill rows that predate the column (NULL after ADD COLUMN) to
    # an explicit False. The filter treats NULL as not-reverted anyway
    # (`reverted IS NOT TRUE`), but a concrete 0 keeps the column
    # self-describing for an operator querying the DB directly.
    op.execute(
        sa.text(
            "UPDATE org_graphs SET reverted = 0 WHERE reverted IS NULL"
        )
    )


def downgrade() -> None:
    bind = op.get_bind()
    inspector = sa.inspect(bind)
    columns = {c["name"] for c in inspector.get_columns("org_graphs")}
    if "reverted" not in columns:
        return
    with op.batch_alter_table("org_graphs") as batch_op:
        batch_op.drop_column("reverted")
