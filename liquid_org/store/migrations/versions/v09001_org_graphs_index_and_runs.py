"""v0.9.1 org_graphs active-recency index + runs table

Revision ID: v09001_org_graphs_index_and_runs
Revises: v07000_fts_patch_content
Create Date: 2026-05-26 23:00:00.000000

Brings live `liquid.db` up to the v0.9.1 schema:

  1. **ix_org_graphs_active_recency** — composite index on
     `(superseded_by, created_at)`. Declared in
     `liquid_org/orgs/schema.py` at M5.1 ship (2026-05-26) BUT
     never migrated. The Performance reviewer (10-expert review,
     2026-05-26 same day) caught this: `EXPLAIN QUERY PLAN` on the
     matcher's hot query (`SELECT * FROM org_graphs WHERE
     superseded_by IS NULL ORDER BY created_at DESC`) reports
     `SCAN org_graphs + USE TEMP B-TREE FOR ORDER BY` — full
     table scan even at 196 rows. At projected v1.0 row counts
     (2000+) this violates the M6 canary latency budget.

  2. **runs table** — v0.9 M6.2 ship 2026-05-26. The `runs` table
     tracks each `real_repo_dogfood.py` invocation so the system
     can distinguish completed runs from breaker-aborted ones in
     the M5.2 drift-detection prior pool AND in the M6.2 AND-quorum
     heartbeat path. SQLAlchemy's `create_all` picks up new tables
     idempotently, but production DBs already created before M6.2
     never got the table — this migration adds it for those.

Downgrade drops both. (The `runs` rows are dogfood telemetry,
not load-bearing user data; losing them on revert is acceptable.
The index drop is trivially recoverable by re-running the upgrade.)
"""
from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op


revision: str = "v09001_org_graphs_index_and_runs"
down_revision: Union[str, Sequence[str], None] = "v07000_fts_patch_content"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    # --- M5.1 index (Performance reviewer P0 #1) ---
    # Composite index covers the WHERE + ORDER BY in one b-tree walk.
    # `IF NOT EXISTS` would be ideal but alembic op.create_index
    # doesn't support it; the safe path is a try/except guard.
    try:
        op.create_index(
            "ix_org_graphs_active_recency",
            "org_graphs",
            ["superseded_by", "created_at"],
        )
    except Exception:  # noqa: BLE001
        # Index already exists (e.g. SQLAlchemy create_all ran first
        # on this DB). Idempotent migration; not a failure.
        pass

    # --- M6.2 runs table (Drift + Anti-overfit reviewers) ---
    # Idempotent: skip if already created by create_all.
    bind = op.get_bind()
    inspector = sa.inspect(bind)
    if "runs" not in inspector.get_table_names():
        op.create_table(
            "runs",
            sa.Column("id", sa.String(64), primary_key=True),
            sa.Column("source_script", sa.String(64), nullable=False),
            sa.Column(
                "started_at", sa.DateTime, nullable=False,
                server_default=sa.func.now(),
            ),
            sa.Column("ended_at", sa.DateTime, nullable=True),
            sa.Column("completed", sa.Boolean, nullable=True),
            sa.Column("abort_reason", sa.Text, nullable=True),
            sa.Column("abort_class", sa.String(64), nullable=True),
            sa.Column(
                "trials_attempted", sa.Integer, nullable=False, default=0,
            ),
            sa.Column(
                "trials_succeeded", sa.Integer, nullable=False, default=0,
            ),
        )


def downgrade() -> None:
    bind = op.get_bind()
    inspector = sa.inspect(bind)
    if "runs" in inspector.get_table_names():
        op.drop_table("runs")
    try:
        op.drop_index("ix_org_graphs_active_recency", table_name="org_graphs")
    except Exception:  # noqa: BLE001
        pass
