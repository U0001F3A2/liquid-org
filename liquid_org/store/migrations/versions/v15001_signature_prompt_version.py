"""v1.5 DRIFT-2 — signature_prompt_version stamp on org_graphs

Revision ID: v15001_signature_prompt_version
Revises: v13001_candidate_buffer
Create Date: 2026-06-01 12:00:00.000000

Adds the `signature_prompt_version` column to `org_graphs` and
back-fills existing rows with the sentinel ``"legacy-pre-v1.5"``.

# Why

`task_signature_v2` is produced by `EXTRACTION_PROMPT` in
``liquid_org/composition/signature.py``. Editing that prompt yields
semantically different signatures — but persisted rows had no
fingerprint, so pre-edit and post-edit cohorts mixed silently in:

  - ``orchestrator._fetch_candidates`` (BM25 narrow + Pareto
    top-scorer + Thompson exploration)
  - ``state.lifecycle.apply_org_graph_transitions`` ("only active
    candidate at signature" guard)

That mix corrupts both retrieval ranking AND lifecycle dedup:
post-edit rows compete against pre-edit rows on a different signature
axis, and the active-counts grouping treats pre-edit + post-edit
copies as the same signature.

# Filter starvation + escape hatch

Stamping forward fixes the cohort split, but if a fresh codebase
re-cuts ``EXTRACTION_PROMPT`` while existing prod rows are still
stamped with the old version, ``_fetch_candidates`` filters every
row out — the matcher sees zero candidates. The env override
``LIQUID_ALLOW_LEGACY_SIGNATURES=1`` accepts non-matching rows for
exactly this scenario (and any downstream operator who'd rather
accept some retrieval drift than zero candidates). The orchestrator
also emits a structured warning when the active corpus drops below
``MIN_PRIOR_N`` after the filter, so an operator sees the
degradation in the logs.

# SQLite compat

SQLite cannot ALTER columns directly; ``op.batch_alter_table``
emits the recreate-table-and-copy idiom transparently. PostgreSQL
uses the normal ALTER path.

# Downgrade

Drops the column. Loss is acceptable — the column is a forward-
compatibility stamp, not load-bearing user data.
"""

from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = "v15001_signature_prompt_version"
down_revision: Union[str, Sequence[str], None] = "v13001_candidate_buffer"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


# Sentinel back-fill value. Rows persisted before this column existed
# have NULL after the ADD COLUMN; the UPDATE below replaces NULL with
# this value so the active-counts grouping key in
# `apply_org_graph_transitions` and the filter in `_fetch_candidates`
# both see a stable, non-NULL discriminator.
_LEGACY_SENTINEL = "legacy-pre-v1.5"


def upgrade() -> None:
    bind = op.get_bind()
    inspector = sa.inspect(bind)
    columns = {c["name"] for c in inspector.get_columns("org_graphs")}
    if "signature_prompt_version" in columns:
        # Idempotent: `create_all` (test bootstrap) may have already added
        # the column via the schema definition. Skip the ADD COLUMN but
        # still back-fill any NULL rows so the invariant holds.
        pass
    else:
        with op.batch_alter_table("org_graphs") as batch_op:
            batch_op.add_column(
                sa.Column(
                    "signature_prompt_version",
                    sa.String(32),
                    nullable=True,
                )
            )

    # Back-fill rows the column was just added to (or any rows whose
    # value is NULL because they predate the stamp-on-insert in
    # `orchestrator._persist_new_graph`).
    op.execute(
        sa.text(
            "UPDATE org_graphs "
            "SET signature_prompt_version = :sentinel "
            "WHERE signature_prompt_version IS NULL"
        ).bindparams(sentinel=_LEGACY_SENTINEL)
    )


def downgrade() -> None:
    bind = op.get_bind()
    inspector = sa.inspect(bind)
    columns = {c["name"] for c in inspector.get_columns("org_graphs")}
    if "signature_prompt_version" not in columns:
        return
    with op.batch_alter_table("org_graphs") as batch_op:
        batch_op.drop_column("signature_prompt_version")
