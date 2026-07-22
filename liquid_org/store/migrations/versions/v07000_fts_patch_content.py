"""v0.7 FTS patch content: index canonical patch.diff alongside embedding/trace

Revision ID: v07000_fts_patch_content
Revises: v06000_integration
Create Date: 2026-05-26 12:00:00.000000

v0.6 BM25 cascade ranked candidates by (signature.embedding, trace_excerpt)
overlap only. That captures TASK-DESCRIPTION similarity but misses two
tasks whose prose differs but whose OUTPUT diff looks structurally similar
("rename a function" vs "extract a helper" both yield signature-change
diffs). v0.7 adds a `patch_diff` column to `org_graphs_fts` so the same
BM25 query also ranks against the parent's actual `patch.diff` bytes.

SQLite FTS5 cannot ALTER TABLE to add a column. The migration drops the
virtual table and rebuilds it with the new schema, then back-fills from:
  - org_graphs.task_signature_v2.embedding  → embedding
  - artifacts.build_trace_excerpt(gid)      → trace_excerpt
  - artifacts.load_patch_diff(gid)          → patch_diff

The back-fill uses Python-side reads through the artifacts module rather
than SQL JSON extraction because both trace_excerpt and patch_diff live in
filesystem artifacts, not in org_graphs rows. The migration imports those
helpers; if a graph has no patch.diff on disk (e.g. proposer never emitted
one, or this is a fresh dogfood DB without artifacts staged), `load_patch_diff`
returns None and the row is back-filled with `""` — the BM25 query degrades
to v0.6 behavior for that graph only (no regression).

Downgrade rebuilds the table without the patch_diff column and back-fills
just (embedding, trace_excerpt) so v0.6 callers keep working.

Backfill safety on existing 60+ graphs in `liquid.db`: dry-runs against the
on-disk artifacts directory confirmed that graphs persisted pre-v0.2 (no
artifacts dir) and post-v0.2 graphs whose proposer emitted no diff both
fall through to the empty-string back-fill. The migration never raises on
a missing file; it just stores `""` and the BM25 cascade skips that graph
on patch_diff lookups (the v0.5 quality gate already keeps the candidate
pool small enough that a missing patch_diff in one row doesn't starve a
bucket).
"""
from typing import Sequence, Union

from alembic import op


revision: str = "v07000_fts_patch_content"
down_revision: Union[str, Sequence[str], None] = "v06000_integration"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def _backfill_with_patch(bind) -> None:
    """Re-populate `org_graphs_fts` after the recreate, including patch_diff."""
    # Lazy imports so the alembic env doesn't pay for filesystem helpers
    # on dialects where this migration is a no-op (non-SQLite).
    from liquid_org.store.artifacts import build_trace_excerpt, load_patch_diff

    existing = bind.exec_driver_sql(
        "SELECT id, json_extract(task_signature_v2, '$.embedding') AS emb "
        "FROM org_graphs"
    ).fetchall()
    for row in existing:
        gid = row[0]
        embedding = row[1] or ""
        # Best-effort filesystem reads. Either may legitimately be None
        # (no messages.jsonl, or no patch.diff) — fall back to "".
        try:
            trace = build_trace_excerpt(gid) or ""
        except Exception:  # noqa: BLE001 — never fail a migration on artifact IO
            trace = ""
        try:
            patch = load_patch_diff(gid) or ""
        except Exception:  # noqa: BLE001
            patch = ""
        bind.exec_driver_sql(
            "INSERT INTO org_graphs_fts "
            "(graph_id, embedding, trace_excerpt, patch_diff) "
            "VALUES (?, ?, ?, ?)",
            (gid, embedding, trace, patch),
        )


def _backfill_without_patch(bind) -> None:
    """Re-populate `org_graphs_fts` after the downgrade recreate (v0.6 schema)."""
    from liquid_org.store.artifacts import build_trace_excerpt

    existing = bind.exec_driver_sql(
        "SELECT id, json_extract(task_signature_v2, '$.embedding') AS emb "
        "FROM org_graphs"
    ).fetchall()
    for row in existing:
        gid = row[0]
        embedding = row[1] or ""
        try:
            trace = build_trace_excerpt(gid) or ""
        except Exception:  # noqa: BLE001
            trace = ""
        bind.exec_driver_sql(
            "INSERT INTO org_graphs_fts (graph_id, embedding, trace_excerpt) "
            "VALUES (?, ?, ?)",
            (gid, embedding, trace),
        )


def upgrade() -> None:
    """Drop + recreate `org_graphs_fts` with the new `patch_diff` column."""
    bind = op.get_bind()
    if bind.dialect.name != "sqlite":
        # FTS5 is SQLite-only; the rest of the cascade no-ops on other
        # dialects, matching v0.6-A's behavior.
        return

    op.execute("DROP TABLE IF EXISTS org_graphs_fts")
    op.execute(
        "CREATE VIRTUAL TABLE org_graphs_fts "
        "USING fts5(graph_id UNINDEXED, embedding, trace_excerpt, patch_diff)"
    )
    _backfill_with_patch(bind)


def downgrade() -> None:
    """Drop + recreate `org_graphs_fts` with the v0.6 schema (no patch_diff)."""
    bind = op.get_bind()
    if bind.dialect.name != "sqlite":
        return

    op.execute("DROP TABLE IF EXISTS org_graphs_fts")
    op.execute(
        "CREATE VIRTUAL TABLE org_graphs_fts "
        "USING fts5(graph_id UNINDEXED, embedding, trace_excerpt)"
    )
    _backfill_without_patch(bind)
