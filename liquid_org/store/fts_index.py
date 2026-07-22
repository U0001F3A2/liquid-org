"""v0.6 BM25 cascade index — FTS5 virtual table for the matcher's first stage.

The matcher (Haiku) is good at scoring task similarity but its quality is
sensitive to candidate ambiguity. v0.5 already filters to high-quality
parents, but on a populated store the matcher may still see 8-12 plausible
candidates per call. A cheap lexical filter narrows each (decision_depth,
output_modality) bucket BEFORE the Pareto / Thompson picks run, so the
matcher only sees candidates that share lexical signal with the new task —
not every high-quality parent that happens to share the same bucket.

v0.6-A's prototype paired BM25 narrowing with a matcher-skip short-circuit
(auto-reuse when one candidate survived post-cascade). The N=10 dogfood
showed the short-circuit caused the dict-key-ordering apply-fail (agg
−0.089). The integrated v0.6 keeps the narrowing and drops the
short-circuit — the matcher still scores every surviving candidate.

The cascade flow inside `orchestrator._fetch_candidates`:

  1. Load all graphs (v0.5 quality gate + v0.6-B `superseded_by IS NULL`
     filter already applied).
  2. Group by (decision_depth, output_modality).
  3. Per-bucket BM25 query against this module's index using the incoming
     task's `signature.embedding` as the query string. Return the top-K
     graph_ids by BM25 rank.
  4. Run the Pareto selection (top-scorer + v0.6-C Thompson-sampled row)
     over the BM25-narrowed bucket.

The FTS5 table has a UNINDEXED `graph_id` (so we can read it back without
including it in the token index) plus `embedding` (the signature's free-text
field), `trace_excerpt` (the post-grading execution trace from artifacts),
and `patch_diff` (v0.7: the canonical `patch.diff` bytes from disk, so
BM25 ranks against the parent's OUTPUT shape — not just its prose
description). We sync the table MANUALLY at write time rather than using
content="org_graphs" + triggers because:

  - The trace_excerpt content lives in filesystem artifacts (messages.jsonl
    + outcome.json), not in the org_graphs row — content="" would index
    the wrong column anyway.
  - Manual sync makes the data flow explicit at the two write points
    (`_persist_new_graph` and `record_outcome_for_graph`), which matches
    the rest of the v0.6 implementation's "no magic" preference.
  - SQLite FTS5 triggers are SQLite-only, but the rest of the schema is
    designed to be Postgres-portable later; keeping the sync in Python
    keeps that door open.

When the underlying DB is not SQLite, every function in this module
no-ops (returns empty results). The cascade falls back to v0.5 behavior.
"""

from __future__ import annotations

from collections.abc import Iterable

import sqlalchemy as sa
from sqlalchemy.engine import Engine

FTS_TABLE_NAME = "org_graphs_fts"


def _is_sqlite(engine: Engine) -> bool:
    return engine.dialect.name == "sqlite"


def create_fts_table(engine: Engine) -> None:
    """Create the FTS5 virtual table if it doesn't exist.

    Idempotent: safe to call repeatedly. Used by `liquid_org.store.db.create_all`
    so test engines (which bypass Alembic) still get the table. The migration
    `f1a2b3c4d5e6_v06_bm25_fts5_index.py` performs the same DDL for production.

    No-op on non-SQLite engines — FTS5 is SQLite-specific. On Postgres a
    future maintainer would replace this with tsvector/tsquery; the rest of
    the cascade code already treats the index as opaque.
    """
    if not _is_sqlite(engine):
        return
    with engine.begin() as conn:
        conn.exec_driver_sql(
            f"CREATE VIRTUAL TABLE IF NOT EXISTS {FTS_TABLE_NAME} "
            f"USING fts5(graph_id UNINDEXED, embedding, trace_excerpt, patch_diff)"
        )


def drop_fts_table(engine: Engine) -> None:
    """Drop the FTS5 virtual table. Used by the alembic downgrade path."""
    if not _is_sqlite(engine):
        return
    with engine.begin() as conn:
        conn.exec_driver_sql(f"DROP TABLE IF EXISTS {FTS_TABLE_NAME}")


def _delete_rows_for(conn, graph_id: str) -> None:
    conn.exec_driver_sql(
        f"DELETE FROM {FTS_TABLE_NAME} WHERE graph_id = ?",
        (graph_id,),
    )


def index_graph_signature(
    engine: Engine,
    graph_id: str,
    embedding: str,
    trace_excerpt: str | None = None,
    patch_diff: str | None = None,
) -> None:
    """Insert/replace the FTS row for `graph_id`.

    Called from `orchestrator._persist_new_graph` immediately after a new
    graph is inserted. The trace_excerpt and patch_diff are typically empty
    at this point — grading happens later, after the dogfood run. The
    recorder calls `update_graph_post_grading` once the artifacts exist.
    """
    if not _is_sqlite(engine):
        return
    with engine.begin() as conn:
        _delete_rows_for(conn, graph_id)
        conn.exec_driver_sql(
            f"INSERT INTO {FTS_TABLE_NAME} "
            f"(graph_id, embedding, trace_excerpt, patch_diff) "
            f"VALUES (?, ?, ?, ?)",
            (graph_id, embedding or "", trace_excerpt or "", patch_diff or ""),
        )


def update_graph_trace(
    engine: Engine,
    graph_id: str,
    trace_excerpt: str,
) -> None:
    """Refresh the trace_excerpt column for `graph_id`.

    Legacy single-column updater (v0.6). Prefer `update_graph_post_grading`,
    which writes the trace AND the patch_diff atomically. Kept around for
    callers that only need to refresh the trace.

    If the row doesn't exist (graph was persisted pre-v0.6), we insert with
    empty embedding/patch_diff rather than dropping the trace — the
    orchestrator will fix the embedding on the next compose call for that
    signature.
    """
    if not _is_sqlite(engine):
        return
    with engine.begin() as conn:
        existing = conn.exec_driver_sql(
            f"SELECT embedding, patch_diff FROM {FTS_TABLE_NAME} "
            f"WHERE graph_id = ?",
            (graph_id,),
        ).fetchone()
        if existing is not None:
            embedding = existing[0] or ""
            patch_diff = existing[1] or ""
        else:
            embedding = ""
            patch_diff = ""
        _delete_rows_for(conn, graph_id)
        conn.exec_driver_sql(
            f"INSERT INTO {FTS_TABLE_NAME} "
            f"(graph_id, embedding, trace_excerpt, patch_diff) "
            f"VALUES (?, ?, ?, ?)",
            (graph_id, embedding, trace_excerpt or "", patch_diff),
        )


def update_graph_post_grading(
    engine: Engine,
    graph_id: str,
    trace_excerpt: str | None,
    patch_diff: str | None,
) -> None:
    """v0.7: refresh BOTH trace_excerpt and patch_diff in one write.

    Called from `feedback.recorder.record_outcome_for_graph` after the
    outcome + patch artifacts are on disk. Re-indexes the
    (embedding, trace_excerpt, patch_diff) tuple so post-grading BM25
    queries include the trace content AND the canonical patch.diff bytes.

    If the row doesn't exist (graph was persisted pre-v0.6 and never seen
    by `index_graph_signature`), we insert with the embedding empty — the
    orchestrator will fix the embedding on the next compose call for that
    signature, but in the meantime the new patch_diff column is at least
    populated so the BM25 cascade can still rank against the parent's
    output shape.
    """
    if not _is_sqlite(engine):
        return
    with engine.begin() as conn:
        existing = conn.exec_driver_sql(
            f"SELECT embedding FROM {FTS_TABLE_NAME} WHERE graph_id = ?",
            (graph_id,),
        ).fetchone()
        embedding = existing[0] if existing is not None else ""
        _delete_rows_for(conn, graph_id)
        conn.exec_driver_sql(
            f"INSERT INTO {FTS_TABLE_NAME} "
            f"(graph_id, embedding, trace_excerpt, patch_diff) "
            f"VALUES (?, ?, ?, ?)",
            (graph_id, embedding, trace_excerpt or "", patch_diff or ""),
        )


def _tokenize_query(text: str) -> list[str]:
    """Reduce a free-text query to FTS5-safe whitespace-delimited tokens.

    The signature.embedding field is a short natural-language sentence; we
    keep only ASCII alphanumerics + underscore and split on whitespace.
    FTS5's default tokenizer treats most punctuation as syntax (`.`, `:`,
    `-`, `"`, etc.) — so any punctuation in the source text would crash
    the parser if passed through verbatim. Aggressive sanitization is
    cheaper than a custom tokenizer for our purposes.

    We also skip very short fragments (`<= 1 char`) — they're typically
    noise from punctuation-splitting and would bloat the OR-joined query
    without contributing real signal.
    """
    if not text:
        return []
    # Replace anything outside [A-Za-z0-9_] with whitespace, then split.
    # We intentionally keep unicode-letter chars alphanumeric via str.isalnum()
    # but that doesn't help FTS5 (it treats non-ASCII as word boundaries by
    # default); ASCII-only normalization is fine for our embedding text.
    out: list[str] = []
    buf: list[str] = []
    for ch in text:
        if ch.isalnum() or ch == "_":
            buf.append(ch)
        else:
            if buf:
                tok = "".join(buf)
                if len(tok) > 1:
                    out.append(tok)
                buf = []
    if buf:
        tok = "".join(buf)
        if len(tok) > 1:
            out.append(tok)
    return out


def bm25_top_k(
    engine: Engine,
    query_text: str,
    *,
    k: int = 3,
    restrict_to: Iterable[str] | None = None,
) -> list[str]:
    """Return up to `k` graph_ids ranked by BM25 against `query_text`.

    `restrict_to`, when provided, scopes the match to the given set of
    graph_ids — used by the bucketed cascade so the per-bucket query only
    sees rows in that bucket. We post-filter rather than push the IDs into
    the SQL because FTS5 with an IN-clause on a UNINDEXED column doesn't
    use the index for the IN clause, so the post-filter approach is the
    same cost and keeps the query simpler.

    Returns `[]` when the engine is non-SQLite, when the query is empty,
    or when no rows match. The caller must handle the empty case (fall
    back to the pre-BM25 candidate set, typically).
    """
    if not _is_sqlite(engine):
        return []
    tokens = _tokenize_query(query_text)
    if not tokens:
        return []

    # OR the tokens so we still rank candidates that share *some* terms
    # with the query — pure AND would yield zero results when no candidate
    # contains every term, which is the common case for free-form text.
    match_query = " OR ".join(tokens)

    restrict_set = set(restrict_to) if restrict_to is not None else None

    with engine.connect() as conn:
        # ORDER BY rank ASC — FTS5's bm25() returns smaller=better.
        # Fetch enough rows to survive post-filtering by restrict_set.
        # 4*k is a heuristic upper bound for k=3 typical cases; rarely
        # exhausted in practice.
        fetch_n = max(k * 4, k + 8) if restrict_set is not None else k
        rows = conn.exec_driver_sql(
            f"SELECT graph_id FROM {FTS_TABLE_NAME} "
            f"WHERE {FTS_TABLE_NAME} MATCH ? ORDER BY rank LIMIT ?",
            (match_query, fetch_n),
        ).fetchall()

    out: list[str] = []
    for row in rows:
        gid = row[0]
        if restrict_set is not None and gid not in restrict_set:
            continue
        out.append(gid)
        if len(out) >= k:
            break
    return out


# Re-export sa for callers that need to construct queries against the
# main schema in tandem with this module.
__all__ = [
    "FTS_TABLE_NAME",
    "bm25_top_k",
    "create_fts_table",
    "drop_fts_table",
    "index_graph_signature",
    "update_graph_post_grading",
    "update_graph_trace",
    "sa",
]
