"""v0.7 tests for the FTS5 BM25 cascade with `patch_diff` indexed.

Covers four behaviors:

  1. `index_graph_signature` accepts and persists the new `patch_diff`
     argument; `update_graph_post_grading` writes both trace_excerpt
     and patch_diff atomically.
  2. The BM25 query (which intentionally does NOT specify a column
     qualifier in v0.7 — option (b) "just widen the index") returns a
     hit when the query term appears ONLY in `patch_diff`. This is the
     net-new capability the migration unlocks.
  3. Backwards compat: graphs with no patch.diff (empty string column)
     are still indexable, still rankable on embedding-only queries, and
     don't break the cascade.
  4. The alembic migration `v07000_fts_patch_content` upgrades cleanly
     from v0.6 schema (3 columns) to v0.7 (4 columns), downgrades back
     to 3 columns, and upgrades again — and the back-fill rebuilds the
     `embedding` column from `org_graphs.task_signature_v2` JSON.

The migration test runs via the Alembic Python API against an in-memory
SQLite engine; that's lighter than spawning the CLI and gives us an
explicit handle on the engine for assertion.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from alembic import command
from alembic.config import Config
from sqlalchemy.engine import Engine

from liquid_org.orgs.schema import org_graphs
from liquid_org.store import artifacts as artifacts_mod
from liquid_org.store.db import create_all, make_engine
from liquid_org.store.fts_index import (
    FTS_TABLE_NAME,
    bm25_top_k,
    index_graph_signature,
    update_graph_post_grading,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _fts_row(engine: Engine, graph_id: str) -> tuple[str, str, str] | None:
    """Return (embedding, trace_excerpt, patch_diff) for `graph_id`."""
    with engine.connect() as conn:
        row = conn.exec_driver_sql(
            f"SELECT embedding, trace_excerpt, patch_diff "
            f"FROM {FTS_TABLE_NAME} WHERE graph_id = ?",
            (graph_id,),
        ).fetchone()
    if row is None:
        return None
    return (row[0], row[1], row[2])


def _column_names(engine: Engine, table: str) -> list[str]:
    """Pull column names from sqlite_master for a virtual table."""
    with engine.connect() as conn:
        sql = conn.exec_driver_sql(
            "SELECT sql FROM sqlite_master WHERE name = ?", (table,)
        ).scalar_one()
    # FTS5 DDL is `CREATE VIRTUAL TABLE name USING fts5(col1, col2, ...)`
    inside = sql[sql.index("(") + 1 : sql.rindex(")")]
    return [
        part.strip().split()[0]  # drop UNINDEXED suffix
        for part in inside.split(",")
    ]


# ---------------------------------------------------------------------------
# 1. Writer tests
# ---------------------------------------------------------------------------


def test_index_graph_signature_writes_patch_diff_column():
    engine = make_engine("sqlite:///:memory:")
    create_all(engine)

    index_graph_signature(
        engine,
        "g-with-patch",
        embedding="refactor auth module",
        trace_excerpt="trace bytes",
        patch_diff="--- a/auth.py\n+++ b/auth.py\n@@ -1,3 +1,3 @@",
    )

    row = _fts_row(engine, "g-with-patch")
    assert row is not None
    embedding, trace, patch = row
    assert embedding == "refactor auth module"
    assert trace == "trace bytes"
    assert "auth.py" in patch


def test_index_graph_signature_defaults_patch_diff_to_empty():
    """Backwards compat: callers that don't pass patch_diff get ""."""
    engine = make_engine("sqlite:///:memory:")
    create_all(engine)

    index_graph_signature(engine, "g-legacy", embedding="anything")

    row = _fts_row(engine, "g-legacy")
    assert row == ("anything", "", "")


def test_update_graph_post_grading_refreshes_both_columns():
    """v0.7: the combined updater writes trace_excerpt AND patch_diff."""
    engine = make_engine("sqlite:///:memory:")
    create_all(engine)

    # Pre-seed with the compose-time write (empty trace + patch).
    index_graph_signature(engine, "g-x", embedding="initial embedding")
    assert _fts_row(engine, "g-x") == ("initial embedding", "", "")

    update_graph_post_grading(
        engine,
        "g-x",
        trace_excerpt="post-grading trace",
        patch_diff="diff --git a/x.py b/x.py",
    )

    row = _fts_row(engine, "g-x")
    assert row == ("initial embedding", "post-grading trace", "diff --git a/x.py b/x.py")


def test_update_graph_post_grading_inserts_when_row_missing():
    """Pre-v0.6 graphs that never went through `index_graph_signature`
    must still get a row written when the recorder fires post-grading."""
    engine = make_engine("sqlite:///:memory:")
    create_all(engine)

    update_graph_post_grading(
        engine, "g-orphan", trace_excerpt="t", patch_diff="p"
    )

    row = _fts_row(engine, "g-orphan")
    assert row == ("", "t", "p")


# ---------------------------------------------------------------------------
# 2. BM25 query against patch_diff
# ---------------------------------------------------------------------------


def test_bm25_hits_term_only_present_in_patch_diff():
    """v0.7 capability: a query whose tokens appear ONLY in patch_diff
    (and NOT in embedding or trace_excerpt) still returns a hit.

    Option (b) "just widen the index" relies on FTS5's default behavior
    that a MATCH query without a column qualifier searches every
    non-UNINDEXED column. This test pins that behavior so a future
    accidental column-qualifier in `bm25_top_k` doesn't regress it.
    """
    engine = make_engine("sqlite:///:memory:")
    create_all(engine)

    # The token "RenameHelperX" appears ONLY in patch_diff. The
    # embedding text is unrelated prose. If BM25 only searched
    # `embedding`, this row would not match.
    index_graph_signature(
        engine,
        "g-shape",
        embedding="Generate a markdown report",
        trace_excerpt="trace prose with no shape token",
        patch_diff=(
            "diff --git a/auth.py b/auth.py\n"
            "@@ -1,4 +1,4 @@\n"
            "-def login(user):\n"
            "+def RenameHelperX(user):\n"
        ),
    )
    # A distractor row whose embedding and patch share NO tokens with
    # the query — must not be returned ahead of g-shape.
    index_graph_signature(
        engine,
        "g-other",
        embedding="Unrelated warehouse report task",
        trace_excerpt="",
        patch_diff="diff --git a/report.sql b/report.sql\n+ SELECT 1",
    )

    hits = bm25_top_k(engine, "RenameHelperX", k=3)
    assert "g-shape" in hits, (
        f"BM25 query for a patch_diff-only token failed to hit; got {hits}"
    )
    # And it should rank first, since g-other shares no tokens at all.
    assert hits[0] == "g-shape"


def test_bm25_still_hits_embedding_only_terms():
    """Regression check: v0.6 behavior (hits on embedding) still works."""
    engine = make_engine("sqlite:///:memory:")
    create_all(engine)

    index_graph_signature(
        engine,
        "g-emb",
        embedding="alpha beta gamma",
        trace_excerpt="",
        patch_diff="",  # explicit empty — backwards compat path
    )

    hits = bm25_top_k(engine, "gamma", k=3)
    assert hits == ["g-emb"]


def test_bm25_empty_patch_diff_does_not_break_query():
    """Backwards compat: graphs whose patch.diff is missing/placeholder
    (recorder writes "" in that case via `load_patch_diff() or ""`) must
    still be rankable on the other columns."""
    engine = make_engine("sqlite:///:memory:")
    create_all(engine)

    index_graph_signature(
        engine,
        "g-no-patch",
        embedding="refactor module clarity",
        trace_excerpt="something useful in trace",
        patch_diff="",
    )

    # Hit on embedding column.
    assert bm25_top_k(engine, "clarity", k=3) == ["g-no-patch"]
    # Hit on trace_excerpt column.
    assert bm25_top_k(engine, "useful", k=3) == ["g-no-patch"]


# ---------------------------------------------------------------------------
# 3. Alembic migration round-trip
# ---------------------------------------------------------------------------


@pytest.fixture
def _alembic_config(tmp_path: Path) -> tuple[Config, str]:
    """Build a v0.7 alembic Config pointed at a fresh sqlite file.

    Returns (cfg, url). We use a file-backed DB rather than `:memory:`
    so alembic's auto-created connection sees the same DB as our test
    asserts; alembic spins a fresh connection per command and the
    in-memory DB would be empty across commands.
    """
    repo_root = Path(__file__).resolve().parents[1]
    cfg = Config(str(repo_root / "alembic.ini"))
    db_path = tmp_path / "alembic_test.db"
    url = f"sqlite:///{db_path}"
    cfg.set_main_option("sqlalchemy.url", url)
    cfg.set_main_option(
        "script_location", str(repo_root / "liquid_org" / "store" / "migrations")
    )
    return cfg, url


def _seed_pregrading_graph(engine: Engine, graph_id: str, embedding: str) -> None:
    """Insert a graph BEFORE the FTS recreate so the back-fill sees it."""
    with engine.begin() as conn:
        conn.execute(
            org_graphs.insert().values(
                id=graph_id,
                task_signature_v2={
                    "embedding": embedding,
                    "tool_requirements": [],
                    "decision_depth": "one-shot",
                    "output_modality": "code-patch",
                },
                runtime_config={"runtime": "langgraph", "topology": "linear"},
            )
        )


def test_v07_migration_upgrade_adds_patch_diff_column(
    _alembic_config, tmp_path: Path, monkeypatch
):
    cfg, url = _alembic_config
    # Redirect artifacts root so back-fill sees a real (empty) dir.
    monkeypatch.setattr(
        artifacts_mod,
        "default_artifacts_root",
        lambda project_root=None: tmp_path / "artifacts",
    )

    # Walk up through v0.6 first (so the org_graphs_fts table exists
    # with the OLD schema), seed a row, then upgrade to v0.7.
    command.upgrade(cfg, "v06000_integration")
    engine = make_engine(url)
    _seed_pregrading_graph(engine, "g-legacy", "rename helper symbol")
    # Sanity: v0.6 schema has 3 indexed columns + UNINDEXED graph_id.
    assert _column_names(engine, "org_graphs_fts") == [
        "graph_id",
        "embedding",
        "trace_excerpt",
    ]
    engine.dispose()

    command.upgrade(cfg, "v07000_fts_patch_content")
    engine = make_engine(url)
    assert _column_names(engine, "org_graphs_fts") == [
        "graph_id",
        "embedding",
        "trace_excerpt",
        "patch_diff",
    ]
    # Back-fill must have re-populated the legacy row with its embedding.
    row = _fts_row(engine, "g-legacy")
    assert row is not None
    assert row[0] == "rename helper symbol"
    # patch_diff is "" because no artifact dir exists for g-legacy.
    assert row[2] == ""
    engine.dispose()


def test_v07_migration_round_trip_up_down_up(
    _alembic_config, tmp_path: Path, monkeypatch
):
    """Migration must recreate the FTS5 table cleanly on every cycle."""
    cfg, url = _alembic_config
    monkeypatch.setattr(
        artifacts_mod,
        "default_artifacts_root",
        lambda project_root=None: tmp_path / "artifacts",
    )

    command.upgrade(cfg, "v07000_fts_patch_content")
    engine = make_engine(url)
    _seed_pregrading_graph(engine, "g-cycle", "round trip token")
    # Manually push the row into the v0.7 index (simulates a normal write).
    index_graph_signature(
        engine, "g-cycle", embedding="round trip token", patch_diff="diff body"
    )
    assert _fts_row(engine, "g-cycle") == ("round trip token", "", "diff body")
    engine.dispose()

    command.downgrade(cfg, "v06000_integration")
    engine = make_engine(url)
    assert _column_names(engine, "org_graphs_fts") == [
        "graph_id",
        "embedding",
        "trace_excerpt",
    ]
    # Back-fill rebuilt the row from org_graphs JSON; patch_diff is gone.
    with engine.connect() as conn:
        row = conn.exec_driver_sql(
            "SELECT embedding, trace_excerpt FROM org_graphs_fts "
            "WHERE graph_id = ?",
            ("g-cycle",),
        ).fetchone()
    assert row == ("round trip token", "")
    engine.dispose()

    command.upgrade(cfg, "v07000_fts_patch_content")
    engine = make_engine(url)
    assert _column_names(engine, "org_graphs_fts") == [
        "graph_id",
        "embedding",
        "trace_excerpt",
        "patch_diff",
    ]
    # After re-upgrade, the row is back-filled from JSON again. The
    # patch_diff is "" (no artifacts on disk for this graph).
    assert _fts_row(engine, "g-cycle") == ("round trip token", "", "")
    engine.dispose()


def test_v07_migration_backfill_handles_graph_with_patch_artifact(
    _alembic_config, tmp_path: Path, monkeypatch
):
    """The back-fill must actually pick up patch.diff from disk."""
    cfg, url = _alembic_config
    artifacts_root = tmp_path / "artifacts"
    monkeypatch.setattr(
        artifacts_mod,
        "default_artifacts_root",
        lambda project_root=None: artifacts_root,
    )

    # Walk to v0.6 so org_graphs table exists, then seed a graph + its
    # patch.diff artifact, THEN upgrade to v0.7. The migration's
    # back-fill should read the patch off disk.
    command.upgrade(cfg, "v06000_integration")
    engine = make_engine(url)
    _seed_pregrading_graph(engine, "g-has-patch", "extract helper")
    engine.dispose()

    artifacts_mod.write_patch_artifact(
        "g-has-patch",
        diff="diff --git a/x.py b/x.py\n+ def extracted_helper(): pass",
        apply_ok=True,
        apply_message="ok",
        root=artifacts_root,
    )

    command.upgrade(cfg, "v07000_fts_patch_content")
    engine = make_engine(url)
    row = _fts_row(engine, "g-has-patch")
    assert row is not None
    assert "extracted_helper" in row[2]
    engine.dispose()
