"""v1.5 ROLLBACK-1 — migration round-trip for the `reverted` column.

Mirrors the alembic-API test shape used by `tests/test_fts_index.py`:
upgrade to `v15002_org_graph_reverted` ADDS the column (and back-fills
existing rows to False/0); downgrade DROPS it. A file-backed sqlite DB
is used so alembic's per-command connection sees the same DB our asserts
read (the in-memory DB would be empty across commands).

The migration chains off `v15001_signature_prompt_version` (the drift-2
head from Phase 2A) — `command.upgrade(cfg, "v15002_...")` walking the
full chain proves the down_revision is wired correctly.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import sqlalchemy as sa
from alembic import command
from alembic.config import Config

from liquid_org.orgs.schema import org_graphs
from liquid_org.store.db import make_engine


@pytest.fixture
def _alembic_config(tmp_path: Path) -> tuple[Config, str]:
    repo_root = Path(__file__).resolve().parents[1]
    cfg = Config(str(repo_root / "alembic.ini"))
    db_path = tmp_path / "alembic_v15002.db"
    url = f"sqlite:///{db_path}"
    cfg.set_main_option("sqlalchemy.url", url)
    cfg.set_main_option(
        "script_location", str(repo_root / "liquid_org" / "store" / "migrations")
    )
    return cfg, url


def _column_names(engine, table: str) -> set[str]:
    inspector = sa.inspect(engine)
    return {c["name"] for c in inspector.get_columns(table)}


def _seed_pre_reverted_graph(engine, graph_id: str) -> None:
    """Insert a graph BEFORE the column exists so the back-fill sees it."""
    with engine.begin() as conn:
        conn.execute(
            org_graphs.insert().values(
                id=graph_id,
                task_signature_v2={
                    "embedding": "x",
                    "tool_requirements": [],
                    "decision_depth": "one-shot",
                    "output_modality": "code-patch",
                },
                runtime_config={"runtime": "langgraph", "topology": "linear"},
            )
        )


def test_v15002_upgrade_adds_reverted_column_and_backfills(
    _alembic_config, tmp_path
):
    cfg, url = _alembic_config

    # Walk up to v15001 (the drift-2 head) FIRST, so the org_graphs table
    # exists WITHOUT the reverted column; seed a legacy row.
    command.upgrade(cfg, "v15001_signature_prompt_version")
    engine = make_engine(url)
    assert "reverted" not in _column_names(engine, "org_graphs")
    _seed_pre_reverted_graph(engine, "g-legacy")
    engine.dispose()

    # Upgrade to v15002 → column added + legacy row back-filled to 0.
    command.upgrade(cfg, "v15002_org_graph_reverted")
    engine = make_engine(url)
    assert "reverted" in _column_names(engine, "org_graphs")
    with engine.begin() as conn:
        val = conn.execute(
            sa.select(org_graphs.c.reverted).where(org_graphs.c.id == "g-legacy")
        ).scalar_one()
    # Back-filled to a falsey not-reverted value (0 / False).
    assert not val
    engine.dispose()


def test_v15002_downgrade_drops_reverted_column(_alembic_config, tmp_path):
    cfg, url = _alembic_config

    command.upgrade(cfg, "v15002_org_graph_reverted")
    engine = make_engine(url)
    assert "reverted" in _column_names(engine, "org_graphs")
    engine.dispose()

    command.downgrade(cfg, "v15001_signature_prompt_version")
    engine = make_engine(url)
    assert "reverted" not in _column_names(engine, "org_graphs")
    engine.dispose()


def test_v15002_round_trip_up_down_up(_alembic_config, tmp_path):
    """The migration must add → drop → re-add cleanly."""
    cfg, url = _alembic_config

    command.upgrade(cfg, "v15002_org_graph_reverted")
    engine = make_engine(url)
    assert "reverted" in _column_names(engine, "org_graphs")
    engine.dispose()

    command.downgrade(cfg, "v15001_signature_prompt_version")
    engine = make_engine(url)
    assert "reverted" not in _column_names(engine, "org_graphs")
    engine.dispose()

    command.upgrade(cfg, "v15002_org_graph_reverted")
    engine = make_engine(url)
    assert "reverted" in _column_names(engine, "org_graphs")
    engine.dispose()
