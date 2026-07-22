"""v0.9.1 — SQLite pragma sanity tests.

Confirms make_engine() applies the concurrency-safety pragmas
(WAL + busy_timeout) the v0.9.1 quick-win bundle added per
Resilience reviewer P0. Without these, concurrent
`dogfood_calibrated.py` + `real_repo_dogfood.py` invocations
(which the AND-quorum tells operators to run) collide on
`database is locked`.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

from liquid_org.store.db import create_all, make_engine


def test_wal_journal_mode_active_on_file_db():
    """v0.9.1 cross-cited #3: file-backed SQLite engines must set
    journal_mode=WAL. In-memory engines can't use WAL (no .wal file
    sidecar possible), so we test against a tempfile DB."""
    with tempfile.TemporaryDirectory() as tmp:
        url = f"sqlite:///{Path(tmp) / 'wal-test.db'}"
        engine = make_engine(url)
        try:
            create_all(engine)
            with engine.connect() as conn:
                mode = conn.exec_driver_sql("PRAGMA journal_mode").scalar()
            assert mode.lower() == "wal", (
                f"expected journal_mode=WAL for file-backed SQLite; "
                f"got {mode!r}. Without WAL, concurrent dogfood + "
                f"self_evolve writers collide on `database is locked` "
                f"and the 5%% drift gate trips on partial commits."
            )
        finally:
            engine.dispose()


def test_foreign_keys_enabled():
    """Pre-v0.9.1 contract preserved: FK constraints must be
    enforced (SQLite defaults to OFF; we explicitly turn them on)."""
    engine = make_engine("sqlite:///:memory:")
    with engine.connect() as conn:
        fk = conn.exec_driver_sql("PRAGMA foreign_keys").scalar()
    assert fk == 1


def test_busy_timeout_set_to_30s():
    """v0.9.1: busy_timeout long enough to span typical write
    transactions. 30s is generous but safe — the alternative
    (instant `database is locked` errors on contention) is worse."""
    engine = make_engine("sqlite:///:memory:")
    with engine.connect() as conn:
        timeout = conn.exec_driver_sql("PRAGMA busy_timeout").scalar()
    assert timeout == 30_000


def test_synchronous_mode_normal():
    """v0.9.1: synchronous=NORMAL is the WAL-safe trade-off.
    Default FULL is for single-writer durability and is
    unnecessarily slow for our access pattern."""
    with tempfile.TemporaryDirectory() as tmp:
        url = f"sqlite:///{Path(tmp) / 'sync-test.db'}"
        engine = make_engine(url)
        try:
            with engine.connect() as conn:
                sync = conn.exec_driver_sql("PRAGMA synchronous").scalar()
            # NORMAL = 1
            assert sync == 1
        finally:
            engine.dispose()
