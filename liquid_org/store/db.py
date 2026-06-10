"""SQLAlchemy engine + shared metadata.

External SQLite owns the Talent Pool and Org Graph Store. LangGraph's
checkpointer is per-thread and is intentionally NOT used as the cross-task
registry — see plan decision #1.
"""

from __future__ import annotations

import sqlalchemy as sa
from sqlalchemy.engine import Engine

DEFAULT_DB_URL = "sqlite:///./liquid.db"

metadata = sa.MetaData()


def _sqlite_on_connect(dbapi_conn, _connection_record) -> None:
    """v0.9.1 (Resilience reviewer P0 cross-cited #3): SQLite
    concurrency setup. `dogfood_calibrated.py` + `real_repo_dogfood.py`
    + `self_evolve_loop.py` are the THREE scripts the AND-quorum tells
    operators to run concurrently to keep the diversity invariant
    fresh — so concurrent writes are the documented happy path. Without
    WAL + busy_timeout the second writer hits `database is locked`
    instantly, the artifact lands on disk while the DB INSERT rolls
    back, and the 5% artifact↔DB drift gate trips on the next
    self_evolve invocation.

    PRAGMA values:
      - foreign_keys=ON          (always — pre-v0.9.1 default)
      - journal_mode=WAL         (writers + readers don't block each
                                  other; readers see snapshot)
      - synchronous=NORMAL       (WAL-safe; default FULL is for
                                  single-writer durability and is
                                  unnecessarily slow for our access
                                  pattern)
      - busy_timeout=30000       (30s wait on locked db before raising
                                  OperationalError; long enough to
                                  span typical write transactions)

    Set in a connect-event listener so every new connection (including
    pooled ones) gets the same hardening.
    """
    cur = dbapi_conn.cursor()
    try:
        cur.execute("PRAGMA foreign_keys=ON")
        cur.execute("PRAGMA journal_mode=WAL")
        cur.execute("PRAGMA synchronous=NORMAL")
        cur.execute("PRAGMA busy_timeout=30000")
    finally:
        cur.close()


def make_engine(url: str = DEFAULT_DB_URL) -> Engine:
    engine = sa.create_engine(url, future=True)
    if url.startswith("sqlite"):
        sa.event.listen(engine, "connect", _sqlite_on_connect)
    return engine


def create_all(engine: Engine) -> None:
    # Trigger imports so tables register on the shared metadata.
    from liquid_org.talents import schema as _t  # noqa: F401
    from liquid_org.orgs import schema as _o  # noqa: F401
    # v1.3-m1: candidate buffer tables for reflector + inventor
    # output persistence (per `references/hermes_synthesis.md`
    # architectural-gap finding).
    from liquid_org.feedback import (  # noqa: F401
        candidate_buffer_schema as _cb,
    )
    # v1.5 AutoScientists-import-2: dead-end registry table. Importing
    # registers the Table on the shared metadata so `create_all` makes
    # it alongside the v15003 migration (schema parity). Inert until
    # LIQUID_DEAD_END_REGISTRY=1.
    from liquid_org.feedback import (  # noqa: F401
        dead_end_schema as _de,
    )

    metadata.create_all(engine)

    # v0.6: FTS5 virtual table for the BM25 cascade. Lives outside Alembic's
    # MetaData (FTS5 isn't a vanilla table), so create_all calls into the
    # store/fts_index helper. No-op on non-SQLite engines.
    from liquid_org.store.fts_index import create_fts_table

    create_fts_table(engine)
