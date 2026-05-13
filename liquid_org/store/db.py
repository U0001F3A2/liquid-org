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


def make_engine(url: str = DEFAULT_DB_URL) -> Engine:
    engine = sa.create_engine(url, future=True)
    if url.startswith("sqlite"):
        sa.event.listen(
            engine,
            "connect",
            lambda dbapi_conn, _: dbapi_conn.execute("PRAGMA foreign_keys=ON"),
        )
    return engine


def create_all(engine: Engine) -> None:
    # Trigger imports so tables register on the shared metadata.
    from liquid_org.talents import schema as _t  # noqa: F401
    from liquid_org.orgs import schema as _o  # noqa: F401

    metadata.create_all(engine)
