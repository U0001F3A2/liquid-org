"""Initialize the local liquid.db with seed talents.

Run once after `alembic upgrade head`, or any time you want to reset the pool.

Usage:
    uv run python scripts/seed_db.py
"""

from __future__ import annotations

from liquid_org.store.db import DEFAULT_DB_URL, make_engine
from liquid_org.talents.seeds import seed_talents_into


def main() -> None:
    engine = make_engine(DEFAULT_DB_URL)
    inserted = seed_talents_into(engine)
    print(f"inserted {inserted} talent(s) into {DEFAULT_DB_URL}")


if __name__ == "__main__":
    main()
