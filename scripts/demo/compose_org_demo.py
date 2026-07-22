#!/usr/bin/env python3
"""Reproducible compose-org demo — narrates the REAL model-free `plan` flow.

Shows liquid-org's differentiator with zero model calls and zero cost:
the SAME task composed two ways against the live pool —

  A. fresh assembly        (--no-reuse): no memory, assembled from seeds
  B. with the evolved pool (default)   : retrieves a PROVEN past org

Every value printed (topology, talent lineup, `reused_from`, pool size)
is read live from `liquid-org plan` + the DB — nothing is hard-coded, so
the demo can never drift from what the tool actually does. ANSI-colored
so it looks right in a terminal AND feeds scripts/demo/ansi_to_svg.py
(or a future vhs/asciinema recording) for README media.

Run:
    uv run python scripts/demo/compose_org_demo.py            # live terminal
    uv run python scripts/demo/compose_org_demo.py | \
        uv run python scripts/demo/ansi_to_svg.py \
            --title "compose-org · liquid-org" > docs/demo/compose-org.svg
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent.parent

# The demo READS the evolved pool (to show real retrieval) but must not
# MUTATE it: every `plan` call persists a graph, so running the demo
# against ./liquid.db would pollute the live pool with ungraded plan-only
# graphs (and trip the self-evolve drift guard). So we run against a
# throwaway COPY of the pool — reuse still fires (the copy has the graded
# corpus), writes land in /tmp, the real DB is untouched.
_SRC_DB = REPO / "liquid.db"
_TMP_DB: Path | None = None


def _demo_db_args() -> list[str]:
    global _TMP_DB
    if not _SRC_DB.exists():
        return []  # no pool yet → plan assembles fresh against DEFAULT_DB
    fd, name = tempfile.mkstemp(prefix="liquid-demo-", suffix=".db")
    os.close(fd)
    shutil.copy2(_SRC_DB, name)
    _TMP_DB = Path(name)
    return ["--db", f"sqlite:///{name}"]

# ANSI palette (a minimal SGR subset ansi_to_svg.py also understands).
R = "\033[0m"
B = "\033[1m"
DIM = "\033[2m"
GRN = "\033[32m"
CYN = "\033[36m"
YEL = "\033[33m"
MAG = "\033[35m"
GRY = "\033[90m"
WHT = "\033[97m"

TASK = (
    "Extract a shared validation helper from three near-duplicate "
    "validators, preserving exact error messages and public signatures"
)


def _plan(db_args: list[str], *extra: str) -> dict:
    """Invoke the REAL `liquid-org plan` (no model call) and return its JSON."""
    out = subprocess.run(
        ["uv", "run", "liquid-org", "plan", TASK, *db_args, *extra],
        cwd=REPO,
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    return json.loads(out)


def _pool_counts(db_url: str) -> tuple[int, int]:
    """(total org graphs, graded) backing the reuse — read live from the DB."""
    code = (
        "import sys;"
        "from liquid_org.store.db import make_engine;"
        "import sqlalchemy as sa;"
        "from liquid_org.orgs.schema import org_graphs as g;"
        "e=make_engine(sys.argv[1]);"
        "c=e.connect();"
        "n=c.execute(sa.select(sa.func.count()).select_from(g)).scalar();"
        "k=c.execute(sa.select(sa.func.count()).select_from(g)"
        ".where(g.c.raw_outcome.isnot(None))).scalar();"
        "print(n, k)"
    )
    out = subprocess.run(
        ["uv", "run", "python3", "-c", code, db_url],
        cwd=REPO,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.split()
    return int(out[0]), int(out[1])


def _linear_order(plan: dict) -> list[str]:
    """Talent node labels in pipeline order (by ordinal)."""
    return [s["node_label"] for s in sorted(plan["steps"], key=lambda s: s["ordinal"])]


def main() -> None:
    db_args = _demo_db_args()
    db_url = db_args[1] if db_args else "sqlite:///./liquid.db"
    try:
        fresh = _plan(db_args, "--no-reuse")
        pool = _plan(db_args)
        total, graded = _pool_counts(db_url)
    finally:
        if _TMP_DB is not None:
            for p in _TMP_DB.parent.glob(_TMP_DB.name + "*"):
                p.unlink(missing_ok=True)

    fresh_talents = " · ".join(_linear_order(fresh))
    pool_talents = " → ".join(_linear_order(pool))
    sig = pool["signature"]
    reused = pool.get("reused_from")
    bar = "─" * 70

    P = print
    P()
    P(f"{B}{WHT}  compose-org{R}{GRY} — agent teams as evolving, retrievable data{R}")
    P()
    P(f"{GRN}$ liquid-org plan {R}{DIM}\"Extract a shared validation helper from three{R}")
    P(f"{DIM}                   near-duplicate validators …\"{R}")
    P()
    P(f"  {GRY}task signature{R}")
    P(f"    decision_depth   {CYN}{sig['decision_depth']}{R}")
    P(f"    output_modality  {CYN}{sig['output_modality']}{R}")
    P()
    P(f"{GRY}{bar}{R}")
    P(f"  {B}A · fresh assembly{R}{GRY}  (--no-reuse — no memory){R}")
    P(f"    topology   {YEL}{fresh['topology']}{R}   {GRY}{len(fresh['steps'])} talents{R}")
    P(f"    {fresh_talents}")
    P()
    P(f"  {B}B · with the evolved pool{R}{GRY}  ({graded} graded orgs of {total}){R}")
    if reused:
        P(f"    {GRN}✓ retrieved a proven org{R}   {GRY}reused_from{R} {MAG}{reused}{R}")
    P(f"    topology   {YEL}{pool['topology']}{R}   {GRY}{len(pool['steps'])} talents{R}"
      f"   {GRY}← leaner team that scored well{R}")
    P(f"    {pool_talents}")
    P(f"{GRY}{bar}{R}")
    P()
    P(f"  {WHT}you (Claude) run the org as INDEPENDENT subagents — one per talent —{R}")
    P(f"  {WHT}then grade + record the result, so the pool keeps learning.{R}")
    P()
    P(f"  {GRN}no model call{R}{GRY} · {R}{GRN}no API key{R}{GRY} · {R}{GRN}deterministic{R}")
    P()


if __name__ == "__main__":
    main()
