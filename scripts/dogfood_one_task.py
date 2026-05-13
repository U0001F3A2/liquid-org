"""Run one real dogfood task against a fresh tmp repo.

Bootstraps a small Python repo (one module + one test), runs the orchestrator
with real Claude, applies the proposer's diff, grades, and records.

Requires `ANTHROPIC_API_KEY` or `ANTHROPIC_AUTH_TOKEN` in the environment.

Usage:
    uv run python scripts/dogfood_one_task.py
    uv run python scripts/dogfood_one_task.py "Refactor the add function to use type hints"

After running, peek at the DB:
    sqlite3 liquid.db "SELECT id, json_extract(raw_outcome, '$.axes.composite') FROM org_graphs"
"""

from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path

from liquid_org.dogfood import run_one_dogfood_task
from liquid_org.store.db import DEFAULT_DB_URL, create_all, make_engine
from liquid_org.talents.seeds import seed_talents_into


def _bootstrap_demo_repo(repo: Path) -> None:
    repo.mkdir(parents=True, exist_ok=True)
    (repo / "math_pkg.py").write_text("def add(x, y):\n    return x+y\n\ndef sub(x, y):\n    return x-y\n")
    (repo / "test_math.py").write_text(
        "from math_pkg import add, sub\n\n"
        "def test_add():\n    assert add(2, 3) == 5\n\n"
        "def test_sub():\n    assert sub(5, 3) == 2\n"
    )
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    subprocess.run(["git", "add", "-A"], cwd=repo, check=True)
    subprocess.run(
        [
            "git",
            "-c",
            "user.email=dogfood@local",
            "-c",
            "user.name=dogfood",
            "commit",
            "-q",
            "-m",
            "initial",
        ],
        cwd=repo,
        check=True,
    )


def main() -> None:
    task = (
        sys.argv[1]
        if len(sys.argv) > 1
        else "Add spaces around binary operators in math_pkg.py "
        "(e.g. `x+y` -> `x + y`). Preserve all public signatures."
    )

    engine = make_engine(DEFAULT_DB_URL)
    create_all(engine)
    inserted = seed_talents_into(engine)
    if inserted:
        print(f"seeded {inserted} talents into {DEFAULT_DB_URL}")

    with tempfile.TemporaryDirectory(prefix="liquid-dogfood-") as tmp:
        repo = Path(tmp) / "repo"
        _bootstrap_demo_repo(repo)
        print(f"bootstrapped repo at {repo}")
        print(f"task: {task}")
        print()

        result = run_one_dogfood_task(task, repo, engine=engine)

        print(f"graph_id:              {result.graph_id}")
        print(f"signature:             {result.signature}")
        print(f"proposer emitted diff: {result.proposer_emitted_diff}")
        print(f"apply ok:              {result.apply_ok}  ({result.apply_message})")
        print(f"pytest ok:             {result.pytest_ok}")
        print(f"ruff ok:               {result.ruff_ok}")
        print(f"ast_validation:        {result.ast_validation}")
        print(f"normalized z-scores:   {result.normalized}")


if __name__ == "__main__":
    main()
