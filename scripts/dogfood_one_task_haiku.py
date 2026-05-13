"""Same as dogfood_one_task.py but forces every talent to use Haiku.

Diagnostic: if the regular dogfood hits 429 rate limits with mixed
models (Opus planner, Sonnet reader/proposer, Haiku runner/auditor),
running the same task entirely on Haiku tells us whether the limit is
model-specific (Opus quota) or general (any rapid sequence).

Usage:
    uv run python scripts/dogfood_one_task_haiku.py
"""

from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path

from liquid_org.composition.llm import AnthropicCaller
from liquid_org.dogfood import run_one_dogfood_task
from liquid_org.store.db import DEFAULT_DB_URL, create_all, make_engine
from liquid_org.talents.seeds import seed_talents_into


def _bootstrap(repo: Path) -> None:
    repo.mkdir(parents=True, exist_ok=True)
    (repo / "math_pkg.py").write_text(
        "def add(x, y):\n    return x+y\n\ndef sub(x, y):\n    return x-y\n"
    )
    (repo / "test_math.py").write_text(
        "from math_pkg import add, sub\n\n"
        "def test_add():\n    assert add(2, 3) == 5\n\n"
        "def test_sub():\n    assert sub(5, 3) == 2\n"
    )
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    subprocess.run(["git", "add", "-A"], cwd=repo, check=True)
    subprocess.run(
        ["git", "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-q", "-m", "init"],
        cwd=repo,
        check=True,
    )


def haiku_factory(talent):
    """Force Haiku regardless of the talent's model_preference."""
    return AnthropicCaller(model="claude-haiku-4-5-20251001")


def main() -> None:
    task = (
        sys.argv[1]
        if len(sys.argv) > 1
        else "Add spaces around binary operators in math_pkg.py (x+y -> x + y). Preserve all signatures."
    )

    engine = make_engine(DEFAULT_DB_URL)
    create_all(engine)
    seed_talents_into(engine)

    with tempfile.TemporaryDirectory(prefix="liquid-dogfood-haiku-") as tmp:
        repo = Path(tmp) / "repo"
        _bootstrap(repo)
        print(f"repo: {repo}")
        print(f"task: {task}")
        print("model: claude-haiku-4-5-20251001 (forced for all talents)")
        print()

        result = run_one_dogfood_task(
            task,
            repo,
            engine=engine,
            llm_factory=haiku_factory,
        )

        print(f"graph_id:              {result.graph_id}")
        print(f"signature:             {result.signature}")
        print(f"proposer emitted diff: {result.proposer_emitted_diff}")
        print(f"apply ok:              {result.apply_ok}  ({result.apply_message})")
        print(f"pytest ok:             {result.pytest_ok}")
        print(f"ruff ok:               {result.ruff_ok}")
        print(f"normalized z-scores:   {result.normalized}")
        print()
        print("=" * 70)
        print("PER-TALENT OUTPUTS (what each persona actually said)")
        print("=" * 70)
        for msg in result.state_messages:
            print(f"\n--- {msg['node_label']} ({msg['talent_id']}) ---")
            print(msg["content"])


if __name__ == "__main__":
    main()
