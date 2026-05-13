"""Multi-trial dogfood: 2 tasks × 2 modes (retrieval ON/OFF) × N trials.

This is the v0.1 primary-metric harness. It loops the dogfood pipeline over
a fixed task set, alternating retrieval modes, accumulating outcomes in the
shared store. Each trial gets a fresh tmp git repo (so the proposer is
always patching the same starting state for that task).

Defaults to N=2 trials/cell (8 runs total) for an initial validation. Bump
trials_per_cell to 5 once you trust the harness — that matches the
pre_registration.md spec for paired t-test power.

Run:
    uv run python scripts/run_multi_trial.py
    uv run python scripts/run_multi_trial.py 5   # full pre-registered N
"""

from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path

from liquid_org.dogfood import (
    DogfoodTask,
    cell_summary,
    run_multi_trial,
    trial_records_to_table,
)
from liquid_org.store.db import DEFAULT_DB_URL, create_all, make_engine
from liquid_org.talents.seeds import seed_talents_into


# ---------------------------------------------------------------------------
# Task definitions
# ---------------------------------------------------------------------------


def _git_init(repo: Path) -> None:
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


def _bootstrap_math_repo(repo: Path) -> None:
    """Two small functions, no spacing around operators, two passing tests."""
    repo.mkdir(parents=True, exist_ok=True)
    (repo / "math_pkg.py").write_text(
        "def add(x, y):\n    return x+y\n\ndef sub(x, y):\n    return x-y\n"
    )
    (repo / "test_math.py").write_text(
        "from math_pkg import add, sub\n\n"
        "def test_add():\n    assert add(2, 3) == 5\n\n"
        "def test_sub():\n    assert sub(5, 3) == 2\n"
    )
    _git_init(repo)


def _bootstrap_validator_repo(repo: Path) -> None:
    """A small validator function with one passing test."""
    repo.mkdir(parents=True, exist_ok=True)
    (repo / "validator.py").write_text(
        "def is_positive(n):\n"
        "    if n>0:\n"
        "        return True\n"
        "    return False\n"
    )
    (repo / "test_validator.py").write_text(
        "from validator import is_positive\n\n"
        "def test_positive():\n"
        "    assert is_positive(5) is True\n\n"
        "def test_zero():\n"
        "    assert is_positive(0) is False\n"
    )
    _git_init(repo)


TASKS: list[DogfoodTask] = [
    DogfoodTask(
        key="spaces",
        description=(
            "Add spaces around binary operators in math_pkg.py "
            "(e.g. `x+y` -> `x + y`). Preserve all public signatures."
        ),
        bootstrap=_bootstrap_math_repo,
    ),
    DogfoodTask(
        key="early-return",
        description=(
            "Refactor validator.py::is_positive to a single-line return statement "
            "(e.g. `return n > 0`). Preserve the function signature."
        ),
        bootstrap=_bootstrap_validator_repo,
    ),
]


def main() -> None:
    trials_per_cell = int(sys.argv[1]) if len(sys.argv) > 1 else 2

    engine = make_engine(DEFAULT_DB_URL)
    create_all(engine)
    inserted = seed_talents_into(engine)
    if inserted:
        print(f"seeded {inserted} talents")

    with tempfile.TemporaryDirectory(prefix="liquid-multitrial-") as tmp:
        repos_dir = Path(tmp)
        print(
            f"running {len(TASKS)} tasks × 2 modes × {trials_per_cell} trials = "
            f"{len(TASKS) * 2 * trials_per_cell} cells"
        )
        print(f"trial repos: {repos_dir}")
        print()

        records = run_multi_trial(
            TASKS,
            engine=engine,
            repos_dir=repos_dir,
            trials_per_cell=trials_per_cell,
        )

    print(trial_records_to_table(records))
    print()
    print("=== cell summary ===")
    summary = cell_summary(records)
    for task_key, modes in summary.items():
        on = modes.get("on", {})
        off = modes.get("off", {})
        print(
            f"{task_key:<14}  ON  apply={on.get('apply_rate','-'):>4}  "
            f"mean_raw={on.get('mean_raw_composite','-')}  |  "
            f"OFF apply={off.get('apply_rate','-'):>4}  "
            f"mean_raw={off.get('mean_raw_composite','-')}"
        )
    print()
    print(f"persisted to {DEFAULT_DB_URL}")


if __name__ == "__main__":
    main()
