"""v1.4-m9.1 — Smoke tests for scripts/tools/ post-move.

Fix #4 (Anti-overfit S1.1): the m9 move of 6 Tier-2 scripts
from `scripts/` to `scripts/tools/` broke `Path(__file__).
parent.parent`-based REPO_ROOT resolution in 4 of them, but no
test invoked the scripts so the bug shipped green. This module
imports each moved script and asserts REPO_ROOT resolves to the
ACTUAL repo root, which catches the bug class at test time.

These are import-only smoke tests; they don't invoke the script's
main() (which would require real LLM creds for several of them).
If a future script needs invocation testing, add an integration
test under tests/integration/ with explicit credential gating.
"""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

import pytest


# Truth: the repo root is two parents up from this test file
# (tests/<this>.py → tests/ → repo root). Every script's REPO_ROOT
# constant must resolve to the SAME directory.
_TRUE_REPO_ROOT = Path(__file__).resolve().parent.parent


# Tier-2 scripts with a module-level REPO_ROOT constant.
# (run_multi_trial.py has no REPO_ROOT — it's a CLI driver, not a
# module that reads from the repo. Excluded.)
_SCRIPTS_WITH_REPO_ROOT = [
    "scripts.tools.real_repo_smoke",
    "scripts.tools.backfill_diff_axes",
    "scripts.tools.v08_coverage_settling",
    "scripts.tools.self_mod_attempt",
]


def _import_script_module(dotted: str):
    """Helper: scripts/ isn't a package by default. Add the repo
    root to sys.path so `import scripts.tools.X` resolves."""
    if str(_TRUE_REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(_TRUE_REPO_ROOT))
    return importlib.import_module(dotted)


@pytest.mark.parametrize("dotted", _SCRIPTS_WITH_REPO_ROOT)
def test_moved_script_repo_root_resolves_to_actual_repo_root(dotted):
    """v1.4-m9.1 Fix #1 + Fix #4: every script's REPO_ROOT must
    point at the actual repo root (the parent of `scripts/`), not
    the now-orphan `scripts/` directory."""
    module = _import_script_module(dotted)
    assert hasattr(module, "REPO_ROOT"), (
        f"{dotted} should define a module-level REPO_ROOT constant "
        f"so this smoke test can verify the path math"
    )
    assert module.REPO_ROOT == _TRUE_REPO_ROOT, (
        f"{dotted}.REPO_ROOT={module.REPO_ROOT!r} but the actual "
        f"repo root is {_TRUE_REPO_ROOT!r}. The path math in this "
        f"script probably uses `Path(__file__).parent.parent` and "
        f"needs an extra `.parent` after the v1.4-m9 move into "
        f"scripts/tools/."
    )


def test_self_mod_attempt_target_files_under_scripts_tools():
    """v1.4-m9.1 Fix #1 (generalized v1.5): TASK_TARGET_FILES in
    self_mod_attempt.py must reference paths under the post-move
    scripts/tools/ root (or liquid_org/). The SPECIFIC target file
    migrates over time as each prior task ships (v0.8 was
    dogfood_calibrated.py for --db-path; v1.5 migrated to
    run_multi_trial.py once --db-path/--seed/--quiet etc. shipped).
    The invariant this test protects is the post-move path PREFIX, not
    the specific filename — otherwise the test would break every cycle
    the self-mod target advances."""
    module = _import_script_module("scripts.tools.self_mod_attempt")
    assert hasattr(module, "TASK_TARGET_FILES")
    assert module.TASK_TARGET_FILES, "TASK_TARGET_FILES must not be empty"
    for path in module.TASK_TARGET_FILES:
        assert path.startswith(("scripts/tools/", "liquid_org/")), (
            f"TASK_TARGET_FILES entry {path!r} should live under "
            f"scripts/tools/ or liquid_org/ (post-v1.4-m9 move). "
            f"Pre-move 'scripts/<file>.py' would be an orphan path."
        )


def test_dogfood_calibrated_pyproject_path_resolves_to_real_pyproject():
    """v1.4-m9.1 Fix #1: dogfood_calibrated.py reads
    pyproject.toml relative to its own location. After the m9 move
    that's two parents up (file → tools/ → scripts/ → repo). The
    file must actually exist when computed."""
    module = _import_script_module("scripts.tools.dogfood_calibrated")
    pyproject = module.Path(module.__file__).parent.parent.parent / "pyproject.toml"
    assert pyproject.is_file(), (
        f"computed pyproject path {pyproject!r} doesn't exist; "
        f"path math in dogfood_calibrated.py is wrong after the "
        f"v1.4-m9 move"
    )
