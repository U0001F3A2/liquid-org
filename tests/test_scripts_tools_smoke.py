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


def test_self_mod_attempt_bridge_constructs_judge_seam(monkeypatch, capsys):
    """v1.5 drift-1: under --use-claude-code, the prototype must build
    all FIVE bridge seams (llm_factory, signature_client, matcher_client,
    signature_cache, judge_client). drift-1 was a missing 5th seam — the
    judge_client — that 401'd at the merge gate on the first auto-merge
    cycle. This smoke pins the seam-construction shape so a future
    refactor that drops the judge_client back to a default cannot ship
    silently."""
    module = _import_script_module("scripts.tools.self_mod_attempt")

    # Track every ClaudeCodeCaller construction. The bridge contract
    # requires AT LEAST 3 of them (signature, matcher-as-alias-or-new,
    # judge) — in the current impl signature and matcher SHARE one
    # instance, so we expect exactly 2 constructions: one shared
    # signature/matcher, one judge. Pin "judge is built" by counting.
    constructions: list[dict] = []
    from liquid_org.composition import llm as llm_mod

    real_init = llm_mod.ClaudeCodeCaller.__init__

    def _track_init(self, *args, **kwargs):
        constructions.append(
            {
                "args": args,
                "json_only": kwargs.get("json_only"),
                "model": kwargs.get("model"),
            }
        )
        real_init(self, *args, **kwargs)

    monkeypatch.setattr(llm_mod.ClaudeCodeCaller, "__init__", _track_init)

    # Forbid AnthropicCaller construction during the bridge path. drift-1
    # was exactly this leakage; a regression would re-introduce it.
    def _no_sdk(*_a, **_kw):
        raise RuntimeError(
            "bridge contract violated: AnthropicCaller built under "
            "--use-claude-code"
        )

    monkeypatch.setattr(llm_mod.AnthropicCaller, "__init__", _no_sdk)

    # Short-circuit the prototype right after the seam-construction block —
    # we don't want to spin up a real worktree / pytest run / LLM call.
    # v1.5 anti-overfit-3: the prototype now delegates the cycle to
    # `run_self_mod_attempt`, so the seam block executes between
    # `seed_talents_into(engine)` and the `run_self_mod_attempt(...)`
    # call. Raising inside `run_self_mod_attempt` cleanly halts after
    # every seam has been constructed AND threaded through to the
    # delegated production cycle (which is exactly what we want to
    # observe).
    class _Stop(BaseException):
        pass

    def _stop_after_seams(*_a, **_kw):
        raise _Stop()

    # Stub the DB-touching pre-seam calls so the test stays offline.
    monkeypatch.setattr(module, "make_engine", lambda *_a, **_kw: object())
    monkeypatch.setattr(module, "create_all", lambda *_a, **_kw: None)
    monkeypatch.setattr(module, "seed_talents_into", lambda *_a, **_kw: None)
    # Trip after seam construction. The prototype now delegates to
    # `run_self_mod_attempt` (anti-overfit-3); halt there so we don't
    # spin up worktrees / pytest / LLM calls.
    monkeypatch.setattr(module, "run_self_mod_attempt", _stop_after_seams)
    # The prototype also activates the judge module's bridge-mode hook
    # under --use-claude-code (anti-overfit-3 defense-in-depth). Stub
    # `set_bridge_mode` so the test does not leave module-level judge
    # state set after teardown.
    from liquid_org.eval import judge as judge_mod
    monkeypatch.setattr(judge_mod, "set_bridge_mode", lambda *a, **kw: None)
    monkeypatch.setattr(sys, "argv", ["self_mod_attempt", "--use-claude-code"])

    with pytest.raises(_Stop):
        module.main()

    capsys.readouterr()  # discard banner output

    # Bridge constructed at least one ClaudeCodeCaller (signature/matcher)
    # AND a separate judge_client instance. Today we expect 2 total
    # constructions (shared signature/matcher + judge); allow >=2 to
    # accommodate future refactors that may split signature and matcher.
    assert len(constructions) >= 2, (
        f"drift-1 regression: expected at least 2 ClaudeCodeCaller "
        f"constructions (signature/matcher + judge) under "
        f"--use-claude-code; got {len(constructions)}: {constructions!r}"
    )
    # All bridge-path callers should be json_only=True for parseable
    # responses (signature, matcher, judge all parse JSON output).
    json_only_count = sum(
        1 for c in constructions if c.get("json_only") is True
    )
    assert json_only_count >= 2, (
        f"drift-1 regression: bridge callers should be json_only=True; "
        f"got {constructions!r}"
    )
