"""v1.5 ANTI-OVERFIT-1 — pin that `scripts/self_evolve_loop.py`
constructs its 5-seam set via the shared
`liquid_org.composition.bridge.build_claude_code_seams` helper, not
an inline duplicate.

Drift-1 landed an inline 5-seam block here. Anti-overfit-1 collapses
the duplication into the helper so adding a new seam (e.g. a future
mutator_client) lands in one place. A regression that re-inlines the
construction would silently re-open the drift surface this test
guards against.
"""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

import pytest


_TRUE_REPO_ROOT = Path(__file__).resolve().parent.parent


def _import_script_module(dotted: str):
    if str(_TRUE_REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(_TRUE_REPO_ROOT))
    return importlib.import_module(dotted)


def test_self_evolve_loop_uses_bridge_helper_under_use_claude_code(monkeypatch):
    """When --use-claude-code is set, self_evolve_loop.py must call
    `build_claude_code_seams` exactly once during main()."""
    module = _import_script_module("scripts.self_evolve_loop")

    bridge_calls: list[str] = []

    from liquid_org.composition import bridge as bridge_mod

    real_build = bridge_mod.build_claude_code_seams

    def _spy_build(model: str = "opus"):
        bridge_calls.append(model)
        return real_build(model)

    monkeypatch.setattr(bridge_mod, "build_claude_code_seams", _spy_build)

    # Halt the loop AFTER the seam-construction block runs. The block
    # lives between drift-detection / quorum checks (skipped via
    # --allow-stale-external) and the main while-loop. Replacing
    # `run_self_mod_attempt` is the cleanest tripwire — by the time the
    # loop calls it the seams have already been built.
    class _Stop(BaseException):
        pass

    def _stop_after_seams(*_a, **_kw):
        raise _Stop()

    monkeypatch.setattr(module, "run_self_mod_attempt", _stop_after_seams)

    # Stub the DB-touching pre-loop calls so the test stays offline.
    monkeypatch.setattr(module, "make_engine", lambda *_a, **_kw: object())
    monkeypatch.setattr(module, "create_all", lambda *_a, **_kw: None)
    monkeypatch.setattr(module, "seed_talents_into", lambda *_a, **_kw: None)
    # Bypass the drift + recency quorum checks (they need a real engine).
    monkeypatch.setattr(
        module, "_check_artifact_db_drift",
        lambda _engine: (True, "stubbed-ok"),
    )
    # Force a predicate-miss so the loop picks the first task and reaches
    # run_self_mod_attempt (which is our trap).
    # The TASKS list is module-level; ensure at least one task has a
    # predicate that returns False so the loop enters its body.
    from liquid_org.orchestration.self_mod import SelfModTask
    monkeypatch.setattr(
        module, "TASKS",
        [
            SelfModTask(
                key="stub-task",
                description="stub for bridge-helper test",
                target_files=("scripts/tools/run_multi_trial.py",),
                predicate=lambda _root: False,
            ),
        ],
    )

    # --allow-stale-external bypasses the recency check (test stays offline);
    # --use-claude-code triggers the seam construction we're pinning.
    monkeypatch.setattr(sys, "argv", [
        "self_evolve_loop",
        "--use-claude-code",
        "--allow-stale-external",
        "--max-attempts", "1",
        "--sleep", "0",
    ])

    with pytest.raises(_Stop):
        module.main()

    assert bridge_calls == ["opus"], (
        f"self_evolve_loop --use-claude-code must call "
        f"build_claude_code_seams('opus') exactly once; got {bridge_calls!r}"
    )


def test_self_evolve_loop_default_path_does_not_call_bridge_helper(monkeypatch):
    """Without --use-claude-code, build_claude_code_seams must NOT be
    invoked. Pin so a future refactor doesn't accidentally make the
    helper a hot path for the default flow."""
    module = _import_script_module("scripts.self_evolve_loop")

    from liquid_org.composition import bridge as bridge_mod

    def _no_bridge(*_a, **_kw):
        raise RuntimeError(
            "default path called build_claude_code_seams — anti-overfit-1 "
            "contract violation"
        )

    monkeypatch.setattr(bridge_mod, "build_claude_code_seams", _no_bridge)

    class _Stop(BaseException):
        pass

    def _stop_after_seams(*_a, **_kw):
        raise _Stop()

    monkeypatch.setattr(module, "run_self_mod_attempt", _stop_after_seams)
    monkeypatch.setattr(module, "make_engine", lambda *_a, **_kw: object())
    monkeypatch.setattr(module, "create_all", lambda *_a, **_kw: None)
    monkeypatch.setattr(module, "seed_talents_into", lambda *_a, **_kw: None)
    monkeypatch.setattr(
        module, "_check_artifact_db_drift",
        lambda _engine: (True, "stubbed-ok"),
    )
    from liquid_org.orchestration.self_mod import SelfModTask
    monkeypatch.setattr(
        module, "TASKS",
        [
            SelfModTask(
                key="stub-task",
                description="stub for default-path test",
                target_files=("scripts/tools/run_multi_trial.py",),
                predicate=lambda _root: False,
            ),
        ],
    )

    monkeypatch.setattr(sys, "argv", [
        "self_evolve_loop",
        "--allow-stale-external",
        "--max-attempts", "1",
        "--sleep", "0",
    ])

    with pytest.raises(_Stop):
        module.main()
