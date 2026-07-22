"""v1.5 ANTI-OVERFIT-2 — prototype pre-flight diversity guard tests.

`scripts/tools/self_mod_attempt.py` adds a pre-flight call to
`check_self_mod_shape_diversity` that refuses to run a new self-mod
cycle when the last K rows are shape-monoculture. The operator
opts in to bypass the guard via `--bootstrap`.

These tests monkeypatch the diversity helper to make the prototype's
control flow observable without hitting the live DB. We also stub
`run_self_mod_attempt` to prove the cycle is (or is not) invoked.
"""

from __future__ import annotations

import sys
from types import SimpleNamespace

import pytest


@pytest.fixture
def _patched_self_mod_attempt(monkeypatch):
    """Patch out the heavy pieces of `self_mod_attempt.main` so the
    pre-flight control flow can be tested in isolation.

      * `make_engine` / `create_all` / `seed_talents_into` — no-op.
      * `run_self_mod_attempt` — records its call and returns a stub
        result; the test asserts whether or not it was invoked.
      * `check_self_mod_shape_diversity` — returns whatever the test
        wires; this is the guard the prototype reads.
    """
    import scripts.tools.self_mod_attempt as smod

    invocations: list[dict] = []

    def _fake_run_self_mod_attempt(*args, **kwargs):
        invocations.append({"args": args, "kwargs": kwargs})
        return SimpleNamespace(
            task_key="stub",
            skipped=False,
            skip_reason=None,
            graph_id="g-stub",
            branch_name="selfdev/stub",
            worktree_path=None,
            tests_passed=True,
            allowlist_ok=True,
            off_allowlist_files=(),
            coverage_policy="auto",
            judge_verdict=None,
            warnings=(),
            duration_s=0.1,
            merged=False,
            merged_sha=None,
            failure_reason=None,
        )

    monkeypatch.setattr(smod, "make_engine", lambda *a, **k: object())
    monkeypatch.setattr(smod, "create_all", lambda *a, **k: None)
    monkeypatch.setattr(smod, "seed_talents_into", lambda *a, **k: None)
    monkeypatch.setattr(smod, "run_self_mod_attempt", _fake_run_self_mod_attempt)

    return smod, invocations


def test_diversity_preflight_blocks_cycle_without_bootstrap(
    _patched_self_mod_attempt, monkeypatch, capsys
):
    """When `check_self_mod_shape_diversity` returns (False, reason),
    the prototype must (a) print the reason to stderr, (b) exit
    cleanly without invoking the cycle, and (c) not crash."""
    smod, invocations = _patched_self_mod_attempt

    def _refuse(engine, **kwargs):
        return False, "self_mod shape monoculture: pass --bootstrap to override"

    monkeypatch.setattr(
        "liquid_org.feedback.quorum.check_self_mod_shape_diversity",
        _refuse,
    )

    # No --bootstrap flag → cycle must NOT be invoked.
    monkeypatch.setattr(sys, "argv", ["self_mod_attempt.py"])
    exit_code = smod.main()

    assert exit_code in (0, 2), (
        f"refusal should exit cleanly (0 or 2 with stderr); got {exit_code}"
    )
    assert invocations == [], (
        f"cycle was invoked despite the diversity refusal; "
        f"got {len(invocations)} invocation(s)"
    )
    captured = capsys.readouterr()
    assert (
        "monoculture" in captured.err.lower()
        or "REFUSING" in captured.err
    ), f"stderr should explain the refusal; got: {captured.err!r}"


def test_diversity_preflight_allows_cycle_with_bootstrap(
    _patched_self_mod_attempt, monkeypatch, capsys
):
    """`--bootstrap` overrides the guard — the cycle proceeds even
    when shape diversity is refused, and the prototype prints a
    WARN line so the override is auditable."""
    smod, invocations = _patched_self_mod_attempt

    def _refuse(engine, **kwargs):
        return False, "self_mod shape monoculture (test fixture)"

    monkeypatch.setattr(
        "liquid_org.feedback.quorum.check_self_mod_shape_diversity",
        _refuse,
    )

    monkeypatch.setattr(sys, "argv", ["self_mod_attempt.py", "--bootstrap"])
    exit_code = smod.main()

    assert exit_code == 0
    assert len(invocations) == 1, (
        f"--bootstrap should let the cycle proceed; got "
        f"{len(invocations)} invocation(s)"
    )
    captured = capsys.readouterr()
    assert "WARN" in captured.err, (
        f"--bootstrap path should print a WARN line to stderr; "
        f"got: {captured.err!r}"
    )


def test_diversity_preflight_proceeds_on_diverse_history(
    _patched_self_mod_attempt, monkeypatch, capsys
):
    """When `check_self_mod_shape_diversity` returns (True, _) the
    cycle runs as normal (no WARN, no refusal, no flag needed)."""
    smod, invocations = _patched_self_mod_attempt

    def _pass(engine, **kwargs):
        return True, "diverse"

    monkeypatch.setattr(
        "liquid_org.feedback.quorum.check_self_mod_shape_diversity",
        _pass,
    )

    monkeypatch.setattr(sys, "argv", ["self_mod_attempt.py"])
    exit_code = smod.main()

    assert exit_code == 0
    assert len(invocations) == 1
    captured = capsys.readouterr()
    assert "REFUSING" not in captured.err
    assert "WARN" not in captured.err
