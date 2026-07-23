"""v1.5 GOODHART-1 — real ruff in the self-mod cycle + composite honesty.

Pre-goodhart-1, `run_self_mod_attempt` aliased `ruff_ok = tests_passed`
when it built the `GraderResult` (self_mod.py:656-666 — see design notes
v1.5 adversarial bundle). Combined with `ast_validation={}` collapsing
to a vacuous 1.0 inside `_ast_score`, every pytest-passing self-mod
recorded composite=(1+1+1)/3=1.0 — structurally pinned, not measured.
The matcher then learned to reuse those rows as if they had survived a
real lint gate.

The fix has two parts (this file tests them together):

  1. self_mod.py invokes ruff for real on the post-apply worktree and
     surfaces `ruff_ok` + `ruff_violations` into the GraderResult.
  2. axes.py's `_ast_score` is task_class-aware — empty validation
     returns None for `task_class="self_mod"` (instead of 1.0), and
     `grader_result_to_axes` propagates that None through `composite`
     and `composite_fine_grained`.

We exercise the integration end-to-end against a fresh worktree on
disk (`tmp_path`) so the real ruff binary runs. The orchestrator and
remote git operations are stubbed; the proposer's diff is applied
manually before invoking the worktree path so we deterministically
control what ruff sees.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

from liquid_org.eval.grader import GraderResult
from liquid_org.feedback.recorder.axes import grader_result_to_axes
from liquid_org.orchestration import self_mod as sm
from liquid_org.orchestrator import _passed_all_axes


# ---------------------------------------------------------------------------
# Worktree fixture — a real on-disk repo with a stub `tests/` dir so
# the pytest-in-worktree step succeeds trivially.
# ---------------------------------------------------------------------------


def _make_repo(tmp_path: Path) -> Path:
    """Build a minimal repo-shaped directory tree for ruff to lint
    and for `_run_pytest_in` to find a passing test. No git init —
    the self-mod cycle's git operations are stubbed.
    """
    repo = tmp_path / "repo"
    repo.mkdir()
    pkg = repo / "liquid_org"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("")
    (pkg / "ok_module.py").write_text(
        '"""A small module that ruff already accepts."""\n\n'
        "def add(a: int, b: int) -> int:\n"
        "    return a + b\n"
    )
    tests = repo / "tests"
    tests.mkdir()
    (tests / "test_smoke.py").write_text(
        "def test_truthy():\n"
        "    assert True\n"
    )
    # Empty pyproject so ruff uses defaults (matches the live repo's
    # ruff-clean baseline).
    (repo / "pyproject.toml").write_text(
        "[tool.ruff]\nline-length = 100\n"
    )
    return repo


# ---------------------------------------------------------------------------
# Pipeline stubs — bypass git / orchestrator so the real ruff path is the
# load-bearing seam under test.
# ---------------------------------------------------------------------------


def _stub_pipeline_with_diff(
    monkeypatch,
    *,
    diff: str,
    worktree: Path,
    tests_passed: bool = True,
):
    """Stub the orchestrator + git operations so `run_self_mod_attempt`
    drops straight into the ruff invocation against `worktree`.

    The diff is applied to `worktree` BEFORE the recorder runs — that's
    the real ruff hits. `tests_passed` toggles the pytest seam (which
    is also stubbed; we don't want a 30-second pytest subprocess).
    """
    monkeypatch.setattr(
        sm, "compose_and_run",
        lambda *a, **kw: (
            "g-sm-real-ruff",
            {"artifacts": {sm.PROPOSER_TALENT_ID: diff}},
            {"embedding": "smoke", "tool_requirements": [],
             "decision_depth": "one-shot", "output_modality": "code-patch"},
        ),
    )
    monkeypatch.setattr(sm, "extract_diff", lambda _output: diff)
    monkeypatch.setattr(sm, "apply_diff", lambda *a, **kw: (True, "ok"))
    monkeypatch.setattr(sm, "write_patch_artifact", lambda *a, **kw: None)
    monkeypatch.setattr(sm, "write_grader_artifact", lambda *a, **kw: None)
    monkeypatch.setattr(
        sm, "_make_worktree", lambda *a, **kw: (worktree, "self-mod/test")
    )
    monkeypatch.setattr(
        sm, "_commit_in_worktree", lambda *a, **kw: (True, "commit ok")
    )
    monkeypatch.setattr(
        sm, "_run_pytest_in", lambda *a, **kw: (tests_passed, "1 passed")
    )
    monkeypatch.setattr(
        sm, "_enrich_task_with_repo_context", lambda desc, snaps: desc
    )
    # Avoid the coverage subprocess — it would re-spawn pytest under
    # coverage on the stub tree. Self_mod treats None as "no signal."
    monkeypatch.setattr(
        sm, "compute_coverage_changed_lines", lambda *a, **kw: None
    )
    # The recorder call is the one place where the load-bearing
    # GraderResult arrives; we let it run through, but the engine
    # isn't real, so we capture it instead.
    captured: dict = {}

    def _capture(graph_id, grader_result, **kwargs):
        captured["graph_id"] = graph_id
        captured["grader_result"] = grader_result
        captured["kwargs"] = kwargs
        return {}

    monkeypatch.setattr(sm, "record_outcome_for_graph", _capture)
    # Also stub the reflector hook so we don't hit the DB.
    monkeypatch.setattr(sm, "load_topology_for_graph", lambda *a, **kw: None)
    return captured


def _task(target: str = "liquid_org/ok_module.py") -> sm.SelfModTask:
    return sm.SelfModTask(
        key="goodhart-1-test",
        description="Add a docstring sentence to the OK module.",
        target_files=(target,),
        predicate=lambda _root: False,
        coverage_expected="uncovered",  # skip the coverage subprocess gate
    )


# ---------------------------------------------------------------------------
# Test 1: a ruff-clean diff still passes ruff in the worktree.
# ---------------------------------------------------------------------------


def test_ruff_runs_in_worktree_with_clean_diff(tmp_path, monkeypatch):
    """v1.5 GOODHART-1 positive case: when the post-apply worktree is
    ruff-clean, `ruff_ok=True` AND `ruff_violations=0` reach the
    recorder. The fix is structural (ruff now actually runs), so the
    clean path needs a regression too — otherwise a future "skip ruff
    when tests pass" optimization would silently re-introduce the
    alias.
    """
    repo = _make_repo(tmp_path)
    # No diff content needed for ruff — the file is already clean
    # and the diff is consumed by stubs, not really applied.
    clean_diff = (
        "--- a/liquid_org/ok_module.py\n"
        "+++ b/liquid_org/ok_module.py\n"
        "@@ -1 +1 @@\n"
        '-"""A small module that ruff already accepts."""\n'
        '+"""A small module that ruff still accepts."""\n'
    )
    captured = _stub_pipeline_with_diff(
        monkeypatch, diff=clean_diff, worktree=repo, tests_passed=True
    )

    sm.run_self_mod_attempt(
        _task(),
        engine=None,
        repo_root=tmp_path,
        auto_merge=False,
    )

    gr: GraderResult = captured["grader_result"]
    assert gr.ruff_ok is True, (
        f"ruff-clean worktree must record ruff_ok=True, got {gr.ruff_ok!r}"
    )
    assert gr.ruff_violations == 0, (
        f"ruff-clean worktree must record 0 violations, got "
        f"{gr.ruff_violations!r}"
    )


# ---------------------------------------------------------------------------
# Test 2: a deliberate ruff violation flips ruff_ok even when pytest passes.
# ---------------------------------------------------------------------------


def test_ruff_runs_in_worktree_with_violation(tmp_path, monkeypatch):
    """v1.5 GOODHART-1 core regression: the alias `ruff_ok=tests_passed`
    is gone. When we insert a deliberate ruff violation (unused import)
    into the worktree's allowlisted target file, the recorder sees
    `ruff_ok=False` AND `ruff_violations >= 1` even though pytest passes.

    Before the fix this test would have recorded ruff_ok=True (because
    pytest passed) — i.e. composite=1.0 — masking the lint regression
    and letting the matcher learn to reuse a structurally-broken
    parent.
    """
    repo = _make_repo(tmp_path)
    # Real violation: add an unused-import line to the worktree's
    # target file BEFORE the cycle runs. Ruff (default config) flags
    # F401 on any unused import.
    violating_path = repo / "liquid_org" / "ok_module.py"
    violating_path.write_text(
        '"""A small module that ruff REJECTS now."""\n\n'
        "import json  # unused — ruff F401\n\n"
        "def add(a: int, b: int) -> int:\n"
        "    return a + b\n"
    )
    bare_diff = (
        "--- a/liquid_org/ok_module.py\n"
        "+++ b/liquid_org/ok_module.py\n"
        "@@ -1 +1 @@\n"
        '-"""A small module that ruff already accepts."""\n'
        '+"""A small module that ruff REJECTS now."""\n'
    )
    captured = _stub_pipeline_with_diff(
        monkeypatch, diff=bare_diff, worktree=repo, tests_passed=True
    )

    sm.run_self_mod_attempt(
        _task(),
        engine=None,
        repo_root=tmp_path,
        auto_merge=False,
    )

    gr: GraderResult = captured["grader_result"]
    assert gr.ruff_ok is False, (
        "ruff violation in worktree must surface ruff_ok=False even "
        f"when pytest passes; got {gr.ruff_ok!r} (would mask the "
        "pre-goodhart-1 alias)"
    )
    assert gr.ruff_violations is not None and gr.ruff_violations >= 1, (
        f"deliberate F401 must record ≥1 violation, got "
        f"{gr.ruff_violations!r}"
    )


# ---------------------------------------------------------------------------
# Test 3: docstring-only diff scored composite=None (not 1.0).
# ---------------------------------------------------------------------------


def test_composite_not_pinned_to_one_for_passing_diff(tmp_path, monkeypatch):
    """v1.5 GOODHART-1 honesty: a docstring-only diff that pytest
    passes against a ruff-clean worktree must record composite=None
    (no AST signal) — NOT 1.0. Before the fix, the same shape
    recorded composite=1.0 (the structurally-pinned ceiling), which
    made every passing self-mod an eligible parent. Now the recorder
    refuses to invent the AST score and the matcher's parent filter
    refuses the row downstream.
    """
    repo = _make_repo(tmp_path)
    doc_diff = (
        "--- a/liquid_org/ok_module.py\n"
        "+++ b/liquid_org/ok_module.py\n"
        "@@ -1 +1 @@\n"
        '-"""A small module that ruff already accepts."""\n'
        '+"""A small module that ruff still accepts (docs polish)."""\n'
    )
    captured = _stub_pipeline_with_diff(
        monkeypatch, diff=doc_diff, worktree=repo, tests_passed=True
    )

    sm.run_self_mod_attempt(
        _task(),
        engine=None,
        repo_root=tmp_path,
        auto_merge=False,
    )

    gr: GraderResult = captured["grader_result"]
    # Even on success, ast_validation is structurally empty for the
    # self-mod cycle (no refactor-pair snapshots).
    assert gr.ast_validation == {}
    # Convert to axes the same way the recorder does — with the
    # task_class kwarg threaded through. Composite MUST be None.
    axes = grader_result_to_axes(gr, task_class="self_mod")
    assert axes["composite"] is None, (
        "passing self_mod with empty ast_validation must record "
        f"composite=None (no signal), got {axes['composite']!r}. "
        "If this is 1.0 the goodhart-1 vacuous-collapse re-opened."
    )
    assert axes["ast"] is None
    assert axes["composite_fine_grained"] is None


# ---------------------------------------------------------------------------
# Test 4: composite=None self_mod rows are not eligible parents.
# ---------------------------------------------------------------------------


def test_passing_self_mod_with_empty_ast_is_not_eligible_parent():
    """v1.5 GOODHART-1 wiring check: even when pytest+ruff pass, a
    self_mod row whose persisted `axes.composite` is None (the
    no-AST-signal case the recorder now produces) is REFUSED by
    `_passed_all_axes` — it cannot become a candidate parent. This
    is the end of the chain that closes the goodhart-1 feedback
    loop: the matcher can no longer learn to reuse ungated AST
    composites.
    """
    from types import SimpleNamespace

    row = SimpleNamespace(raw_outcome={
        "task_class": "self_mod",
        "axes": {
            "composite": None,
            "ruff": 1.0,
            "pytest": 1.0,
            "ast": None,
        },
        "gated_by": "full",
    })
    assert _passed_all_axes(row) is False, (
        "self_mod row with composite=None must NOT pass the parent "
        "quality filter — goodhart-1's whole-chain wiring is broken."
    )


# ---------------------------------------------------------------------------
# Test 5: regression — synthetic GraderResult must not alias ruff_ok.
# ---------------------------------------------------------------------------


def test_synthetic_grader_result_does_not_alias_ruff_ok_to_tests_passed(
    tmp_path, monkeypatch,
):
    """v1.5 GOODHART-1 literal regression: a ruff-violating worktree
    where pytest passes must NOT produce `ruff_ok == True` (the
    pre-fix alias `ruff_ok = tests_passed`).

    Phrased as a regression because that alias is structurally
    invisible — the only reliable canary is "two diffs where pytest
    passes but ruff disagrees, and the recorded ruff_ok diverges
    from tests_passed." If a future refactor reintroduces the alias
    (e.g. an optimization that skips ruff when tests pass), this
    test fires.
    """
    repo = _make_repo(tmp_path)
    # Insert a ruff violation that pytest does NOT see (pytest is
    # stubbed True; ruff runs for real).
    violating_path = repo / "liquid_org" / "ok_module.py"
    violating_path.write_text(
        '"""docs."""\n\nimport sys  # F401 unused\n'
    )
    bare_diff = (
        "--- a/liquid_org/ok_module.py\n"
        "+++ b/liquid_org/ok_module.py\n"
        "@@ -1 +1 @@\n"
        '-"""old."""\n'
        '+"""docs."""\n'
    )
    captured = _stub_pipeline_with_diff(
        monkeypatch, diff=bare_diff, worktree=repo, tests_passed=True
    )

    sm.run_self_mod_attempt(
        _task(),
        engine=None,
        repo_root=tmp_path,
        auto_merge=False,
    )

    gr: GraderResult = captured["grader_result"]
    assert gr.pytest_ok is True
    assert gr.ruff_ok is False, (
        "GOODHART-1 ALIAS REGRESSION: ruff_ok tracked tests_passed "
        "even though the worktree carried an unused-import F401. "
        "Self-mod composite would once again pin to 1.0 on any "
        "ruff-violating, pytest-passing diff."
    )
    # ruff_violations also must be set (so the continuous
    # ruff_fraction axis sees the signal too).
    assert gr.ruff_violations is not None and gr.ruff_violations >= 1


# ---------------------------------------------------------------------------
# Test 6: ruff binary missing — fail-closed.
# ---------------------------------------------------------------------------


def test_missing_ruff_binary_is_fail_closed(tmp_path, monkeypatch):
    """v1.5 GOODHART-1 fail-closed posture: if the ruff binary isn't
    on PATH (production has it, but a misconfigured CI/sandbox might
    not), the self-mod cycle records `ruff_ok=False`. The alternative
    (silently treat as "no signal → True") would re-create the
    pre-fix pinning under the guise of "graceful degradation."
    """
    repo = _make_repo(tmp_path)
    bare_diff = (
        "--- a/liquid_org/ok_module.py\n"
        "+++ b/liquid_org/ok_module.py\n"
        "@@ -1 +1 @@\n"
        '-"""old."""\n'
        '+"""docs."""\n'
    )
    captured = _stub_pipeline_with_diff(
        monkeypatch, diff=bare_diff, worktree=repo, tests_passed=True
    )

    # Force `subprocess.run(["ruff", ...])` to raise FileNotFoundError.
    real_run = subprocess.run

    def _no_ruff(cmd, *args, **kwargs):
        if cmd and cmd[0] == "ruff":
            raise FileNotFoundError("ruff: command not found")
        return real_run(cmd, *args, **kwargs)

    monkeypatch.setattr(sm.subprocess, "run", _no_ruff)

    sm.run_self_mod_attempt(
        _task(),
        engine=None,
        repo_root=tmp_path,
        auto_merge=False,
    )

    gr: GraderResult = captured["grader_result"]
    assert gr.ruff_ok is False, (
        "ruff-binary-missing must fail closed (ruff_ok=False), "
        f"got {gr.ruff_ok!r} — silent True would re-introduce the "
        "structurally-pinned composite."
    )
