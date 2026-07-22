"""v0.8.1 coverage_expected tests.

Focused tests for the v0.8.1 mitigation that lets a SelfModTask declare
whether its target files are in the test-suite's import graph:

  task.coverage_expected = "covered"   -> v0.8 coverage gate runs as today
  task.coverage_expected = "uncovered" -> coverage gate skipped + warning
  task.coverage_expected = "auto"      -> static probe over tests/

These tests cover:
  - `_probe_target_coverage` correctness on a known-covered module
    (`liquid_org.orchestrator`, which `tests/test_orchestrator.py`
    imports) and a known-uncovered module
    (`scripts.dogfood_calibrated`, which no test imports).
  - `_gate_decision` honors the `coverage_policy` override.
  - The full `run_self_mod_attempt` flow:
      * "covered" + tests pass + coverage 0.0 → vacuous block
      * "uncovered" + tests pass + (no coverage subprocess run) →
        merge succeeds with a structured warning on the result
      * "auto" + scripts/* target + tests pass → resolves to uncovered,
        merge succeeds with warning
  - Backward compat: a task constructed without `coverage_expected=...`
    defaults to "auto" and works against existing call sites.

The orchestrator / pytest / git plumbing is stubbed the same way the
v0.8 judge-gate tests do it; we exercise the v0.8.1 decision logic, not
the existing infra.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from liquid_org.orchestration import self_mod as sm


# ---------------------------------------------------------------------------
# _target_files_to_module_paths — pure helper, no I/O
# ---------------------------------------------------------------------------


def test_target_files_to_module_paths_basic():
    """A handful of common shapes: top-level package file, sub-package
    file, scripts/, non-python (dropped), and __init__.py collapsed to
    the package."""
    assert sm._target_files_to_module_paths(
        ("liquid_org/orchestrator.py",)
    ) == ["liquid_org.orchestrator"]
    assert sm._target_files_to_module_paths(
        ("liquid_org/eval/coverage.py",)
    ) == ["liquid_org.eval.coverage"]
    assert sm._target_files_to_module_paths(
        ("scripts/tools/dogfood_calibrated.py",)
    ) == ["scripts.tools.dogfood_calibrated"]
    # __init__.py collapses to the package
    assert sm._target_files_to_module_paths(
        ("liquid_org/store/__init__.py",)
    ) == ["liquid_org.store"]
    # Non-python files are dropped (coverage can't measure them)
    assert sm._target_files_to_module_paths(
        ("README.md", "scripts/tools/dogfood_calibrated.py")
    ) == ["scripts.tools.dogfood_calibrated"]


# ---------------------------------------------------------------------------
# _probe_target_coverage — runs against the REAL repo tests/ directory.
# These tests rely on the fact that:
#   - tests/test_orchestrator.py contains `from liquid_org.orchestrator
#     import compose_and_run` and `import liquid_org.orchestrator as ...`
#     (the auto-probe MUST detect this).
#   - no file under tests/ imports anything under `scripts/` (the
#     auto-probe MUST classify these as uncovered).
# ---------------------------------------------------------------------------


REPO_ROOT = Path(__file__).resolve().parent.parent


def test_probe_classifies_orchestrator_as_covered():
    """The real test suite imports liquid_org.orchestrator — the probe
    MUST return 'covered'. This is the false-negative-cost-is-high
    direction; if this regresses, the v0.8 vacuous gate stops firing
    on tasks that target genuinely-tested modules."""
    result = sm._probe_target_coverage(
        ("liquid_org/orchestrator.py",), repo_root=REPO_ROOT
    )
    assert result == "covered"


def test_probe_classifies_scripts_dogfood_as_uncovered():
    """No tests/ file imports scripts.dogfood_calibrated — the probe
    MUST return 'uncovered'. This is the bug-fixing direction: under
    v0.8 as shipped, tasks targeting this file get refused as
    'vacuous' even though they're legitimate. The auto-probe lets the
    gate skip itself."""
    result = sm._probe_target_coverage(
        ("scripts/tools/dogfood_calibrated.py",), repo_root=REPO_ROOT
    )
    assert result == "uncovered"


def test_probe_top_level_only_match_returns_uncovered(tmp_path: Path):
    """v0.8.3 fix (Adv #1): the top-level fallback used to return
    "covered" for ANY `liquid_org/*` path whenever ANY test imported
    `from liquid_org import X`. That made the probe a false-positive
    engine — `liquid_org/totally_made_up.py` resolved to "covered".

    Correct semantic: a top-level import says nothing about whether
    the SPECIFIC submodule is exercised. Without a direct import of
    the target submodule, the probe must return "uncovered" so the
    coverage gate is skipped (and the task author can opt INTO
    `coverage_expected="covered"` explicitly if they know the target
    is exercised transitively)."""
    tests_dir = tmp_path / "tests"
    tests_dir.mkdir()
    # Only the top-level package is imported — no submodule mention.
    (tests_dir / "test_a.py").write_text(
        "from liquid_org import compose_and_run\n\n"
        "def test_x():\n    assert compose_and_run is not None\n"
    )
    # A nonexistent submodule. Pre-v0.8.3 wrongly resolved this as
    # "covered" because of the top-level fallback. Now: "uncovered".
    result = sm._probe_target_coverage(
        ("liquid_org/totally_made_up.py",), repo_root=tmp_path
    )
    assert result == "uncovered"


def test_probe_direct_submodule_import_covered(tmp_path: Path):
    """v0.8.3: only a DIRECT import of the submodule resolves to
    "covered". Mirrors what the original v0.8.1 test asserted but
    requires the explicit submodule mention rather than the top-level
    fallback."""
    tests_dir = tmp_path / "tests"
    tests_dir.mkdir()
    (tests_dir / "test_a.py").write_text(
        "from liquid_org.orchestrator import compose_and_run\n\n"
        "def test_x():\n    assert compose_and_run is not None\n"
    )
    result = sm._probe_target_coverage(
        ("liquid_org/orchestrator.py",), repo_root=tmp_path
    )
    assert result == "covered"


def test_probe_returns_uncovered_when_no_tests_dir(tmp_path: Path):
    """An empty / nonexistent tests/ dir → uncovered. Belt-and-suspenders
    so a misconfigured repo doesn't crash the probe."""
    # No tests/ directory created.
    result = sm._probe_target_coverage(
        ("liquid_org/orchestrator.py",), repo_root=tmp_path
    )
    assert result == "uncovered"


def test_probe_handles_no_py_targets(tmp_path: Path):
    """No `.py` files in target_files → nothing for coverage to measure
    → uncovered (skip the gate; the subprocess would have returned
    None anyway)."""
    (tmp_path / "tests").mkdir()
    result = sm._probe_target_coverage(
        ("README.md", "docs/notes.txt"), repo_root=tmp_path
    )
    assert result == "uncovered"


# ---------------------------------------------------------------------------
# _gate_decision — pure function; same fixture as test_coverage.py's
# existing tests, extended with the v0.8.1 coverage_policy parameter.
# ---------------------------------------------------------------------------


def test_gate_decision_uncovered_skips_vacuous_check():
    """coverage_policy='uncovered' MUST bypass the vacuous check even
    when coverage_changed is a real low float. This is the load-bearing
    behavior for scripts/* tasks."""
    assert (
        sm._gate_decision(
            tests_passed=True,
            allowlist_ok=True,
            coverage_changed=0.0,
            coverage_policy="uncovered",
        )
        is None
    )
    assert (
        sm._gate_decision(
            tests_passed=True,
            allowlist_ok=True,
            coverage_changed=0.25,
            coverage_policy="uncovered",
        )
        is None
    )


def test_gate_decision_covered_keeps_v08_semantics():
    """coverage_policy='covered' is the v0.8 default behavior — the
    vacuous check still fires."""
    assert (
        sm._gate_decision(
            tests_passed=True,
            allowlist_ok=True,
            coverage_changed=0.0,
            coverage_policy="covered",
        )
        == "vacuous"
    )


def test_gate_decision_uncovered_does_not_mask_earlier_failures():
    """Even when coverage_policy='uncovered', a failed test or off-
    allowlist diff MUST still block the merge — coverage_expected is a
    coverage-gate switch, NOT a global gate disable."""
    assert (
        sm._gate_decision(
            tests_passed=False,
            allowlist_ok=True,
            coverage_changed=None,
            coverage_policy="uncovered",
        )
        == "tests"
    )
    assert (
        sm._gate_decision(
            tests_passed=True,
            allowlist_ok=False,
            coverage_changed=None,
            coverage_policy="uncovered",
        )
        == "scope"
    )


# ---------------------------------------------------------------------------
# Full run_self_mod_attempt flow under each coverage_expected setting.
# Same stubbing pattern as tests/test_self_mod_judge_gate.py.
# ---------------------------------------------------------------------------


def _bare_diff() -> str:
    """A minimal valid unified diff touching a single line in foo.py."""
    return "--- a/foo.py\n+++ b/foo.py\n@@ -1 +1 @@\n-old\n+new\n"


def _stub_self_mod_pipeline(
    monkeypatch,
    *,
    diff: str,
    tests_passed: bool,
    coverage_value: float | None = None,
):
    """Stub everything between compose_and_run and _auto_merge_to_main.
    `coverage_value` controls what `compute_coverage_changed_lines`
    returns — used to drive the gate into / out of the vacuous branch."""
    monkeypatch.setattr(
        sm, "compose_and_run",
        lambda *a, **kw: (
            "g-test123",
            {"artifacts": {sm.PROPOSER_TALENT_ID: diff}},
            {},
        ),
    )
    monkeypatch.setattr(sm, "extract_diff", lambda _output: diff)
    monkeypatch.setattr(sm, "apply_diff", lambda *a, **kw: (True, "ok"))
    monkeypatch.setattr(sm, "write_patch_artifact", lambda *a, **kw: None)
    monkeypatch.setattr(sm, "write_grader_artifact", lambda *a, **kw: None)
    monkeypatch.setattr(
        sm, "_make_worktree",
        lambda *a, **kw: (Path("/tmp/fake-wt"), "self-mod/test"),
    )
    # Keep this unit helper at the orchestration boundary: self-mod now
    # invokes Ruff after applying a diff, so don't let a later-added
    # subprocess call escape into the deliberately fake worktree.
    monkeypatch.setattr(
        sm.subprocess,
        "run",
        lambda *a, **kw: sm.subprocess.CompletedProcess(
            args=(), returncode=0, stdout="", stderr=""
        ),
    )
    monkeypatch.setattr(
        sm, "_commit_in_worktree", lambda *a, **kw: (True, "commit ok")
    )
    monkeypatch.setattr(
        sm, "_run_pytest_in", lambda *a, **kw: (tests_passed, "1 passed")
    )
    monkeypatch.setattr(
        sm, "_auto_merge_to_main", lambda *a, **kw: (True, "abc123sha")
    )
    monkeypatch.setattr(sm, "record_outcome_for_graph", lambda *a, **kw: {})
    monkeypatch.setattr(
        sm, "_enrich_task_with_repo_context", lambda desc, snaps: desc
    )
    # Stub the coverage subprocess so tests don't actually invoke pytest.
    coverage_calls: list[tuple] = []

    def _fake_coverage(repo_path, diff_arg):
        coverage_calls.append((repo_path, diff_arg))
        return coverage_value

    monkeypatch.setattr(sm, "compute_coverage_changed_lines", _fake_coverage)
    return coverage_calls


def _task(coverage_expected: str = "auto") -> sm.SelfModTask:
    return sm.SelfModTask(
        key="cov-test",
        description="A toy refactor task.",
        target_files=("foo.py",),
        predicate=lambda _root: False,
        coverage_expected=coverage_expected,
    )


def test_backward_compat_default_is_auto(tmp_path, monkeypatch):
    """A SelfModTask constructed WITHOUT coverage_expected must default
    to "auto". This is the load-bearing guarantee for any existing
    caller that hasn't been migrated to set the new field."""
    task = sm.SelfModTask(
        key="legacy",
        description="legacy task",
        target_files=("foo.py",),
        predicate=lambda _root: False,
    )
    assert task.coverage_expected == "auto"


def test_covered_runs_coverage_subprocess_and_blocks_vacuous(
    tmp_path, monkeypatch
):
    """coverage_expected='covered' + tests pass + coverage=0.0 →
    `vacuous` block (the existing v0.8 behavior, preserved)."""
    coverage_calls = _stub_self_mod_pipeline(
        monkeypatch, diff=_bare_diff(), tests_passed=True, coverage_value=0.0
    )

    result = sm.run_self_mod_attempt(
        _task(coverage_expected="covered"),
        engine=None,
        repo_root=tmp_path,
        auto_merge=True,
        judge_enabled=False,
    )

    assert result.tests_passed is True
    assert result.coverage_policy == "covered"
    assert len(coverage_calls) == 1, (
        "covered policy MUST invoke the coverage subprocess"
    )
    assert result.failure_reason == "vacuous"
    assert result.merged is False
    assert result.warnings == ()


def test_uncovered_skips_coverage_subprocess_emits_warning_and_merges(
    tmp_path, monkeypatch
):
    """coverage_expected='uncovered' + tests pass + diff in allowlist →
    coverage subprocess SKIPPED, warning recorded, merge succeeds.
    This is the bug fix: scripts/* tasks must be able to merge."""
    coverage_calls = _stub_self_mod_pipeline(
        monkeypatch, diff=_bare_diff(), tests_passed=True,
        # If the subprocess WERE invoked it would return 0.0; the test
        # asserts it isn't invoked at all.
        coverage_value=0.0,
    )

    result = sm.run_self_mod_attempt(
        _task(coverage_expected="uncovered"),
        engine=None,
        repo_root=tmp_path,
        auto_merge=True,
        judge_enabled=False,
    )

    assert result.tests_passed is True
    assert result.coverage_policy == "uncovered"
    assert len(coverage_calls) == 0, (
        "uncovered policy MUST NOT invoke the coverage subprocess"
    )
    assert len(result.warnings) == 1
    assert "coverage_gate_skipped" in result.warnings[0]
    assert "declared coverage_expected='uncovered'" in result.warnings[0]
    assert result.failure_reason is None
    assert result.merged is True


def test_auto_with_scripts_target_resolves_uncovered(tmp_path, monkeypatch):
    """coverage_expected='auto' on a scripts/* target → probe resolves
    to "uncovered" against the REAL tests/ directory, so the merge
    succeeds with a warning.

    Note: this test passes `repo_root=REPO_ROOT` (not tmp_path) so the
    probe runs against the actual test suite, which is the realistic
    deployment scenario. The diff is constructed to touch the SAME
    file the task allowlists, so the scope gate passes.
    """
    scripts_diff = (
        "--- a/scripts/tools/dogfood_calibrated.py\n"
        "+++ b/scripts/tools/dogfood_calibrated.py\n"
        "@@ -1 +1 @@\n-old\n+new\n"
    )
    coverage_calls = _stub_self_mod_pipeline(
        monkeypatch, diff=scripts_diff, tests_passed=True, coverage_value=0.0,
    )

    task = sm.SelfModTask(
        key="auto-test",
        description="A scripts/* task.",
        target_files=("scripts/tools/dogfood_calibrated.py",),
        predicate=lambda _root: False,
        coverage_expected="auto",
    )

    result = sm.run_self_mod_attempt(
        task,
        engine=None,
        repo_root=REPO_ROOT,
        auto_merge=True,
        judge_enabled=False,
    )

    assert result.coverage_policy == "uncovered"
    assert len(coverage_calls) == 0
    assert any("auto-probe" in w for w in result.warnings)
    assert result.merged is True


def test_uncovered_still_honors_test_failure(tmp_path, monkeypatch):
    """coverage_expected='uncovered' is a coverage-gate switch only —
    it MUST NOT mask a test failure. (The tests-pass gate is more
    important than any coverage policy.)"""
    _stub_self_mod_pipeline(
        monkeypatch, diff=_bare_diff(), tests_passed=False,
    )

    result = sm.run_self_mod_attempt(
        _task(coverage_expected="uncovered"),
        engine=None,
        repo_root=tmp_path,
        auto_merge=True,
        judge_enabled=False,
    )

    assert result.tests_passed is False
    assert result.failure_reason == "tests"
    assert result.merged is False
    # No warning is emitted when tests fail because the coverage-skip
    # branch only runs when tests pass.
    assert result.warnings == ()


# ---------------------------------------------------------------------------
# Module-level guarantees
# ---------------------------------------------------------------------------


def test_coverage_expected_literal_is_exported():
    """The Literal alias must be importable so external task registries
    (eg. future cross-repo task generators) can type-check their
    declarations."""
    assert hasattr(sm, "CoverageExpected")


def test_self_mod_result_has_warnings_and_coverage_policy_defaults():
    """SelfModResult must default warnings to () and coverage_policy to
    None — both are additive fields, so they MUST be optional."""
    r = sm.SelfModResult(
        task_key="x", skipped=False, skip_reason=None,
        graph_id=None, branch_name=None, worktree_path=None,
        apply_ok=False, tests_passed=False,
        allowlist_ok=False, off_allowlist_files=(),
        merged=False, merged_sha=None,
        duration_s=0.0, failure_reason=None,
    )
    assert r.warnings == ()
    assert r.coverage_policy is None


@pytest.mark.parametrize("policy", ["covered", "uncovered", "auto"])
def test_all_three_policy_values_construct_cleanly(policy):
    """Smoke: each documented value constructs a task without error."""
    t = sm.SelfModTask(
        key="x",
        description="x",
        target_files=("foo.py",),
        coverage_expected=policy,
    )
    assert t.coverage_expected == policy
