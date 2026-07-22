"""v1.5 GOODHART-3 self-mod tests: vacuous-diff content-shape gate +
coverage no-signal upgrade.

These tests cover two adjacent decisions inside `run_self_mod_attempt`:

  1. Shape gate (`diff_has_executable_content`): a self-mod whose diff
     adds NO executable lines (whitespace-only, comment-only, pure
     deletion) is recorded as `failure_reason="vacuous_diff"` BEFORE
     coverage runs. Pre-goodhart-3 the diff slipped through path
     allowlist + composite (=1.0 from goodhart-1 pre-fix) and reached
     auto-merge as a do-nothing self-mod.

  2. Coverage None semantics (`_gate_decision`): under
     `coverage_policy="covered"`, a None coverage result on a diff
     that DID add Python executable lines is now `coverage_no_signal`
     (FAIL), not vacuous PASS. The shape gate already caught the
     "zero executable lines" case, so any None here is unambiguously a
     coverage subprocess crash on a real diff.

Stubbing follows the same pattern as `test_self_mod_judge_gate.py` and
`test_self_mod_coverage_expected.py` — fake LLM clients, monkeypatched
subprocess / orchestrator boundaries, no network.
"""

from __future__ import annotations

from pathlib import Path

from liquid_org.orchestration import self_mod as sm


# ---------------------------------------------------------------------------
# Shared stubs
# ---------------------------------------------------------------------------


def _stub_self_mod_pipeline(
    monkeypatch,
    *,
    diff: str,
    tests_passed: bool,
    coverage_value: float | None = None,
) -> dict:
    """Stub the self-mod pipeline like `test_self_mod_coverage_expected.py`.

    Returns a dict with:
      - "record_zero": list of (graph_id, reason) tuples captured from
        `_record_zero`.
      - "record_outcome": list of (graph_id, grader_result) captured
        from `record_outcome_for_graph`.
      - "coverage_calls": list of (repo_path, diff) tuples from the
        coverage subprocess stub.
    """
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
    # Keep the helper isolated from the post-apply Ruff subprocess.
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
    monkeypatch.setattr(
        sm, "_enrich_task_with_repo_context", lambda desc, snaps: desc
    )

    record_zero_calls: list[dict] = []

    def _capture_record_zero(graph_id, *, engine, reason):
        record_zero_calls.append({"graph_id": graph_id, "reason": reason})
        # Don't call the real one — it would try to hit the engine, which
        # is None in tests.

    monkeypatch.setattr(sm, "_record_zero", _capture_record_zero)

    record_outcome_calls: list[dict] = []

    def _capture_outcome(graph_id, grader_result, **kwargs):
        record_outcome_calls.append(
            {"graph_id": graph_id, "grader_result": grader_result, **kwargs}
        )
        return {}

    monkeypatch.setattr(sm, "record_outcome_for_graph", _capture_outcome)

    coverage_calls: list[tuple] = []

    def _fake_coverage(repo_path, diff_arg):
        coverage_calls.append((repo_path, diff_arg))
        return coverage_value

    monkeypatch.setattr(sm, "compute_coverage_changed_lines", _fake_coverage)

    return {
        "record_zero": record_zero_calls,
        "record_outcome": record_outcome_calls,
        "coverage_calls": coverage_calls,
    }


def _task(coverage_expected: str = "uncovered") -> sm.SelfModTask:
    return sm.SelfModTask(
        key="vacuous-diff-test",
        description="A toy task.",
        target_files=("foo.py",),
        predicate=lambda _root: False,
        coverage_expected=coverage_expected,
    )


# ---------------------------------------------------------------------------
# Shape gate: whitespace / comment / pure-deletion → vacuous_diff
# ---------------------------------------------------------------------------


_WHITESPACE_ONLY_DIFF = (
    "--- a/foo.py\n"
    "+++ b/foo.py\n"
    "@@ -1,2 +1,5 @@\n"
    " def f():\n"
    "+\n"
    "+\n"
    "+    \n"
    "     return 1\n"
)


_COMMENT_ONLY_DIFF = (
    "--- a/foo.py\n"
    "+++ b/foo.py\n"
    "@@ -1,2 +1,4 @@\n"
    " def f():\n"
    "+    # noted\n"
    "+    # follow-up\n"
    "     return 1\n"
)


_PURE_DELETION_DIFF = (
    "--- a/foo.py\n"
    "+++ b/foo.py\n"
    "@@ -1,3 +1,1 @@\n"
    "-import json\n"
    "-import re\n"
    " x = 1\n"
)


def test_self_mod_rejects_vacuous_whitespace_only_diff(tmp_path, monkeypatch):
    """A whitespace-only diff is recorded as vacuous_diff BEFORE the
    coverage subprocess runs. `record_zero` carries reason='vacuous_diff'
    and the merge does not happen."""
    captures = _stub_self_mod_pipeline(
        monkeypatch,
        diff=_WHITESPACE_ONLY_DIFF,
        tests_passed=True,
    )

    result = sm.run_self_mod_attempt(
        _task(),
        engine=None,
        repo_root=tmp_path,
        auto_merge=True,
        judge_enabled=False,
    )

    assert result.failure_reason == "vacuous_diff"
    assert result.merged is False
    # Coverage subprocess MUST NOT run on a vacuous diff (short-circuit).
    assert len(captures["coverage_calls"]) == 0
    # `record_zero` carries the structured reason.
    assert len(captures["record_zero"]) == 1
    assert captures["record_zero"][0]["reason"] == "vacuous_diff"
    # The full outcome recorder should NOT have been called for a
    # vacuous-diff short-circuit (it's a record_zero path, like the
    # other early-return failure_reasons).
    assert len(captures["record_outcome"]) == 0


def test_self_mod_rejects_vacuous_comment_only_diff(tmp_path, monkeypatch):
    """Comment-only additions hit the same code path."""
    captures = _stub_self_mod_pipeline(
        monkeypatch,
        diff=_COMMENT_ONLY_DIFF,
        tests_passed=True,
    )

    result = sm.run_self_mod_attempt(
        _task(),
        engine=None,
        repo_root=tmp_path,
        auto_merge=True,
        judge_enabled=False,
    )

    assert result.failure_reason == "vacuous_diff"
    assert result.merged is False
    assert len(captures["coverage_calls"]) == 0
    assert captures["record_zero"][-1]["reason"] == "vacuous_diff"


def test_self_mod_rejects_vacuous_pure_deletion_diff(tmp_path, monkeypatch):
    """Pure deletion is the conservative-fail case per the gate
    docstring — no in-band evidence that the deletion was correct."""
    captures = _stub_self_mod_pipeline(
        monkeypatch,
        diff=_PURE_DELETION_DIFF,
        tests_passed=True,
    )

    result = sm.run_self_mod_attempt(
        _task(),
        engine=None,
        repo_root=tmp_path,
        auto_merge=True,
        judge_enabled=False,
    )

    assert result.failure_reason == "vacuous_diff"
    assert result.merged is False
    assert captures["record_zero"][-1]["reason"] == "vacuous_diff"


def test_self_mod_accepts_real_diff_under_uncovered_policy(
    tmp_path, monkeypatch,
):
    """Pin: a real (executable-add) diff still reaches the merge step.
    Regression-guard against an over-zealous shape gate that would
    refuse legitimate self-mods."""
    real_diff = (
        "--- a/foo.py\n"
        "+++ b/foo.py\n"
        "@@ -1,2 +1,4 @@\n"
        " def f():\n"
        "+    y = 2\n"
        "+    return y\n"
        " x = 1\n"
    )
    captures = _stub_self_mod_pipeline(
        monkeypatch,
        diff=real_diff,
        tests_passed=True,
        coverage_value=None,  # uncovered policy skips the subprocess anyway
    )

    result = sm.run_self_mod_attempt(
        _task(coverage_expected="uncovered"),
        engine=None,
        repo_root=tmp_path,
        auto_merge=True,
        judge_enabled=False,
    )

    # The real diff is NOT vacuous; the merge succeeds.
    assert result.failure_reason is None
    assert result.merged is True
    # The shape gate's record_zero path did not fire (full outcome
    # recorder ran instead).
    assert all(
        c["reason"] != "vacuous_diff" for c in captures["record_zero"]
    )
    assert len(captures["record_outcome"]) == 1


# ---------------------------------------------------------------------------
# Coverage None semantics under "covered" policy
# ---------------------------------------------------------------------------


def test_coverage_none_becomes_fail_under_covered_policy_with_executable_diff(
    tmp_path, monkeypatch,
):
    """v1.5 GOODHART-3: under `coverage_expected="covered"`, a real
    diff (executable Python adds) whose coverage subprocess returns
    None is recorded as `failure_reason="coverage_no_signal"`, NOT a
    vacuous PASS.

    Pre-goodhart-3 the None-pass branch silently disabled the
    coverage gate any time the subprocess crashed. Now, the only
    way for None to PASS is when the diff added no executable .py
    lines — and the upstream shape gate would have already caught
    that case.
    """
    real_py_diff = (
        "--- a/foo.py\n"
        "+++ b/foo.py\n"
        "@@ -1,2 +1,4 @@\n"
        " def f():\n"
        "+    y = 2\n"
        "+    return y\n"
        " x = 1\n"
    )
    captures = _stub_self_mod_pipeline(
        monkeypatch,
        diff=real_py_diff,
        tests_passed=True,
        coverage_value=None,  # simulates a subprocess crash on a real diff
    )

    result = sm.run_self_mod_attempt(
        _task(coverage_expected="covered"),
        engine=None,
        repo_root=tmp_path,
        auto_merge=True,
        judge_enabled=False,
    )

    # The full outcome recorder ran (the failure is post-record),
    # so this is NOT a vacuous-diff short-circuit path.
    assert len(captures["record_outcome"]) == 1
    # The coverage subprocess WAS attempted (covered policy + tests
    # passed + non-vacuous diff).
    assert len(captures["coverage_calls"]) == 1
    # The failure tag distinguishes "tooling crash on real diff" from
    # "no executable lines added" (which would have been vacuous_diff
    # via the shape gate upstream).
    assert result.failure_reason == "coverage_no_signal"
    assert result.merged is False


def test_coverage_none_still_passes_when_diff_has_no_python_added(
    tmp_path, monkeypatch,
):
    """The flip side of the previous test: a diff that adds only
    NON-Python lines (e.g., a YAML config edit) under covered policy
    legitimately returns None from the coverage subprocess (`_python_files`
    filters out the non-`.py` entries → no instrumentation target). That
    None continues to PASS — there's no python to measure.

    Construct: a diff that adds executable-shape content (passes the
    shape gate via `count_executable_added_lines` on the YAML file)
    but no `.py` file gets an addition, so `diff_has_executable_py`
    is False and the `_gate_decision` no-signal branch does NOT fire.
    """
    yaml_diff = (
        "--- a/config.yaml\n"
        "+++ b/config.yaml\n"
        "@@ -1,1 +1,2 @@\n"
        " name: foo\n"
        "+threshold: 0.5\n"
    )
    _stub_self_mod_pipeline(
        monkeypatch,
        diff=yaml_diff,
        tests_passed=True,
        coverage_value=None,
    )

    # Use a task whose allowlist includes the YAML file so the scope
    # check passes; coverage_expected="covered" forces the gate to run.
    task = sm.SelfModTask(
        key="yaml-task",
        description="x",
        target_files=("config.yaml",),
        predicate=lambda _root: False,
        coverage_expected="covered",
    )

    result = sm.run_self_mod_attempt(
        task,
        engine=None,
        repo_root=tmp_path,
        auto_merge=True,
        judge_enabled=False,
    )

    # The YAML edit has executable shape content (so passes the shape
    # gate) but no Python additions, so the coverage None is the
    # legitimate "no python to measure" case — merge succeeds.
    assert result.failure_reason is None, (
        f"expected coverage_no_signal NOT to fire on a YAML-only diff "
        f"(no Python lines to measure); got {result.failure_reason!r}"
    )
    assert result.merged is True


# ---------------------------------------------------------------------------
# Pure-deletion contract: documented as conservative-fail
# ---------------------------------------------------------------------------


def test_pure_deletion_path_documented_in_gate_docstring():
    """The conservative pure-deletion contract is a documented design
    decision, not an accident. Pin the contract by asserting the
    docstring mentions the rationale — a future "let's allow pure
    deletion" refactor must touch the docstring deliberately."""
    from liquid_org.eval.grader import diff_has_executable_content

    doc = diff_has_executable_content.__doc__ or ""
    assert "pure-deletion" in doc.lower() or "pure deletion" in doc.lower()
