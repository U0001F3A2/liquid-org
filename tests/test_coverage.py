"""Tests for the v0.8 coverage-of-changed-lines grader axis.

Covers:
  - `parse_added_lines` — diff → {file: {line_numbers}} with comment/blank
    filtering and correct line-number tracking through context + delete
    runs.
  - `compute_coverage_changed_lines` — end-to-end on a tiny repo with a
    deliberately constructed "added line covered" + "added line not
    covered" pair, so the returned fraction is asserted exactly.
  - The vacuous-1.0 collapse in the recorder (`_coverage_axis`) for
    `coverage_changed_lines=None` GraderResults.
  - The self_mod gate-threshold reading.
"""

from __future__ import annotations

from pathlib import Path
from textwrap import dedent

from liquid_org.eval.coverage import (
    _intersect_coverage,
    _is_executable_line,
    compute_coverage_changed_lines,
    parse_added_lines,
)
from liquid_org.eval.grader import GraderResult
from liquid_org.feedback.recorder import _coverage_axis, grader_result_to_axes


def test_is_executable_line_filters_blanks_and_comments():
    assert _is_executable_line("x = 1") is True
    assert _is_executable_line("    return x") is True
    assert _is_executable_line("") is False
    assert _is_executable_line("    ") is False
    assert _is_executable_line("# a comment") is False
    assert _is_executable_line("    # indented comment") is False
    assert _is_executable_line("#!/usr/bin/env python") is False


def test_parse_added_lines_single_file_single_hunk():
    """A 3-line addition starting at new-file line 10 → {10, 11, 12}.

    The standard unified-diff shape: file headers + one hunk where
    every line begins with `+`.
    """
    diff = dedent("""\
        --- a/foo.py
        +++ b/foo.py
        @@ -9,0 +10,3 @@
        +def helper():
        +    return 42
        +# trailing comment doesn't count
        """)
    added = parse_added_lines(diff)
    assert added == {"foo.py": {10, 11}}


def test_parse_added_lines_with_context_and_deletes():
    """Context lines advance the cursor; delete lines don't; add lines
    add the current cursor and then advance it."""
    diff = dedent("""\
        --- a/m.py
        +++ b/m.py
        @@ -5,4 +5,5 @@
         def f():

        -    return 1
        +    x = compute()
        +    return x
         end_marker = True
        """)
    added = parse_added_lines(diff)
    # post-image layout:
    #   5: " def f():"        (context, cursor 5→6)
    #   6: ""                 (blank context, cursor 6→7)
    #   (no advance for "-    return 1")
    #   7: "+    x = compute()"   added; cursor 7→8
    #   8: "+    return x"        added; cursor 8→9
    #   9: " end_marker = True"   context
    assert added == {"m.py": {7, 8}}


def test_parse_added_lines_multiple_hunks_one_file():
    diff = dedent("""\
        --- a/x.py
        +++ b/x.py
        @@ -1,0 +1,1 @@
        +import os
        @@ -10,0 +20,2 @@
        +def helper():
        +    return 1
        """)
    added = parse_added_lines(diff)
    assert added == {"x.py": {1, 20, 21}}


def test_parse_added_lines_skips_blanks_and_comments():
    """Pure-whitespace and comment additions must not count toward the
    denominator — coverage can't assert on bytecode that doesn't
    exist."""
    diff = dedent("""\
        --- a/y.py
        +++ b/y.py
        @@ -0,0 +1,5 @@
        +# module docstring substitute
        +
        +def f():
        +    # body comment
        +    return 1
        """)
    added = parse_added_lines(diff)
    # Lines 1 (comment), 2 (blank), 4 (comment) are filtered.
    # Lines 3 (def), 5 (return) survive.
    assert added == {"y.py": {3, 5}}


def test_parse_added_lines_multiple_files():
    diff = dedent("""\
        --- a/a.py
        +++ b/a.py
        @@ -0,0 +1,1 @@
        +x = 1
        --- a/b.py
        +++ b/b.py
        @@ -0,0 +1,1 @@
        +y = 2
        """)
    added = parse_added_lines(diff)
    assert added == {"a.py": {1}, "b.py": {1}}


def test_parse_added_lines_empty_diff():
    assert parse_added_lines("") == {}


def test_parse_added_lines_handles_bare_prefix():
    """Some LLMs emit diffs without git's `a/` `b/` path prefixes."""
    diff = dedent("""\
        --- foo.py
        +++ foo.py
        @@ -0,0 +1,1 @@
        +x = 1
        """)
    added = parse_added_lines(diff)
    assert added == {"foo.py": {1}}


def test_compute_coverage_changed_lines_full_coverage(tmp_path: Path):
    """Two added executable lines, both covered by a passing test →
    fraction = 2/2 = 1.0.

    Repo layout:
      mod.py        — has `helper()` that the test calls
      test_mod.py   — exercises every line of `helper`
    The "diff" is a synthesized post-image diff that claims `helper`'s
    body is the added content.
    """
    (tmp_path / "mod.py").write_text(
        dedent("""\
            def helper():
                x = 1
                return x + 1
            """)
    )
    (tmp_path / "test_mod.py").write_text(
        dedent("""\
            from mod import helper

            def test_helper():
                assert helper() == 2
            """)
    )
    # The diff "added" lines 1, 2, 3 — all executable, all hit by the test.
    diff = dedent("""\
        --- a/mod.py
        +++ b/mod.py
        @@ -0,0 +1,3 @@
        +def helper():
        +    x = 1
        +    return x + 1
        """)
    result = compute_coverage_changed_lines(tmp_path, diff)
    assert result == 1.0


def test_compute_coverage_changed_lines_dead_helper(tmp_path: Path):
    """The canonical dead-code refactor: a helper is added but never
    called. Tests still pass (they call the original function), but
    the helper's body lines have zero coverage → low fraction."""
    (tmp_path / "mod.py").write_text(
        dedent("""\
            def original():
                return 1

            def helper_never_used():
                a = 10
                b = 20
                return a + b
            """)
    )
    (tmp_path / "test_mod.py").write_text(
        dedent("""\
            from mod import original

            def test_original():
                assert original() == 1
            """)
    )
    # Pretend the proposer's diff added the four lines of helper_never_used
    # (the function def + 3 body lines). New-file lines 4..7.
    diff = dedent("""\
        --- a/mod.py
        +++ b/mod.py
        @@ -3,0 +4,4 @@
        +def helper_never_used():
        +    a = 10
        +    b = 20
        +    return a + b
        """)
    result = compute_coverage_changed_lines(tmp_path, diff)
    # `def` line is hit at import time; the 3 body lines are not. 1/4 = 0.25.
    # That's below the 0.5 self_mod gate threshold — exactly the signal
    # we built this axis to surface.
    assert result is not None
    assert result < 0.5


def test_compute_coverage_changed_lines_doc_only_diff_returns_none(
    tmp_path: Path,
):
    """A diff that only adds comments and blank lines has zero
    executable added lines → return None (no denominator to divide by).
    The recorder's None→1.0 collapse + the self_mod gate's None→pass
    behavior together make this a no-op for downstream consumers."""
    (tmp_path / "mod.py").write_text("x = 1\n")
    (tmp_path / "test_mod.py").write_text(
        "from mod import x\n\ndef test_x():\n    assert x == 1\n"
    )
    diff = dedent("""\
        --- a/mod.py
        +++ b/mod.py
        @@ -0,0 +1,2 @@
        +# new doc comment
        +
        """)
    assert compute_coverage_changed_lines(tmp_path, diff) is None


def test_compute_coverage_changed_lines_non_python_filtered(tmp_path: Path):
    """A markdown-only diff has no Python files → return None."""
    (tmp_path / "mod.py").write_text("x = 1\n")
    (tmp_path / "test_mod.py").write_text(
        "from mod import x\n\ndef test_x():\n    assert x == 1\n"
    )
    diff = dedent("""\
        --- a/README.md
        +++ b/README.md
        @@ -0,0 +1,1 @@
        +# new heading
        """)
    assert compute_coverage_changed_lines(tmp_path, diff) is None


def test_coverage_axis_none_becomes_vacuous_one():
    """v0.8 storage convention: a GraderResult with no coverage signal
    is recorded as 1.0 (matches the AST axis "no validation = 1.0"
    convention). The auto-merge gate reads the raw attribute, NOT this
    stored value, so the storage collapse is safe."""
    legacy = GraderResult(ruff_ok=True, pytest_ok=True, raw={})
    assert legacy.coverage_changed_lines is None
    assert _coverage_axis(legacy) == 1.0


def test_coverage_axis_real_zero_preserved():
    """A real 0.0 (every added line was unused) is recorded as 0.0 —
    the storage layer doesn't lie about a dead-code result. The auto-
    merge gate would have already blocked the merge by reading the
    raw float."""
    dead = GraderResult(
        ruff_ok=True, pytest_ok=True, raw={}, coverage_changed_lines=0.0
    )
    assert _coverage_axis(dead) == 0.0


def test_grader_result_to_axes_includes_coverage():
    """End-to-end shape check: AXES tuple membership + the dict has the
    new key with the right value."""
    from liquid_org.feedback.recorder import AXES

    r = GraderResult(
        ruff_ok=True, pytest_ok=True, raw={}, coverage_changed_lines=0.75
    )
    axes = grader_result_to_axes(r)
    assert "coverage_changed_lines" in AXES
    assert axes["coverage_changed_lines"] == 0.75
    # The v0.8 axis MUST NOT mutate the v0.1 composite.
    assert axes["composite"] == 1.0
    # The v0.7 fine-grained composite also does not include coverage.
    assert axes["composite_fine_grained"] == 1.0


def test_coverage_axis_persisted_in_raw_outcome_end_to_end():
    """The v0.8 coverage axis round-trips through `record_outcome_for_graph`
    and shows up in `org_graphs.raw_outcome["axes"]`. Mirrors the existing
    v0.7 `test_composite_fine_grained_persisted_in_raw_outcome` test."""
    import sqlalchemy as sa

    from liquid_org.feedback.recorder import record_outcome_for_graph
    from liquid_org.orgs.schema import org_edges, org_graphs, org_nodes
    from liquid_org.store.db import create_all, make_engine
    from liquid_org.talents.seeds import seed_talents_into

    engine = make_engine("sqlite:///:memory:")
    create_all(engine)
    seed_talents_into(engine)
    # Single-node graph; cribbed from test_recorder.py's _insert_graph.
    with engine.begin() as conn:
        conn.execute(
            org_graphs.insert().values(
                id="g-cov",
                task_signature_v2={
                    "embedding": "",
                    "tool_requirements": [],
                    "decision_depth": "multi-step",
                    "output_modality": "code-patch",
                },
                runtime_config={"runtime": "langgraph", "topology": "linear"},
            )
        )
        conn.execute(
            org_nodes.insert().values(
                graph_id="g-cov",
                talent_id="t-code-reader",
                node_label="reader",
                ordinal=0,
            )
        )
        # No edges needed for a single-node graph; org_edges left untouched.
        _ = org_edges

    result = GraderResult(
        ruff_ok=True,
        pytest_ok=True,
        raw={},
        coverage_changed_lines=0.42,
    )
    record_outcome_for_graph(
        "g-cov", result, task_class="code_refactor", engine=engine
    )

    with engine.connect() as conn:
        row = conn.execute(
            sa.select(org_graphs).where(org_graphs.c.id == "g-cov")
        ).one()
    axes = row.raw_outcome["axes"]
    assert axes["coverage_changed_lines"] == 0.42
    # v0.1 and v0.7 axes unchanged by the coverage data.
    assert axes["composite"] == 1.0
    assert axes["composite_fine_grained"] == 1.0


def test_coverage_axis_zeroed_on_no_op():
    """`change_applied=False` zeros every axis (including v0.8) — the
    grader was looking at the unchanged baseline, so even a high
    coverage number can't be credited."""
    import sqlalchemy as sa

    from liquid_org.feedback.recorder import AXES, record_outcome_for_graph
    from liquid_org.orgs.schema import org_graphs, org_nodes
    from liquid_org.store.db import create_all, make_engine
    from liquid_org.talents.seeds import seed_talents_into

    engine = make_engine("sqlite:///:memory:")
    create_all(engine)
    seed_talents_into(engine)
    with engine.begin() as conn:
        conn.execute(
            org_graphs.insert().values(
                id="g-noop-cov",
                task_signature_v2={
                    "embedding": "",
                    "tool_requirements": [],
                    "decision_depth": "multi-step",
                    "output_modality": "code-patch",
                },
                runtime_config={"runtime": "langgraph", "topology": "linear"},
            )
        )
        conn.execute(
            org_nodes.insert().values(
                graph_id="g-noop-cov",
                talent_id="t-code-reader",
                node_label="reader",
                ordinal=0,
            )
        )

    result = GraderResult(
        ruff_ok=True,
        pytest_ok=True,
        raw={},
        coverage_changed_lines=1.0,
    )
    record_outcome_for_graph(
        "g-noop-cov",
        result,
        task_class="code_refactor",
        engine=engine,
        change_applied=False,
        no_op_reason="proposer emitted no detectable diff",
    )
    with engine.connect() as conn:
        row = conn.execute(
            sa.select(org_graphs).where(org_graphs.c.id == "g-noop-cov")
        ).one()
    for axis in AXES:
        assert row.raw_outcome["axes"][axis] == 0.0, axis


def test_self_mod_threshold_is_a_tunable_constant():
    """The threshold lives as a module-level constant so it can be
    tuned without touching `run_self_mod_attempt`'s control flow."""
    from liquid_org.orchestration import self_mod

    assert hasattr(self_mod, "COVERAGE_VACUOUS_THRESHOLD")
    assert 0.0 <= self_mod.COVERAGE_VACUOUS_THRESHOLD <= 1.0


# ---------------------------------------------------------------------------
# Self-mod gate decision: extracted into _gate_decision so the v0.8
# vacuous-coverage branch is unit-testable without spinning up the full
# compose_and_run / worktree / pytest flow.
# ---------------------------------------------------------------------------


def test_gate_decision_tests_fail_takes_priority():
    """A failing pytest preempts every other check — coverage and
    allowlist are downstream signals that only matter if the suite
    is green."""
    from liquid_org.orchestration.self_mod import _gate_decision

    assert (
        _gate_decision(tests_passed=False, allowlist_ok=True, coverage_changed=1.0)
        == "tests"
    )
    assert (
        _gate_decision(tests_passed=False, allowlist_ok=False, coverage_changed=0.0)
        == "tests"
    )


def test_gate_decision_scope_check_runs_before_coverage():
    """An off-allowlist diff is rejected even if coverage looks
    perfect — a 100%-covered out-of-scope edit is still out-of-scope."""
    from liquid_org.orchestration.self_mod import _gate_decision

    assert (
        _gate_decision(tests_passed=True, allowlist_ok=False, coverage_changed=1.0)
        == "scope"
    )


def test_gate_decision_blocks_vacuous_when_coverage_below_threshold():
    """The v0.8 dead-code refusal: coverage < threshold → 'vacuous'."""
    from liquid_org.orchestration.self_mod import _gate_decision

    assert (
        _gate_decision(
            tests_passed=True, allowlist_ok=True, coverage_changed=0.0
        )
        == "vacuous"
    )
    assert (
        _gate_decision(
            tests_passed=True, allowlist_ok=True, coverage_changed=0.25
        )
        == "vacuous"
    )
    # Below threshold exactly at 0.49 still trips.
    assert (
        _gate_decision(
            tests_passed=True,
            allowlist_ok=True,
            coverage_changed=0.49,
            threshold=0.5,
        )
        == "vacuous"
    )


def test_gate_decision_passes_at_or_above_threshold():
    """Coverage >= threshold passes the gate (no failure_reason)."""
    from liquid_org.orchestration.self_mod import _gate_decision

    assert (
        _gate_decision(
            tests_passed=True, allowlist_ok=True, coverage_changed=0.5
        )
        is None
    )
    assert (
        _gate_decision(
            tests_passed=True, allowlist_ok=True, coverage_changed=1.0
        )
        is None
    )


def test_gate_decision_none_coverage_passes_when_no_python_added():
    """v1.5 GOODHART-3 update: a None `coverage_changed` PASSES only
    when the diff did NOT add executable Python lines (e.g., a YAML
    config self-mod, or a doc-only diff that the upstream vacuous-diff
    gate would have already filtered out). Without Python adds, the
    coverage subprocess has nothing to measure and None is the
    legitimate 'no signal' case.
    """
    from liquid_org.orchestration.self_mod import _gate_decision

    assert (
        _gate_decision(
            tests_passed=True,
            allowlist_ok=True,
            coverage_changed=None,
            diff_has_executable_py=False,
        )
        is None
    )


def test_gate_decision_none_coverage_fails_on_real_python_diff():
    """v1.5 GOODHART-3: None coverage on a diff that DID add executable
    Python lines is a tooling crash on a real diff. We fail with the
    `coverage_no_signal` tag rather than vacuously PASS — the pre-
    goodhart-3 behavior silently disabled the coverage gate any time
    the subprocess crashed."""
    from liquid_org.orchestration.self_mod import _gate_decision

    assert (
        _gate_decision(
            tests_passed=True,
            allowlist_ok=True,
            coverage_changed=None,
            diff_has_executable_py=True,
        )
        == "coverage_no_signal"
    )


def test_gate_decision_threshold_is_configurable():
    """Caller-supplied threshold overrides the module default."""
    from liquid_org.orchestration.self_mod import _gate_decision

    # With a stricter threshold (0.8), 0.75 is now vacuous.
    assert (
        _gate_decision(
            tests_passed=True,
            allowlist_ok=True,
            coverage_changed=0.75,
            threshold=0.8,
        )
        == "vacuous"
    )
    # With a looser threshold (0.1), 0.25 is now fine.
    assert (
        _gate_decision(
            tests_passed=True,
            allowlist_ok=True,
            coverage_changed=0.25,
            threshold=0.1,
        )
        is None
    )


def test_intersect_coverage_normalizes_dotfile_path_prefix():
    """Regression: key normalization used lstrip('./'), which strips ANY
    leading '.'/'/' run — so a dotfile path './.hidden/mod.py' became
    'hidden/mod.py', the lookup missed, and every added line was miscounted
    as unhit (fraction 0.0). removeprefix('./') strips only the prefix."""
    report = {"files": {"./.hidden/mod.py": {"executed_lines": [1, 2, 3]}}}
    added = {".hidden/mod.py": {1, 2}}
    # Both added lines are executed → 1.0. Under the lstrip bug this was 0.0.
    assert _intersect_coverage(report, added) == 1.0


def test_intersect_coverage_plain_relative_prefix_still_normalized():
    """The common './pkg/x.py' case keeps working (prefix stripped once)."""
    report = {"files": {"./pkg/x.py": {"executed_lines": [10]}}}
    added = {"pkg/x.py": {10, 11}}
    assert _intersect_coverage(report, added) == 0.5  # 1 of 2 added lines hit
