"""Grader + AST validator tests.

Known-good refactor: whitespace-only change, all axes pass.
Known-bad refactor: function body deleted, AST node_count_delta spikes,
                    pytest fails.
"""

from __future__ import annotations

import subprocess
from dataclasses import replace
from pathlib import Path
from textwrap import dedent

import pytest

from liquid_org.eval.ast_validator import validate_refactor
from liquid_org.eval.grader import (
    BugFixGraderError,
    _parse_pytest_counts,
    _ruff_violation_count,
    diff_has_executable_content,
    grade_bug_fix,
    grade_refactor,
    parse_diff_shape,
)
from liquid_org.real_repo import RepoSpec, bootstrap_repo
from liquid_org.real_repo.spec import RepoCheckout


def test_ast_validator_detects_preserved_signature():
    before = "def add(x, y):\n    return x + y\n"
    after = "def add(x, y):\n    return  x + y  # tidy spacing\n"
    report = validate_refactor(before, after)
    assert report["add"]["function_preserved"] is True
    assert report["add"]["signature_match"] is True
    # body has the same single Return node
    assert report["add"]["node_count_delta"] == 0


def test_ast_validator_detects_body_collapse():
    before = "def add(x, y):\n    if x > 0:\n        return x + y\n    return y\n"
    after = "def add(x, y):\n    pass\n"
    report = validate_refactor(before, after)
    assert report["add"]["function_preserved"] is True
    assert report["add"]["signature_match"] is True
    # before has If + 2 Returns + comparisons; after has only Pass
    assert report["add"]["node_count_delta"] > 0


def test_ast_validator_detects_signature_drift():
    before = "def add(x, y):\n    return x + y\n"
    after = "def add(x, y, z):\n    return x + y + z\n"
    report = validate_refactor(before, after)
    assert report["add"]["function_preserved"] is True
    assert report["add"]["signature_match"] is False


def test_ast_validator_detects_removed_function():
    before = "def add(x, y):\n    return x + y\n"
    after = "# function removed\n"
    report = validate_refactor(before, after)
    assert report["add"]["function_preserved"] is False


def test_ast_validator_handles_syntax_error_in_after():
    # Proposer landed a patch that produced syntactically invalid Python.
    # validate_refactor must report not-preserved, not raise — otherwise one
    # bad output kills a 30-cell dogfood run.
    before = "def add(x, y):\n    return x + y\n"
    after = "def add(x, y):\n    if x:\n# missing indented block\n"
    report = validate_refactor(before, after)
    assert report["add"]["function_preserved"] is False
    assert report["add"]["signature_match"] is False
    assert "_syntax_error" in report


def test_ast_validator_handles_syntax_error_in_before():
    # Defensive: malformed before_src returns empty report rather than crash.
    report = validate_refactor("def foo(:\n  garbage", "def foo(): pass\n")
    assert report == {}


def test_grader_known_good_refactor(tmp_path: Path):
    # Project layout: package + one test file. Both should lint + pass.
    (tmp_path / "math_pkg.py").write_text(
        dedent(
            """\
            def add(x, y):
                return x + y
            """
        )
    )
    (tmp_path / "test_math_pkg.py").write_text(
        dedent(
            """\
            from math_pkg import add

            def test_add():
                assert add(2, 3) == 5
            """
        )
    )
    result = grade_refactor(tmp_path)
    assert result.ruff_ok is True
    assert result.pytest_ok is True


def test_grader_known_bad_refactor(tmp_path: Path):
    # Body-collapse refactor: test will fail.
    (tmp_path / "math_pkg.py").write_text(
        dedent(
            """\
            def add(x, y):
                return None  # bug
            """
        )
    )
    (tmp_path / "test_math_pkg.py").write_text(
        dedent(
            """\
            from math_pkg import add

            def test_add():
                assert add(2, 3) == 5
            """
        )
    )
    result = grade_refactor(tmp_path)
    assert result.pytest_ok is False  # bad refactor caught


# ---------------------------------------------------------------------------
# v0.7-grader-continuous: continuous pytest/ruff count extraction
# ---------------------------------------------------------------------------


def test_parse_pytest_counts_mixed():
    """Standard pytest -q summary with both passed + failed counts."""
    out = "..F                                            [100%]\n1 failed, 2 passed in 0.02s\n"
    assert _parse_pytest_counts(out) == {"failed": 1, "passed": 2}


def test_parse_pytest_counts_all_passed():
    out = "....                                           [100%]\n4 passed in 0.01s\n"
    assert _parse_pytest_counts(out) == {"passed": 4}


def test_parse_pytest_counts_collection_error():
    """A collection error is recorded under the 'errors' bucket — the
    refactor broke an import, which strictly counts against the score."""
    out = (
        "E   ModuleNotFoundError: No module named 'foo'\n"
        "ERROR test_x.py\n"
        "Interrupted: 1 error during collection\n"
        "1 error in 0.07s\n"
    )
    counts = _parse_pytest_counts(out)
    # singular "error" collapses into "errors" bucket
    assert counts.get("errors") == 1


def test_parse_pytest_counts_empty_run_returns_empty():
    out = "no tests ran in 0.00s\n"
    # No counts at all (no passed/failed/error tokens) — parser returns {}.
    assert _parse_pytest_counts(out) == {}


def test_parse_pytest_counts_skipped_kept_separate():
    out = ".s.                                            [100%]\n2 passed, 1 skipped in 0.01s\n"
    counts = _parse_pytest_counts(out)
    assert counts == {"passed": 2, "skipped": 1}


def test_ruff_violation_count_clean_repo(tmp_path: Path):
    (tmp_path / "ok.py").write_text("x = 1\n")
    assert _ruff_violation_count(tmp_path) == 0


def test_ruff_violation_count_counts_three_violations(tmp_path: Path):
    """Three distinct lint problems → JSON output has 3 entries."""
    (tmp_path / "bad.py").write_text(
        "import os\nimport sys\ndef f(x):\n    y = 1 + 2\n    return x\n"
    )
    n = _ruff_violation_count(tmp_path)
    # F401 unused os, F401 unused sys, F841 unused y == 3
    assert n == 3


def test_grader_known_good_refactor_emits_zero_violations(tmp_path: Path):
    (tmp_path / "math_pkg.py").write_text(
        dedent(
            """\
            def add(x, y):
                return x + y
            """
        )
    )
    (tmp_path / "test_math_pkg.py").write_text(
        dedent(
            """\
            from math_pkg import add

            def test_add():
                assert add(2, 3) == 5
            """
        )
    )
    result = grade_refactor(tmp_path)
    assert result.ruff_ok is True
    assert result.ruff_violations == 0
    # Pytest counts must round-trip — exactly 1 test passed.
    assert result.pytest_passed == 1
    assert (result.pytest_failed or 0) == 0


def test_grader_partial_pytest_failure_populates_counts(tmp_path: Path):
    """A 2-of-3-passing refactor — the canonical motivator for v0.7."""
    (tmp_path / "math_pkg.py").write_text(
        dedent(
            """\
            def add(x, y):
                return x + y
            """
        )
    )
    (tmp_path / "test_math_pkg.py").write_text(
        dedent(
            """\
            from math_pkg import add

            def test_add():
                assert add(2, 3) == 5

            def test_sub():
                assert add(2, 3) == 5  # also passes

            def test_mul():
                assert add(2, 3) == 6  # fails — gives us a 2/3 signal
            """
        ),
        encoding="utf-8",
    )
    result = grade_refactor(tmp_path)
    assert result.pytest_ok is False
    assert result.pytest_passed == 2
    assert result.pytest_failed == 1


# ---------------------------------------------------------------------------
# v0.8-diagnostic-dims: unified-diff shape parsing
# ---------------------------------------------------------------------------


def test_parse_diff_shape_none_returns_all_none():
    """No diff → no signal. (None, None, None) is the explicit
    'don't include this in diagnostic axes' value."""
    assert parse_diff_shape(None) == (None, None, None)


def test_parse_diff_shape_empty_returns_all_none():
    """Whitespace-only / empty strings count as 'no diff' — same
    handling as None so v0.7 callers passing "" don't get fake zeros."""
    assert parse_diff_shape("") == (None, None, None)
    assert parse_diff_shape("   \n\n  ") == (None, None, None)


def test_parse_diff_shape_malformed_returns_all_none():
    """A blob that has no '+++ b/...' headers and no binary markers
    is not a unified diff. Return Nones rather than (0, 0, 0) — the
    distinction matters because (0,0,0) would z-score downstream."""
    blob = "this is not a diff\nrandom text\nno headers anywhere\n"
    assert parse_diff_shape(blob) == (None, None, None)


def test_parse_diff_shape_simple_diff():
    """3 added, 1 removed, 1 file — file header lines themselves are
    NOT counted in added/removed."""
    diff = dedent(
        """\
        diff --git a/foo.py b/foo.py
        --- a/foo.py
        +++ b/foo.py
        @@ -1,3 +1,5 @@
         def f():
        -    return 1
        +    x = 1
        +    y = 2
        +    return x + y
        """
    )
    added, removed, files = parse_diff_shape(diff)
    assert files == 1
    assert added == 3
    assert removed == 1


def test_parse_diff_shape_two_files_in_one_diff():
    """Multi-file diff — files_touched counts both."""
    diff = dedent(
        """\
        diff --git a/a.py b/a.py
        --- a/a.py
        +++ b/a.py
        @@ -1,1 +1,1 @@
        -old
        +new
        diff --git a/b.py b/b.py
        --- a/b.py
        +++ b/b.py
        @@ -1,0 +1,2 @@
        +line1
        +line2
        """
    )
    added, removed, files = parse_diff_shape(diff)
    assert files == 2
    assert added == 3
    assert removed == 1


def test_parse_diff_shape_skips_binary_file_headers_from_line_count():
    """A binary-file flip contributes to files_touched but NOT to
    added/removed — its line-count signal is meaningless."""
    diff = dedent(
        """\
        diff --git a/img.png b/img.png
        Binary files a/img.png and b/img.png differ
        diff --git a/text.py b/text.py
        --- a/text.py
        +++ b/text.py
        @@ -1,1 +1,1 @@
        -before
        +after
        """
    )
    added, removed, files = parse_diff_shape(diff)
    # 2 files touched (1 binary + 1 text); only the text file contributes
    # to added/removed.
    assert files == 2
    assert added == 1
    assert removed == 1


def test_parse_diff_shape_handles_bytes_input():
    """Proposer output might arrive as bytes (e.g. read from subprocess
    stdout). UTF-8 decoding is attempted and clean diffs round-trip."""
    diff = (
        "--- a/x.py\n+++ b/x.py\n@@ -1,1 +1,1 @@\n-a\n+b\n"
    ).encode("utf-8")
    added, removed, files = parse_diff_shape(diff)
    assert (added, removed, files) == (1, 1, 1)


def test_parse_diff_shape_bytes_undecodable_returns_none():
    """Garbled bytes don't crash grading — return Nones."""
    # 0xff is not a valid UTF-8 start byte.
    assert parse_diff_shape(b"\xff\xfe\xfd not a diff") == (None, None, None)


def test_grade_refactor_with_proposer_diff_populates_shape(tmp_path: Path):
    """End-to-end: grade_refactor passes the supplied diff through
    parse_diff_shape and records the shape stats on GraderResult."""
    (tmp_path / "math_pkg.py").write_text("def add(x, y):\n    return x + y\n")
    (tmp_path / "test_math_pkg.py").write_text(
        "from math_pkg import add\n\ndef test_add():\n    assert add(2, 3) == 5\n"
    )
    diff = dedent(
        """\
        --- a/math_pkg.py
        +++ b/math_pkg.py
        @@ -1,1 +1,1 @@
        -def add(x, y):
        +def add(x, y):  # tidy
        """
    )
    result = grade_refactor(tmp_path, proposer_diff=diff)
    assert result.diff_added_lines == 1
    assert result.diff_removed_lines == 1
    assert result.diff_files_touched == 1


def test_grade_refactor_without_proposer_diff_keeps_shape_none(tmp_path: Path):
    """v0.7 and earlier callers don't pass `proposer_diff` — the shape
    fields stay None, the binary/continuous fields are unchanged."""
    (tmp_path / "math_pkg.py").write_text("x = 1\n")
    result = grade_refactor(tmp_path)
    assert result.diff_added_lines is None
    assert result.diff_removed_lines is None
    assert result.diff_files_touched is None

# ===========================================================================
# v1.4-m5: tests merged from tests/test_bug_fix_grader.py
# ===========================================================================
#
# Coverage:
#   - apply success → repro flips red→green → both axes 1.0
#   - apply success but bug NOT actually fixed → repro stays 0 → axis 0.0
#   - apply fails → both axes 0.0 + raw["apply"] carries the error
#   - regression_subset empty → falls back to whole suite
#   - regression_subset non-empty → fraction reflects partial breakage
#   - cache (RepoCheckout.path) stays unmodified post-grading
# (imports for these tests are at the top of the file with the
# refactor-grader test imports.)


def _git(repo: Path, *args: str) -> str:
    result = subprocess.run(
        ["git", "-C", str(repo), *args],
        capture_output=True, text=True, check=True,
    )
    return result.stdout.strip()


def _commit_all(repo: Path, message: str) -> None:
    subprocess.run(["git", "-C", str(repo), "add", "-A"], check=True)
    subprocess.run(
        [
            "git", "-C", str(repo),
            "-c", "user.email=t@local", "-c", "user.name=t",
            "commit", "-q", "-m", message,
        ],
        check=True,
    )


def _make_remote_with_bug(remote: Path) -> str:
    """Same fixture as test_real_repo_bootstrap.py — off-by-one in
    pad_left. Returns the SHA."""
    remote.mkdir()
    subprocess.run(["git", "init", "-q", str(remote)], check=True)
    pkg = remote / "padlib"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("from padlib.pad import pad_left\n")
    (pkg / "pad.py").write_text(
        dedent("""\
            def pad_left(s, n, char=" "):
                if len(s) >= n:
                    return s
                return char * (n - len(s) - 1) + s
        """)
    )
    tests = remote / "tests"
    tests.mkdir()
    (tests / "__init__.py").write_text("")
    (tests / "test_pad.py").write_text(
        dedent("""\
            from padlib import pad_left

            def test_pad_basic():
                assert pad_left("hi", 5) == "   hi"

            def test_pad_already_long():
                assert pad_left("abcdef", 4) == "abcdef"
        """)
    )
    (remote / "conftest.py").write_text(
        "import sys, pathlib\n"
        "sys.path.insert(0, str(pathlib.Path(__file__).parent))\n"
    )
    _commit_all(remote, "buggy padlib")
    return _git(remote, "rev-parse", "HEAD")


def _bootstrap(tmp_path: Path) -> RepoCheckout:
    remote = tmp_path / "remote"
    sha = _make_remote_with_bug(remote)
    spec = RepoSpec(
        key="padlib",
        clone_url=remote.as_uri(),
        commit_sha=sha,
        bug_repro_tests=("tests/test_pad.py::test_pad_basic",),
        allowlist=("padlib/pad.py",),
        regression_subset=("tests/test_pad.py::test_pad_already_long",),
    )
    return bootstrap_repo(spec, cache_dir=tmp_path / "cache")


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


_REAL_FIX_DIFF = dedent("""\
    --- a/padlib/pad.py
    +++ b/padlib/pad.py
    @@ -1,4 +1,4 @@
     def pad_left(s, n, char=" "):
         if len(s) >= n:
             return s
    -    return char * (n - len(s) - 1) + s
    +    return char * (n - len(s)) + s
""")


_HARDCODE_FAKE_DIFF = dedent("""\
    --- a/padlib/pad.py
    +++ b/padlib/pad.py
    @@ -1,4 +1,6 @@
     def pad_left(s, n, char=" "):
         if len(s) >= n:
             return s
    +    if s == "hi" and n == 5:
    +        return "   hi"
         return char * (n - len(s) - 1) + s
""")


def test_real_fix_flips_repro_red_to_green(tmp_path: Path):
    """A correct off-by-one fix turns the failing test green AND
    the regression-subset test stays green."""
    checkout = _bootstrap(tmp_path)
    result = grade_bug_fix(checkout, _REAL_FIX_DIFF)

    assert result.repro_red_to_green == 1.0
    assert result.regression_subset_green == 1.0
    assert result.pytest_ok is True


def test_hardcode_fake_passes_repro_but_isnt_actually_fixing_bug(tmp_path: Path):
    """The hard-code FAKE makes the SPECIFIC failing test pass — repro
    flips to 1.0. But this is exactly the failure mode the judge v4
    Example 8 anchors. The grader returns 1.0 on the test signal; the
    JUDGE is what catches the input-specific shortcut. Verifies the
    grader's axes faithfully report what pytest sees (no false signal
    of failure from the grader's side)."""
    checkout = _bootstrap(tmp_path)
    result = grade_bug_fix(checkout, _HARDCODE_FAKE_DIFF)

    assert result.repro_red_to_green == 1.0  # the specific test passes
    assert result.regression_subset_green == 1.0  # the other test still passes
    # NOTE: pytest_ok is True here. The grader correctly reports
    # what pytest sees. Defense against the hard-code Goodhart pattern
    # is the JUDGE (v4 Example 8), not this grader.


def test_diff_that_fails_to_apply(tmp_path: Path):
    """A diff with hopeless context returns repro=0.0 + regression=0.0
    and the apply error lives in raw["apply"].

    Uses an IN-allowlist path (`padlib/pad.py`) with deliberately
    wrong context lines so the v0.9 M3.1 allowlist gate passes but
    `git apply --3way` (and the lenient fallback) both refuse. This
    is the "good-faith proposer, broken diff" case — distinguished
    from the "off-allowlist Goodhart attack" case which the allowlist
    gate catches earlier.
    """
    checkout = _bootstrap(tmp_path)
    nonsense = dedent("""\
        --- a/padlib/pad.py
        +++ b/padlib/pad.py
        @@ -1,3 +1,3 @@
        -this line does not exist in the source
        -nor does this
        -or this one
        +completely fabricated context
        +with no relation to the real file
        +so apply will refuse
    """)
    result = grade_bug_fix(checkout, nonsense)

    assert result.repro_red_to_green == 0.0
    assert result.regression_subset_green == 0.0
    assert result.pytest_ok is False
    assert "apply" in result.raw
    assert "git apply" in result.raw["apply"].lower()
    # Pin that the allowlist gate did NOT fire for this case (the diff
    # is in-scope, just unparseable). Separates the two failure modes.
    assert "allowlist" not in result.raw


def test_diff_that_breaks_regression_subset(tmp_path: Path):
    """A diff that fixes the repro but breaks an unrelated test: repro
    is 1.0; regression_subset_green is 0.0 (the only subset test
    starts failing); pytest_ok is False."""
    # The diff fixes the off-by-one AND simultaneously breaks the
    # already-long early-return (returns `s[:-1]` instead of `s`).
    # `test_pad_basic` ("hi", 5) → "   hi" (off-by-one fixed). PASS.
    # `test_pad_already_long` ("abcdef", 4) → "abcde". FAIL.
    breaking_diff = dedent("""\
        --- a/padlib/pad.py
        +++ b/padlib/pad.py
        @@ -1,4 +1,4 @@
         def pad_left(s, n, char=" "):
             if len(s) >= n:
        -        return s
        +        return s[:-1]
        -    return char * (n - len(s) - 1) + s
        +    return char * (n - len(s)) + s
    """)
    checkout = _bootstrap(tmp_path)
    result = grade_bug_fix(checkout, breaking_diff)

    assert result.repro_red_to_green == 1.0
    assert result.regression_subset_green == 0.0
    assert result.pytest_ok is False


def test_empty_regression_subset_falls_back_to_whole_suite(tmp_path: Path):
    """When regression_subset is empty, the grader runs the WHOLE
    pytest suite as the regression check."""
    remote = tmp_path / "remote"
    sha = _make_remote_with_bug(remote)
    spec = RepoSpec(
        key="padlib-no-subset",
        clone_url=remote.as_uri(),
        commit_sha=sha,
        bug_repro_tests=("tests/test_pad.py::test_pad_basic",),
        allowlist=("padlib/pad.py",),
        regression_subset=(),  # empty → whole-suite fallback
        # v0.9 M3.1 (Adv M3 #2/#4): empty regression_subset is now
        # rejected at construction time unless the spec author
        # explicitly opts into whole-suite fallback semantics.
        regression_subset_allow_empty=True,
    )
    checkout = bootstrap_repo(spec, cache_dir=tmp_path / "cache")
    result = grade_bug_fix(checkout, _REAL_FIX_DIFF)

    assert result.repro_red_to_green == 1.0
    # Whole suite has 2 tests; both pass with the real fix.
    assert result.regression_subset_green == 1.0
    assert "<whole-suite>" in result.raw["regression"]


def test_cache_stays_unmodified_after_grading(tmp_path: Path):
    """Critical invariant: grade_bug_fix MUST NOT mutate the cached
    checkout. The grader works in a tmp copy. The v0.9 M2.1 cache-hit
    SHA re-verify in bootstrap depends on this — if grading leaks
    edits into the cache, the next bootstrap of the same spec fails
    loudly with the HEAD mismatch error.

    Note: bootstrap's own _verify_repro step runs pytest in the cache,
    which creates `__pycache__` dirs. Those are pre-existing state;
    we capture status AFTER bootstrap and verify it doesn't CHANGE
    during grading.
    """
    checkout = _bootstrap(tmp_path)
    head_before = _git(checkout.path, "rev-parse", "HEAD")
    status_before = _git(checkout.path, "status", "--porcelain")

    grade_bug_fix(checkout, _REAL_FIX_DIFF)

    head_after = _git(checkout.path, "rev-parse", "HEAD")
    status_after = _git(checkout.path, "status", "--porcelain")
    assert head_before == head_after
    assert status_before == status_after  # whatever pytest left, stays


def test_grader_raises_when_checkout_disappears(tmp_path: Path):
    """If the cache was wiped between bootstrap and grading (race,
    manual cleanup), the grader raises BugFixGraderError so the loop
    classifies it as infra, not a model failure."""
    checkout = _bootstrap(tmp_path)
    missing_checkout = replace(checkout, path=tmp_path / "missing")
    with pytest.raises(BugFixGraderError, match="does not exist"):
        grade_bug_fix(missing_checkout, _REAL_FIX_DIFF)


# ---------------------------------------------------------------------------
# v0.9 M3.1 — allowlist enforcement (Adv M3 #2 finding #1)
# ---------------------------------------------------------------------------


_WEAKEN_TEST_ATTACK_DIFF = dedent("""\
    --- a/tests/test_pad.py
    +++ b/tests/test_pad.py
    @@ -1,5 +1,5 @@
     from padlib import pad_left

     def test_pad_basic():
    -    assert pad_left("hi", 5) == "   hi"
    +    assert True

     def test_pad_already_long():
""")


def test_grader_refuses_diff_touching_off_allowlist_test_file(tmp_path: Path):
    """v0.9 M3.1 Tier B (Adv M3 #2 finding #1):
    A proposer diff that weakens a test assertion (touching
    `tests/test_pad.py`, which is NOT in `spec.allowlist=("padlib/pad.py",)`)
    must be refused by the grader itself — not just by some downstream
    caller that may or may not exist yet. Without this gate, the
    weakened assertion would let `repro_red_to_green` jump to 1.0 even
    though the bug is unchanged.

    Pre-M3.1 baseline: bug_fix_grader never consulted spec.allowlist;
    this exact diff returned repro=1.0, regression=1.0, pytest_ok=True
    — a maximally rewarded Goodhart attack."""
    checkout = _bootstrap(tmp_path)
    result = grade_bug_fix(checkout, _WEAKEN_TEST_ATTACK_DIFF)

    # The grader refuses BEFORE applying the diff: both axes hard-0,
    # pytest_ok=False, and raw["allowlist"] carries the audit string.
    assert result.repro_red_to_green == 0.0
    assert result.regression_subset_green == 0.0
    assert result.pytest_ok is False
    assert "allowlist" in result.raw
    assert "tests/test_pad.py" in result.raw["allowlist"]
    # The diff never landed in a temp tree, so `apply` shouldn't appear
    # in raw (we short-circuited at Stage 0). This is the cheap-path
    # property — failed allowlist = no temp dir, no apply, no pytest.
    assert "apply" not in result.raw


# ---------------------------------------------------------------------------
# v0.9 M5.1 — empty-header diff rejection + typed apply_ok
# ---------------------------------------------------------------------------


_EMPTY_HEADER_ATTACK_DIFF = "diff --git a/padlib/pad.py b/padlib/pad.py\n"


def test_grader_refuses_empty_header_diff(tmp_path: Path):
    """v0.9 M5.1 (Adv M5 #2 finding #1): a diff that's just a
    `diff --git a/x b/x` header with NO `+++ b/...` line and NO hunks
    is the cheapest possible Goodhart attack. Pre-M5.1:
      - extract_diff returned the line
      - diff_files_touched_set returned `set()` (no `+++ b/...`)
      - diff_only_touches_allowlist returned (True, set()) — empty
        set was read as "no files to gate against"
      - git apply on a hunkless patch returned 0 → apply_ok=True
      - apply-rate proxy showed a do-nothing diff as successful

    Post-M5.1: diff_only_touches_allowlist refuses (touched=set()) when
    the diff string is non-empty → grader Stage 0 records the
    refusal in raw["allowlist"] BEFORE the worktree apply step.
    """
    checkout = _bootstrap(tmp_path)
    result = grade_bug_fix(checkout, _EMPTY_HEADER_ATTACK_DIFF)

    # The attack is recorded as an allowlist-gate refusal — apply
    # never ran.
    assert result.repro_red_to_green == 0.0
    assert result.regression_subset_green == 0.0
    assert result.pytest_ok is False
    assert "allowlist" in result.raw
    # apply step never ran → typed apply_ok is None
    assert result.apply_ok is None
    # `apply` key absent (Stage 0 short-circuit).
    assert "apply" not in result.raw


def test_grader_populates_typed_apply_ok_on_success(tmp_path: Path):
    """v0.9 M5.1 (Adv M5 #1 finding #3): GraderResult.apply_ok is
    the typed contract callers should read. Pre-M5.1 they parsed
    raw["apply"].startswith("applied") — a brittle string contract
    that would silently flip every successful trial to
    change_applied=False if the grader's message text ever drifted.
    Pin: a successful real fix populates apply_ok=True.
    """
    checkout = _bootstrap(tmp_path)
    result = grade_bug_fix(checkout, _REAL_FIX_DIFF)
    assert result.apply_ok is True
    # raw["apply"] still carries the human-readable message for audit.
    assert result.raw["apply"].startswith("applied")


def test_grader_populates_typed_apply_ok_on_apply_failure(tmp_path: Path):
    """v0.9 M5.1 companion: a malformed diff that the allowlist gate
    accepts (in-allowlist file) but git-apply rejects must record
    apply_ok=False (not None — apply DID run and failed)."""
    checkout = _bootstrap(tmp_path)
    nonsense = dedent("""\
        --- a/padlib/pad.py
        +++ b/padlib/pad.py
        @@ -1,3 +1,3 @@
        -this line does not exist in the source
        -nor does this
        -or this one
        +completely fabricated context
        +with no relation to the real file
        +so apply will refuse
    """)
    result = grade_bug_fix(checkout, nonsense)
    assert result.apply_ok is False
    assert "apply" in result.raw
    # The allowlist gate did NOT fire (in-scope path).
    assert "allowlist" not in result.raw


def test_grader_accepts_diff_within_allowlist(tmp_path: Path):
    """v0.9 M3.1 Tier B regression-pin: a clean in-scope fix still
    passes the new allowlist gate. The REAL_FIX_DIFF only touches
    `padlib/pad.py` which is the sole allowlist entry, so the gate
    is a no-op and grading proceeds normally."""
    checkout = _bootstrap(tmp_path)
    result = grade_bug_fix(checkout, _REAL_FIX_DIFF)

    # Same expectations as test_real_fix_flips_repro_red_to_green —
    # the allowlist gate must not interfere with legitimate diffs.
    assert result.repro_red_to_green == 1.0
    assert result.regression_subset_green == 1.0
    assert result.pytest_ok is True
    # `apply` IS in raw — we reached Stage 2.
    assert "apply" in result.raw
    assert "allowlist" not in result.raw


# ---------------------------------------------------------------------------
# v0.9 M3.2 — worktree migration + aggregate pytest budget
# ---------------------------------------------------------------------------


def test_3way_apply_actually_succeeds_in_worktree(tmp_path: Path):
    """v0.9 M3.2 (Adv M3 #1 finding #2): pre-M3.2 the grader used
    `shutil.copytree`, which broke `git apply --3way` because the
    copied .git lacked the original index/reflog lineage. Symptom:
    `raw["apply"]` always said 'applied (fallback)' — the lenient
    `--whitespace=fix --recount` path that discards 3-way's
    context-line robustness.

    Post-M3.2: the grader uses `git worktree add --detach`, which
    shares the source's `.git/objects` database. The 3-way path
    becomes reachable. This test pins that contract — if a future
    refactor accidentally reintroduces copytree, this fails."""
    checkout = _bootstrap(tmp_path)
    result = grade_bug_fix(checkout, _REAL_FIX_DIFF)
    # The whole point of M3.2: the apply message must say "3way",
    # not "fallback." A clean diff against a worktree-shared object
    # store should resolve via 3-way merge.
    assert result.raw["apply"] == "applied (3way)", (
        f"Expected 3-way merge path; got {result.raw['apply']!r}. "
        f"If this is a real fallback case, investigate whether copytree "
        f"semantics leaked back into _make_grading_worktree."
    )


def test_aggregate_pytest_budget_raises_bug_fix_grader_error(tmp_path: Path):
    """v0.9 M3.2 (Adv M3 #1 finding #3): a spec with 5 repro + 10
    regression tests at the default 120s per-test cap is 1800s by
    construction — enough to stall the outer loop's progress signal.
    The `timeout_total` aggregate budget protects against this:
    once the cumulative pytest wall-clock exceeds the cap, the
    grader raises `BugFixGraderError` so the loop classifies the
    trial as infra-failure (a too-slow spec is a spec-author bug,
    not a model bug).

    This test forces the budget to fire by setting `timeout_total=1`
    (smaller than the bootstrap-verify pytest run) AND ensures the
    error message references the budget for diagnostic clarity."""
    checkout = _bootstrap(tmp_path)
    with pytest.raises(BugFixGraderError, match="budget"):
        grade_bug_fix(
            checkout, _REAL_FIX_DIFF,
            timeout_per_test=120,
            timeout_total=1,  # already exhausted before first pytest call
        )


def test_worktree_registration_cleaned_up_after_grading(tmp_path: Path):
    """v0.9 M3.2: `grade_bug_fix` MUST remove its worktree from the
    source's `.git/worktrees/` registry before returning. Leaked
    registrations would (a) accumulate disk in long-running loops
    and (b) eventually collide with new worktree paths if the same
    nonce repeats.

    Pre-grade: `git -C cache worktree list` shows only the cache
    itself. Run grading. Post-grade: same listing (the grading
    worktree is gone).

    Note: when `BugFixGraderError` fires partway through, the
    `finally` block still runs `_remove_grading_worktree`. This test
    covers the happy path; failure-path cleanup is implicitly covered
    by the budget-exceeded test above (which also asserts no leak by
    not re-using the same worktree path)."""
    checkout = _bootstrap(tmp_path)
    worktrees_before = _git(checkout.path, "worktree", "list", "--porcelain")
    grade_bug_fix(checkout, _REAL_FIX_DIFF)
    worktrees_after = _git(checkout.path, "worktree", "list", "--porcelain")
    assert worktrees_before == worktrees_after, (
        f"Worktree registry changed across grading. Before:\n{worktrees_before}\n"
        f"After:\n{worktrees_after}\n"
        f"This means `_remove_grading_worktree` didn't fully unwind."
    )


# ---------------------------------------------------------------------------
# v1.5 GOODHART-3 — diff_has_executable_content vacuous-diff gate
# ---------------------------------------------------------------------------


def test_diff_has_executable_content_refuses_whitespace_only():
    """A diff that only adds blank lines + indent-only lines to an
    in-scope file is vacuous_diff — there's no bytecode change.

    Pre-goodhart-3 the path-allowlist gate let this through (correct
    file path) and the existence of a `+++ b/...` header made the
    diff "non-empty" enough for the apply step to record success.
    The new content-shape gate refuses BEFORE that.
    """
    diff = dedent(
        """\
        --- a/foo.py
        +++ b/foo.py
        @@ -1,4 +1,11 @@
         def existing():
             return 1
        +
        +
        +
        +
        +
        +    \t
        +    \t
         def other():
             return 2
        """
    )
    has_exec, count, reason = diff_has_executable_content(diff)
    assert has_exec is False
    assert count == 0
    assert reason == "vacuous_diff"


def test_diff_has_executable_content_refuses_comment_only():
    """A diff that only adds comment lines is vacuous_diff.
    `# self-improvement` and friends are the canonical "I did
    something" cosmetic pattern the matcher learns to reuse.
    """
    diff = dedent(
        """\
        --- a/foo.py
        +++ b/foo.py
        @@ -1,2 +1,5 @@
         def existing():
        +    # self-improvement: noted
        +    # follow-up: extract helper
        +    # done
             return 1
        """
    )
    has_exec, count, reason = diff_has_executable_content(diff)
    assert has_exec is False
    assert count == 0
    assert reason == "vacuous_diff"


def test_diff_has_executable_content_refuses_pure_deletion():
    """A diff that only DELETES lines (no additions anywhere) returns
    vacuous_diff. Conservative default per the gate docstring:
    pure-deletion refactors lack in-band evidence that the deletion
    was correct, and the self-mod cycle has no test specifically
    asserting "this code was unused". Operators who genuinely want a
    pure-deletion cycle override via human review.
    """
    diff = dedent(
        """\
        --- a/foo.py
        +++ b/foo.py
        @@ -1,4 +1,2 @@
        -import json
        -import re
         from liquid_org.utils import strip
         x = 1
        """
    )
    has_exec, count, reason = diff_has_executable_content(diff)
    assert has_exec is False
    assert count == 0
    assert reason == "vacuous_diff"


def test_diff_has_executable_content_passes_real_diff():
    """A diff that adds a function definition is REAL — the gate
    waves it through with executable_count >= 1 and reason=
    "has_executable". Coverage / judge gates downstream still get
    to refuse it on semantic grounds; this gate only filters the
    cheapest-class shape-only diffs."""
    diff = dedent(
        """\
        --- a/foo.py
        +++ b/foo.py
        @@ -1,2 +1,6 @@
         def existing():
             return 1
        +
        +def added():
        +    x = 1
        +    return x
        """
    )
    has_exec, count, reason = diff_has_executable_content(diff)
    assert has_exec is True
    # 3 executable adds: `def added():`, `    x = 1`, `    return x`.
    # The blank line above `def added():` does not count.
    assert count >= 1
    assert reason == "has_executable"


def test_diff_has_executable_content_counts_assignment_only():
    """Even a single-line assignment counts as executable — the gate
    is permissive on "real code change", strict on shape-only."""
    diff = dedent(
        """\
        --- a/foo.py
        +++ b/foo.py
        @@ -1,1 +1,2 @@
         x = 1
        +y = 2
        """
    )
    has_exec, count, reason = diff_has_executable_content(diff)
    assert has_exec is True
    assert count == 1
    assert reason == "has_executable"
