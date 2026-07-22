"""Refactor grader + bug-fix grader orchestrator.

This file unifies the two graders the system uses (`grade_refactor`
for toy-task refactor trials, `grade_bug_fix` for v0.9 real-repo
bug-fix trials). They were originally separate modules (`grader.py`
+ `bug_fix_grader.py`) and got merged in v1.4-m5 — the function
SIGNATURES are genuinely different so there's no unified
`grade(task_type, ...)` dispatcher; instead callers pick the entry
point that matches their task class.

Both produce a `GraderResult` the recorder + matcher + Pareto
stack can consume; the load-bearing axes differ.

# grade_refactor — toy-task refactor grader

Runs the four W1-locked axes (LOC delta is OUT per plan decision #2):
  1. ruff  — lint pass / fail
  2. pytest — test suite pass / fail
  3. ast_validation — per-function preservation report
  4. regression — placeholder for W3 (returns None for now)

Returns a flat dict the composition + feedback layers can z-score.

v0.7 (grader-continuous, unmerged): in addition to the binary `ruff_ok` /
`pytest_ok` booleans, the grader extracts integer pass/fail counts from
both tools so the recorder can derive *continuous* per-trial signals
alongside the v0.1-frozen binary composite. The binary fields and the
v0.1 composite formula are unchanged — the continuous fields are
additive. This preserves signal within the noise band of a four-bucket
discrete composite.

v0.8 (grader-axes, both arms shipped together):

- diagnostic-dims arm: extracts diff shape stats (added lines, removed
  lines, files touched) from the proposer's unified diff via
  `parse_diff_shape`. Recorded as DIAGNOSTIC axes only; NOT folded into
  the v0.1 `composite` or the v0.7 `composite_fine_grained`. Lets the
  post-hoc backfill ask "does patch size correlate with composite within
  a task_class?" without the matcher loops learning to chase small
  patches (a Goodhart's-law trap that would costume-change v0.6.2's
  truncation failure mode).
- coverage-axis arm: optional `coverage_changed_lines` axis populated by
  `eval/coverage.py` when `grade_refactor` is called with
  `proposer_diff=...`. Catches dead-code refactors that pass every other
  axis but whose added code is never executed by any test. Recorded
  ADDITIVELY alongside the v0.1/v0.7 axes. The load-bearing v0.8 use is
  the auto-merge gate in `self_mod.py`.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

from liquid_org.eval.ast_validator import validate_refactor
from liquid_org.eval.coverage import (
    compute_coverage_changed_lines,
    count_executable_added_lines,
)

# v1.4-m5: bug_fix grader (was liquid_org/eval/bug_fix_grader.py)
# uses RepoCheckout — TYPE_CHECKING-only here to avoid a circular
# import (real_repo.spec imports nothing from eval/, so we're safe
# in practice, but the TYPE_CHECKING guard keeps the import graph
# explicit + makes a future cycle loud at type-check time).
if TYPE_CHECKING:
    from liquid_org.real_repo.spec import RepoCheckout


# Regex for pytest summary line. pytest -q emits a final line like
#   "1 failed, 4 passed in 0.02s"     (mixed)
#   "5 passed in 0.01s"                (all pass)
#   "3 failed in 0.04s"                (all fail)
#   "1 error in 0.07s"                 (collection error)
#   "no tests ran in 0.00s"            (empty run)
# We anchor on the SUMMARY LINE only — the final non-empty line of pytest
# output. That avoids double-counting tokens that appear in tracebacks
# (e.g. "Interrupted: 1 error during collection" appears separately above
# the summary "1 error in 0.07s" and would otherwise inflate the count).
_PYTEST_COUNT = re.compile(
    r"(?P<n>\d+)\s+(?P<kind>passed|failed|error|errors|skipped)\b"
)

# Ruff concise summary line: "Found N errors." or "Found 1 error." Used as a
# fallback when JSON parsing fails (very old ruff versions or a malformed
# config emitting a non-JSON error message before exit).
_RUFF_FOUND = re.compile(r"Found (?P<n>\d+) errors?\.")


# v0.8 (diagnostic-dims): unified-diff parsing primitives. The "+++ b/<path>"
# header form is git's canonical post-image path marker; we count one per
# touched file. `_DIFF_BINARY_MARKER` matches the line git emits in place of
# a hunk for non-text files ("Binary files a/foo and b/foo differ") — those
# files are SKIPPED from the file count rather than counted as zero-line
# touches (a binary file flip is real work, but its line-count signal is
# meaningless and would skew the diff_lines axis to look artificially small).
# Hunk-body counters intentionally ignore the file headers themselves
# ("+++ b/foo", "--- a/foo") and the hunk marker ("@@ ... @@"); they only
# count the per-line "+"/"-" characters that the unified-diff format uses
# for actual content changes.
_DIFF_FILE_HEADER = re.compile(r"^\+\+\+ b/(.+)$", re.MULTILINE)
_DIFF_BINARY_MARKER = re.compile(
    r"^Binary files a/(.+?) and b/(.+?) differ$", re.MULTILINE
)
_DIFF_HUNK_HEADER = re.compile(r"^@@ .+ @@", re.MULTILINE)


@dataclass
class GraderResult:
    ruff_ok: bool
    pytest_ok: bool
    ast_validation: dict[str, dict] = field(default_factory=dict)
    regression_ok: bool | None = None  # W3
    raw: dict[str, str] = field(default_factory=dict)

    # v0.7 (additive). Defaults preserve backwards compatibility — every
    # existing GraderResult(...) call site sees identical behavior on the
    # binary fields, and the new fields just default to "no information"
    # (None for counts, fractions mirror the binary ok-flag).
    pytest_passed: int | None = None
    pytest_failed: int | None = None
    pytest_errors: int | None = None
    pytest_skipped: int | None = None
    ruff_violations: int | None = None

    # v0.8 (diagnostic-dims). Diff shape stats from parse_diff_shape;
    # recorder turns into the diagnostic `diff_lines` / `files_touched`
    # axes. DO NOT participate in any composite (Goodhart trap).
    diff_added_lines: int | None = None
    diff_removed_lines: int | None = None
    diff_files_touched: int | None = None

    # v0.8 (coverage-axis). Fraction of diff-added Python lines that at
    # least one passing test executed. None = "no signal" (tooling
    # failed or no added executable lines). The recorder collapses
    # None → 1.0 vacuous-pass for the stored axis; the auto-merge gate
    # in self_mod.py reads THIS raw field directly to distinguish
    # None from real 0.0.
    coverage_changed_lines: float | None = None

    # v0.8 (judge, GATE-ONLY). Populated by `liquid_org.self_mod` after
    # tests + allowlist + coverage gates clear, before fast-forward
    # merge. Recorder surfaces under `raw_outcome.judge_verdict` for
    # audit; NEVER consumed by `grader_result_to_axes`. v0.1 composite
    # and v0.7 fine-grained axes unchanged; matcher / Thompson / Revise
    # cannot learn to chase it. See `liquid_org/eval/judge.py`.
    judge_verdict: dict | None = None

    # v0.9 M3 (bug-fix grader). Populated by
    # `liquid_org.eval.bug_fix_grader.grade_bug_fix` for the
    # real-repo-bug-fix task class. Both default to None for every
    # other call site (refactor grader, self_mod grader) so existing
    # rows have identical shape.
    #
    # `repro_red_to_green`: fraction of `spec.bug_repro_tests` that go
    # from FAILING (bootstrap-verified) → PASSING post-apply. 1.0 is
    # the canonical "bug fixed"; anything <1.0 means at least one
    # repro test is still red. Distinguishes "bug repaired" from
    # "test gamed" only weakly — defense in depth comes from the v4
    # judge prompt (Example 8 anchors the hard-code FAKE pattern).
    #
    # `regression_subset_green`: fraction of `spec.regression_subset`
    # tests that stay green post-apply. 1.0 = no regression
    # introduced; <1.0 = the fix broke something. When the spec
    # carries an empty regression_subset, the grader falls back to
    # the whole repo's test suite (slow / flakier — registry should
    # prefer pinning an explicit subset).
    repro_red_to_green: float | None = None
    regression_subset_green: float | None = None

    # v0.9 M5.1 (Adv M5 #1 finding #3 — compounding errors):
    # Typed apply-status field. Pre-M5.1, callers discriminated success
    # by parsing `raw["apply"].startswith("applied")` — a brittle
    # string-contract with no shared source-of-truth. If the grader's
    # message text ever drifted (e.g. "applied (3way, 2 hunks)" →
    # "OK (3way)"), every successful trial would silently record as
    # change_applied=False → Thompson counter increment as a failure →
    # permanent corpus poisoning the matcher learns from. The catch:
    # the bug wouldn't surface until many cycles later when matcher
    # decisions noticeably degraded. Typed bool eliminates the
    # contract drift.
    #
    # None = "the apply step did not run" (allowlist gate fired
    # earlier, or grader was the no-diff short-circuit path).
    # True = git apply succeeded (3-way or fallback).
    # False = git apply ran and failed.
    apply_ok: bool | None = None


def _run(cmd: list[str], cwd: Path) -> tuple[int, str]:
    proc = subprocess.run(
        cmd,
        cwd=cwd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    return proc.returncode, ((proc.stdout or "") + (proc.stderr or ""))


def _parse_pytest_counts(output: str) -> dict[str, int]:
    """Extract pytest's terminal-summary counts from -q stdout/stderr.

    Returns a dict with keys {"passed","failed","errors","skipped"} —
    missing kinds default to 0. Empty dict on unparseable output (no
    counts found anywhere); callers should treat that as "no signal" and
    fall back to the binary verdict.

    pytest is unstable enough that scraping its plaintext summary is the
    pragmatic choice — `--report-log` / `--junit-xml` would be cleaner
    but cost a side-file per run. The summary line itself has been stable
    across pytest 7/8/9.
    """
    # Find the summary line — the LAST line that matches "N <kind> in X.XXs".
    # Everything we care about (passed/failed/error/skipped counts) appears
    # there; tracebacks and "Interrupted: 1 error during collection" messages
    # earlier in the output would otherwise double-count.
    summary_line = None
    for line in reversed(output.splitlines()):
        if re.search(r"\bin\s+\d+\.\d+s\b", line) and _PYTEST_COUNT.search(line):
            summary_line = line
            break
    if summary_line is None:
        return {}
    counts: dict[str, int] = {}
    for m in _PYTEST_COUNT.finditer(summary_line):
        kind = m.group("kind")
        # Normalize "error" → "errors" (pytest uses the singular form when
        # the count is 1; collapse to one bucket so callers see one key).
        if kind == "error":
            kind = "errors"
        n = int(m.group("n"))
        counts[kind] = counts.get(kind, 0) + n
    return counts


def _ruff_violation_count(repo_path: Path) -> int | None:
    """Count ruff violations via JSON output; None when JSON unavailable.

    Two-call pattern: the primary signal comes from `ruff check . --output-format json`,
    which is the most reliable count source (one JSON entry per violation,
    regardless of grouping/formatting changes between ruff versions). The
    caller still owns the binary `ruff_ok` from the concise run — this
    function only enriches it.
    """
    try:
        proc = subprocess.run(
            ["ruff", "check", ".", "--output-format", "json"],
            cwd=repo_path,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
    except FileNotFoundError:
        return None
    text = proc.stdout.strip()
    if not text:
        return 0  # ruff emits "" or "[]" for clean; treat empty as zero
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        return None
    if not isinstance(data, list):
        return None
    return len(data)


def parse_diff_shape(
    diff: str | bytes | None,
) -> tuple[int | None, int | None, int | None]:
    """Extract (added_lines, removed_lines, files_touched) from a unified diff.

    Returns `(None, None, None)` on any of:
      - `diff is None` (no diff supplied)
      - empty / whitespace-only diff
      - bytes that fail to decode as UTF-8 (unlikely; a corrupt proposer
        output shouldn't crash grading)
      - no recognizable "+++ b/..." headers AND no "Binary files ... differ"
        markers (i.e. the input is not a unified diff at all)

    Binary-file headers are skipped from the file count rather than counted —
    a binary flip is real work but its line-count signal is meaningless and
    would skew downstream z-scores. We also explicitly subtract the file
    header / hunk header lines themselves from the +/- counters: those start
    with "+++" / "---" / "@@" but are diff metadata, not content lines.

    Sanity floor on the file count: we require at least one of (text file
    headers, binary markers) to be present. If both are zero we return all
    None — treat the input as "not a diff" rather than report zeros.
    """
    if diff is None:
        return (None, None, None)
    if isinstance(diff, bytes):
        try:
            text = diff.decode("utf-8", errors="strict")
        except UnicodeDecodeError:
            return (None, None, None)
    else:
        text = diff
    if not text.strip():
        return (None, None, None)

    text_file_headers = _DIFF_FILE_HEADER.findall(text)
    binary_files = _DIFF_BINARY_MARKER.findall(text)
    files_touched = len(text_file_headers) + len(binary_files)
    if files_touched == 0:
        return (None, None, None)

    # Hunk-body counters: count "+" / "-" prefixed lines that AREN'T file
    # headers. Iterating line-by-line is the simplest robust filter; the
    # diffs in practice are <100 lines so the constant factor doesn't matter.
    added = 0
    removed = 0
    for raw_line in text.splitlines():
        if not raw_line:
            continue
        first = raw_line[0]
        if first == "+":
            # Skip the file post-image header lines ("+++ b/...").
            if raw_line.startswith("+++ "):
                continue
            added += 1
        elif first == "-":
            # Skip the file pre-image header lines ("--- a/...").
            if raw_line.startswith("--- "):
                continue
            removed += 1
        # Context lines (" ") and hunk headers ("@@") contribute nothing.

    return (added, removed, files_touched)


def diff_files_touched_set(diff: str) -> set[str]:
    """Set of post-image file paths the diff modifies.

    Wrapper around the same `_DIFF_FILE_HEADER` regex that
    `parse_diff_shape` uses, exposed as a public helper so the
    allowlist gate (`diff_only_touches_allowlist`) and any future
    consumers don't need to duplicate the regex.

    Returns an empty set on a non-diff input rather than raising —
    callers like `diff_only_touches_allowlist` interpret "empty
    touched set" with v0.9 M5.1 semantics (reject when the input
    LOOKS like a diff but has no `+++ b/...` headers).
    """
    return set(_DIFF_FILE_HEADER.findall(diff))


def diff_only_touches_allowlist(
    diff: str, allowlist: tuple[str, ...]
) -> tuple[bool, set[str]]:
    """Return (ok, off_allowlist_files).

    `ok` is True iff every file the diff touches is in `allowlist`.
    `off_allowlist_files` is the set of touched paths NOT in the
    allowlist (empty when ok=True). Used by both `self_mod` (against
    `SelfModTask.target_files`) and `bug_fix_grader` (against
    `RepoSpec.allowlist`) to refuse out-of-scope diffs as a
    defense-in-depth measure independent of the M5 caller.

    Matching is exact-string set membership — NOT glob. A spec author
    who writes `allowlist=("**/*.py",)` will see that literal string
    treated as a single non-matching path; defense-in-depth turns into
    "refuse everything." This is intentional: glob support is a
    Goodhart attack surface (proposer can craft a diff against a path
    that pattern-matches but isn't intended), and v0.9 keeps the same
    strict semantics `self_mod._diff_only_touches_allowlist` had
    pre-promotion.

    v0.9 M5.1 (Adv M5 #2 finding #1): a non-empty `diff` string that
    parses to ZERO touched files is REJECTED as adversarial. The
    canonical attack: proposer emits `diff --git a/x b/x\\n` (header
    only, no `+++ b/...` line, no hunks). Pre-M5.1, that string
    passed extract_diff, returned `touched=set()` here, and the
    gate returned (True, set()) — the empty `touched` was read as
    "no files to gate against." Then `git apply` on a hunkless patch
    succeeded as a no-op → `apply_ok=True` recorded for a do-nothing
    diff. The fix: when the input has non-empty content but no
    file headers, return (False, set()) so the apply step is never
    attempted. Discriminating "no diff supplied" from "malformed
    diff supplied" is the caller's job — `diff` is required to be a
    string here, so the caller already chose to invoke the gate.
    """
    allow = set(allowlist)
    touched = diff_files_touched_set(diff)
    if not touched and diff.strip():
        # v0.9 M5.1: diff has content but no `+++ b/...` headers — it's
        # not a valid unified diff. Refuse rather than fall through.
        return False, set()
    off = touched - allow
    return (not off), off


def diff_has_executable_content(diff: str) -> tuple[bool, int, str]:
    """Vacuous-diff gate: does the diff actually ADD executable code?

    v1.5 GOODHART-3 (CONTENT shape gate, sibling to the PATH allowlist
    gate `diff_only_touches_allowlist`). The allowlist gate refuses
    diffs that touch files outside the task's scope; this gate refuses
    diffs that touch in-scope files but whose CONTENT is shape-only:

      - whitespace-only additions
      - comment-only additions
      - pure-deletion diffs (no `+` lines other than the file header)

    Pre-goodhart-3, those slipped through scope + composite (=1.0 from
    the goodhart-1 structural pin pre-fix, now =None) and could reach
    auto-merge as do-nothing self-mods. The DB then carried "successful"
    rows whose actual code change was zero, which the matcher's Thompson
    sampler learned to reuse.

    Returns `(has_executable, executable_count, reason)`:

      - `has_executable=True` when at least one ADDED line passes
        `_is_executable_line` (non-blank, non-comment). `reason` is
        `"has_executable"`.
      - `has_executable=False` when `executable_count == 0`. `reason`
        is `"vacuous_diff"`. Caller (self_mod's gate stack) treats this
        as a hard refusal — mirror the existing `record_zero(reason=...)`
        pattern other gates use.

    Pure deletion is conservatively classified as `vacuous_diff` even
    though it MAY be a legitimate refactor (e.g., dead-code removal).
    The rationale: there is no in-band evidence the deletion was
    correct beyond "tests still pass" — and the standard self-mod cycle
    has no tests that specifically verify the deleted code was unused.
    Operators who need a pure-deletion cycle should override via the
    human-review gate, NOT by weakening this content-shape check.

    Ordering caveat: this gate sits BEFORE the coverage gate in the
    self_mod gate stack (scope → shape → tests → coverage → judge).
    The coverage gate can no longer be reached by a diff that adds
    zero executable lines, which means coverage's `None` return on
    a vacuous diff is no longer reachable as a gate signal — that
    branch is now reserved for "tooling failed on a real diff."

    Avoids any import of `eval/grader.py` from `eval/coverage.py` to
    keep the dependency direction one-way (grader → coverage). Reuses
    `count_executable_added_lines` directly.
    """
    count = count_executable_added_lines(diff)
    if count == 0:
        return False, 0, "vacuous_diff"
    return True, count, "has_executable"


def grade_refactor(
    repo_path: Path,
    before_snapshots: dict[str, str] | None = None,
    after_snapshots: dict[str, str] | None = None,
    *,
    proposer_diff: str | None = None,
) -> GraderResult:
    """Grade a refactor applied to repo_path.

    before_snapshots / after_snapshots: optional {relative_path: source} dicts
    for AST validation. If omitted, ast_validation is empty.

    proposer_diff: optional unified diff (str) that the proposer emitted
    for this trial. When supplied, BOTH v0.8 axes are computed:
      - diff-shape stats (added/removed line counts + files-touched
        count) via `parse_diff_shape` → diagnostic axes
      - `coverage_changed_lines` (executed lines / added Python lines)
        via the `coverage` subprocess → auto-merge gate axis
    When omitted, all v0.8 fields stay None — every v0.7-and-earlier
    call site sees byte-identical behavior on the binary + continuous
    fields. The recorder treats None on coverage as "vacuous pass"
    (matches AST behavior for missing validation).
    """
    ruff_code, ruff_out = _run(["ruff", "check", "."], repo_path)
    pytest_code, pytest_out = _run(["pytest", "-q"], repo_path)

    ast_report: dict[str, dict] = {}
    if before_snapshots and after_snapshots:
        for fname, before in before_snapshots.items():
            after = after_snapshots.get(fname)
            if after is None:
                continue
            ast_report[fname] = validate_refactor(before, after)

    # v0.7: extract continuous counts. Both calls fall back gracefully —
    # the binary fields above are always populated, the extras only add
    # information when parsing succeeds.
    pytest_counts = _parse_pytest_counts(pytest_out)
    ruff_violations = _ruff_violation_count(repo_path)
    if ruff_violations is None:
        # Concise-output fallback: parse "Found N errors." from stdout
        # we already captured. Better than nothing for the rare JSON-fail path.
        m = _RUFF_FOUND.search(ruff_out)
        if m:
            ruff_violations = int(m.group("n"))
        elif ruff_code == 0:
            ruff_violations = 0

    # v0.8 (diagnostic-dims): extract diff-shape stats when the caller
    # supplied the proposer's diff. parse_diff_shape returns
    # (None, None, None) on no/malformed diff so a v0.7-shaped caller
    # (no proposer_diff arg) silently produces None values.
    diff_added, diff_removed, diff_files = parse_diff_shape(proposer_diff)

    # v0.8 (coverage-axis): compute coverage of changed lines when the
    # proposer diff is supplied. Stays None for callers that don't pass
    # a diff. Returns None when the diff has zero added executable lines
    # (doc-only diffs) or the coverage subprocess fails — the recorder /
    # gate disambiguates None vs 0.0.
    coverage_changed = None
    if proposer_diff is not None:
        coverage_changed = compute_coverage_changed_lines(repo_path, proposer_diff)

    return GraderResult(
        ruff_ok=ruff_code == 0,
        pytest_ok=pytest_code == 0,
        ast_validation=ast_report,
        regression_ok=None,
        raw={"ruff": ruff_out, "pytest": pytest_out},
        pytest_passed=pytest_counts.get("passed"),
        pytest_failed=pytest_counts.get("failed"),
        pytest_errors=pytest_counts.get("errors"),
        pytest_skipped=pytest_counts.get("skipped"),
        ruff_violations=ruff_violations,
        diff_added_lines=diff_added,
        diff_removed_lines=diff_removed,
        diff_files_touched=diff_files,
        coverage_changed_lines=coverage_changed,
    )


# ===========================================================================
# v1.4-m5: bug-fix grader (was liquid_org/eval/bug_fix_grader.py)
# ===========================================================================
#
# v0.9 M3 grader for real-repo bug-fix trials.
#
# grade_bug_fix(checkout, diff) is the bug-fix analogue of
# grade_refactor: it produces a GraderResult the existing recorder
# / matcher / Pareto stack can consume, but the load-bearing axes
# are different.
#
# For a real-repo bug-fix trial, the grader's job is to answer two
# questions about the proposer's diff applied to the checkout:
#
#   1. Did the bug-repro test(s) go red → green?
#      → GraderResult.repro_red_to_green in [0.0, 1.0]
#         (1.0 = ALL declared repro tests now pass; <1.0 = at least
#         one is still red.)
#
#   2. Did anything else break?
#      → GraderResult.regression_subset_green in [0.0, 1.0]
#         (fraction of spec.regression_subset tests still passing
#         post-apply. Empty subset → whole-suite fallback.)
#
# Isolation: grade_bug_fix applies the diff to a TEMPORARY COPY of
# the checkout, NEVER the cache. The cache stays clean so subsequent
# trials hit a verified-by-bootstrap_repo state. The temp copy is
# removed after grading.




class BugFixGraderError(RuntimeError):
    """Raised when the grader's own machinery (not the proposer's diff)
    fails — e.g., the worktree step can't shell out to git, pytest
    crashes before it can produce a verdict, or the aggregate pytest
    budget (`timeout_total`) is exceeded. Distinguished from a
    failed-trial outcome (which lands in `GraderResult` fields with
    non-None values telling the story).
    """


class _PytestBudgetExceeded(RuntimeError):
    """Internal — raised inside `grade_bug_fix` when the aggregate
    pytest budget runs out. Caller catches it, cleans up the worktree
    in `finally`, and re-raises as `BugFixGraderError` so the loop
    classifies the trial as infra-failure (not a model failure).

    The aggregate timeout exists because per-test caps don't bound
    total wall-clock: a spec with 5 repro × 120s + 10 regression × 120s
    is 1800s by construction — enough to stall the outer loop's
    progress signal. See v0.9 M3 adversarial review #1 finding #3.
    """


@dataclass(frozen=True)
class _PyTestResult:
    """Per-test result from pytest -q under bug-fix grading."""

    nodeid: str
    passed: bool
    exit_code: int
    output_tail: str


def _safe_pytest_args(nodeid: str | None) -> list[str]:
    """v0.9.1 (Security reviewer P1 #3): pytest invocation hardened
    against cloned-repo plugin auto-load. `-p no:cacheprovider`
    disables `.pytest_cache` writes back into the worktree (defense
    against artifact persistence). `--import-mode=importlib` skips
    the legacy conftest.py-walks-up-the-tree behavior that can
    auto-load arbitrary code. PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 in
    `safe_subprocess_env` shuts down `pytest11` entry-point loading.
    """
    args = [
        sys.executable, "-m", "pytest", "-q", "--tb=line",
        "-p", "no:cacheprovider",
        "--import-mode=importlib",
    ]
    if nodeid is not None:
        args.append(nodeid)
    return args


def _run_one_pytest(repo: Path, nodeid: str, *, timeout: int = 120) -> _PyTestResult:
    """Run ONE pytest nodeid in `repo`. Returns parsed result.

    v0.9.1 (Security reviewer P1 #3+#4): runs in a sandboxed env
    (no operator secrets, no pytest plugin auto-load) with hardened
    pytest flags. The cloned repo can no longer read ANTHROPIC_API_KEY,
    auto-load a malicious pytest11 plugin, or persist artifacts to
    `~/.pytest_cache`.
    """
    from liquid_org.security import safe_subprocess_env
    result = subprocess.run(
        _safe_pytest_args(nodeid),
        cwd=repo, capture_output=True, text=True, timeout=timeout,
        encoding="utf-8", errors="replace",
        env=safe_subprocess_env(),
    )
    output = ((result.stdout or "") + (result.stderr or ""))[-1500:]
    return _PyTestResult(
        nodeid=nodeid,
        # exit 0 = passed; anything else (1, 4, 5, ...) is "not passed".
        # The bug-fix grader's job is "did it go green?" — exit-code
        # nuance (4/5 vs 1) is the bootstrap's job (see _verify_repro).
        passed=result.returncode == 0,
        exit_code=result.returncode,
        output_tail=output,
    )


def _run_pytest_suite(repo: Path, *, timeout: int = 240) -> _PyTestResult:
    """Run the WHOLE pytest suite. Used when regression_subset is empty
    (the bug_fix_grader.py docstring's "whole-suite fallback")."""
    from liquid_org.security import safe_subprocess_env
    result = subprocess.run(
        _safe_pytest_args(None),
        cwd=repo, capture_output=True, text=True, timeout=timeout,
        encoding="utf-8", errors="replace",
        env=safe_subprocess_env(),
    )
    output = ((result.stdout or "") + (result.stderr or ""))[-1500:]
    return _PyTestResult(
        nodeid="<whole-suite>",
        passed=result.returncode == 0,
        exit_code=result.returncode,
        output_tail=output,
    )


def _make_grading_worktree(src: Path, dst: Path) -> None:
    """Create a `git worktree` at `dst` pointing at the source's HEAD.

    v0.9 M3.2 (Adv M3 #1 finding #2): the previous implementation used
    `shutil.copytree(src, dst)`, which copied the entire .git directory
    (200MB+ for numpy-class repos) AND broke `git apply --3way` because
    the copied .git lacks the original index/reflog lineage 3-way needs
    to find pre-image blobs. Symptom: every `--3way` attempt fell
    through to the lenient `--whitespace=fix --recount` fallback, which
    discards the context-line robustness that motivated `--3way` in
    the first place.

    `git worktree add --detach <dst>` creates a working tree that
    SHARES the source's `.git/objects` database — the apply path can
    find every blob — while keeping a separate per-worktree HEAD so
    edits in `dst` don't touch the cache. Two orders of magnitude
    cheaper on disk (KB vs hundreds of MB for typical real repos)
    and re-enables the `--3way` path.

    `dst` must NOT exist. The caller is responsible for paired
    cleanup via `_remove_grading_worktree` in a `finally` block.
    """
    result = subprocess.run(
        ["git", "-C", str(src), "worktree", "add", "--detach", str(dst)],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
        check=False,
    )
    if result.returncode != 0:
        raise BugFixGraderError(
            f"git worktree add failed for src={src} dst={dst}: "
            f"stdout={result.stdout.strip()!r} stderr={result.stderr.strip()!r}"
        )


def _remove_grading_worktree(src: Path, dst: Path) -> None:
    """Remove the worktree at `dst` from the source's worktree registry.

    Uses `--force` because the worktree has uncommitted edits (the
    proposer's applied diff). check=False because a previous failure
    in `_make_grading_worktree` may have left `dst` non-existent —
    then `git worktree remove` errors but we still want the surrounding
    `finally` to keep running.

    As a belt-and-suspenders cleanup, we also rmtree `dst` ourselves
    after the git command — `git worktree remove --force` is supposed
    to remove the directory but has been observed leaving stragglers
    on macOS APFS when subprocess pytest holds file handles. The git
    side of the cleanup (`.git/worktrees/<name>/`) is the load-bearing
    part for subsequent grades to reuse the same dst path.
    """
    subprocess.run(
        ["git", "-C", str(src), "worktree", "remove", "--force", str(dst)],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
        check=False,
    )
    shutil.rmtree(dst, ignore_errors=True)


def _apply_diff(diff: str, repo: Path) -> tuple[bool, str]:
    """Apply `diff` inside `repo`. Returns (ok, message).

    Uses `git apply --3way` per the v0.9 M1 smoke lesson: real-repo
    diffs frequently mismatch context lines (the proposer omits
    intervening comments or whitespace), and 3-way merge is the
    standard lenient mode. Falls back to plain `--whitespace=fix
    --recount` if 3-way refuses (e.g. the diff has no base in the
    repo's index — rare but possible when the proposer fabricates
    a hunk).
    """
    patch_file = repo / ".liquid_bugfix_patch.diff"
    # A unified diff is byte-sensitive. On Windows, Path.write_text
    # would otherwise translate LF to CRLF and make a valid model patch
    # fail against an LF checkout.
    patch_file.write_text(diff, encoding="utf-8", newline="\n")
    try:
        # 3-way merge: tolerates context drift by recomputing on the
        # original blob. Standard prod-grade `git apply` flag.
        primary = subprocess.run(
            ["git", "apply", "--3way", "--whitespace=fix", str(patch_file)],
            cwd=repo, capture_output=True, text=True,
            encoding="utf-8", errors="replace",
        )
        if primary.returncode == 0:
            return True, "applied (3way)"
        # Fallback: more lenient flags, no 3-way (3-way fails when
        # the diff's pre-image isn't in the repo's history).
        fallback = subprocess.run(
            [
                "git", "apply",
                "--whitespace=fix", "--recount",
                str(patch_file),
            ],
            cwd=repo, capture_output=True, text=True,
            encoding="utf-8", errors="replace",
        )
        if fallback.returncode == 0:
            return True, "applied (fallback)"
        return False, (
            f"git apply --3way failed: {primary.stderr.strip() or primary.stdout.strip()}\n"
            f"git apply --recount fallback: "
            f"{fallback.stderr.strip() or fallback.stdout.strip()}"
        )
    finally:
        try:
            patch_file.unlink()
        except FileNotFoundError:
            pass


def grade_bug_fix(
    checkout: RepoCheckout,
    diff: str,
    *,
    timeout_per_test: int = 120,
    timeout_total: int = 600,
) -> GraderResult:
    """Grade `diff` against `checkout`. Returns a populated GraderResult.

    Flow:
      0. Allowlist gate (M3.1): refuse diffs touching off-`spec.allowlist`
         paths BEFORE any expensive setup.
      1. Create a `git worktree` from `checkout.path` (M3.2: replaces
         the old `shutil.copytree` step — see `_make_grading_worktree`).
         The worktree shares the cache's .git/objects so `git apply
         --3way` can find blobs; the cache stays untouched.
      2. Apply `diff` via `git apply --3way` (lenient fallback if
         3-way refuses).
      3. Run `spec.bug_repro_tests` → compute `repro_red_to_green`.
      4. Run `spec.regression_subset` (or whole suite when the spec
         explicitly opted-in via `regression_subset_allow_empty=True`)
         → compute `regression_subset_green`.
      5. Diagnostic: `parse_diff_shape` + `compute_coverage_changed_lines`.
      6. Return GraderResult.

    `timeout_per_test` is the per-pytest-call cap (120s default).
    `timeout_total` is the v0.9 M3.2 aggregate budget across ALL
    pytest calls in this grade (600s default). When the aggregate
    cap trips, `BugFixGraderError` is raised — the loop classifies
    that as infra-failure (a too-slow spec is a spec-author bug, not
    a model bug). See v0.9 M3 adversarial review #1 finding #3.

    `pytest_ok` is True iff EVERY repro test passes AND EVERY
    regression-subset test passes. M5's bug-fix auto-merge gate
    reads this AND `repro_red_to_green==1.0` AND
    `regression_subset_green==1.0` as redundant safety.
    `composite` is computed by `grader_result_to_axes` from the v0.1
    formula on `ruff_ok` / `pytest_ok` / `ast_score` (the latter
    defaulting to 1.0 vacuous since bug-fix tasks have no AST
    validation snapshot — but the M5 gate reads the M3.1
    `bug_fix_composite` axis instead, which excludes the vacuous-ast
    boost).

    `BugFixGraderError` is raised only when the grader's own
    machinery breaks (git-worktree fails, pytest budget exceeded,
    runner crash). A diff that fails to apply or fails to pass tests
    lands in GraderResult fields, not an exception.
    """
    if not checkout.path.exists():
        raise BugFixGraderError(
            f"checkout.path {checkout.path} does not exist; bootstrap_repo "
            f"either failed silently or the cache was cleared since "
            f"bootstrap. Re-bootstrap with force_reclone=True."
        )

    raw: dict[str, str] = {}

    # Stage 0: ALLOWLIST GATE (v0.9 M3.1 — Adv M3 #2 finding #1).
    # Defense in depth: enforce `spec.allowlist` HERE in the grader,
    # not just in a hypothetical M5 caller. A proposer diff that
    # touches off-allowlist paths (test files, build configs, anything
    # outside the declared work-scope) is refused before we even
    # create the worktree — saves the worktree-add + apply work AND
    # closes the Goodhart attack where the proposer weakens a test
    # assertion to flip repro_red_to_green to 1.0.
    #
    # Strict-equality matching (no glob) per the
    # `diff_only_touches_allowlist` docstring. Spec authors must list
    # actual file paths, not patterns.
    allowlist_ok, off = diff_only_touches_allowlist(
        diff, checkout.spec.allowlist
    )
    if not allowlist_ok:
        # M5.1: distinguish the two cases for operator audit. (a) The
        # diff touched off-allowlist files — name them. (b) The diff
        # had no headers at all (Adv M5 #2 finding #1 empty-header
        # attack) — the off set is empty in that case.
        if off:
            raw["allowlist"] = (
                f"diff touches off-allowlist files: {sorted(off)}; "
                f"spec.allowlist={list(checkout.spec.allowlist)}"
            )
        else:
            raw["allowlist"] = (
                "diff parsed to zero touched files (malformed / "
                "header-only diff); rejected before apply step"
            )
        return GraderResult(
            ruff_ok=False,
            pytest_ok=False,
            ast_validation={},
            regression_ok=None,
            raw=raw,
            repro_red_to_green=0.0,
            regression_subset_green=0.0,
            apply_ok=None,  # apply step never ran
        )

    # v0.9 M3.2: aggregate pytest budget. Start the wall-clock now
    # (after the cheap allowlist gate). The helpers below subtract
    # remaining budget into each subprocess.timeout, and raise
    # _PytestBudgetExceeded if there's nothing left for a step that
    # MUST run.
    budget_start = time.monotonic()

    def _remaining_budget() -> float:
        used = time.monotonic() - budget_start
        return max(timeout_total - used, 0.0)

    # Pytest startup alone is ~1-2s; trying to run with less than this
    # always TimeoutExpires inside the runner. Raise BudgetExceeded
    # cleanly when there's not enough budget left for a useful run.
    _MIN_USEFUL_BUDGET_S = 5

    def _budgeted_pytest(
        runner, *args, **kwargs
    ) -> _PyTestResult:
        """Run `runner(*args, **kwargs)` with timeout capped at
        min(timeout_per_test, _remaining_budget()). Raises
        _PytestBudgetExceeded when the remaining budget is below
        the minimum useful pytest startup time.
        """
        remaining = _remaining_budget()
        if remaining < _MIN_USEFUL_BUDGET_S:
            raise _PytestBudgetExceeded(
                f"aggregate pytest budget (timeout_total={timeout_total}s) "
                f"exhausted before this step could run "
                f"(remaining={remaining:.1f}s < min "
                f"{_MIN_USEFUL_BUDGET_S}s)"
            )
        per_call = kwargs.pop("timeout", timeout_per_test)
        kwargs["timeout"] = min(per_call, int(remaining))
        try:
            return runner(*args, **kwargs)
        except subprocess.TimeoutExpired as exc:
            # The aggregate cap, not the per-test cap, was the binding
            # constraint iff the actual cap on this call was tighter
            # than timeout_per_test.
            effective_cap = kwargs["timeout"]
            if effective_cap < per_call:
                raise _PytestBudgetExceeded(
                    f"aggregate pytest budget (timeout_total={timeout_total}s) "
                    f"exceeded during a pytest call "
                    f"(effective cap was {effective_cap}s of "
                    f"{per_call}s per-test cap)"
                ) from exc
            # Otherwise: the per-test cap is the binding constraint.
            # That's a "this test is hung" signal — let the outer loop
            # see it as TimeoutExpired (not the same shape as budget).
            raise

    # Stage 1: create the grading worktree (v0.9 M3.2 — replaces
    # the old copytree path). Place it under a fresh tmp directory
    # so the worktree's path is unique per-grade (avoids collisions
    # with stale worktree registrations in `.git/worktrees/`).
    work_root = Path(
        tempfile.mkdtemp(prefix=f"liquid-bugfix-{os.getpid()}-{uuid.uuid4().hex[:6]}-")
    )
    work = work_root / checkout.path.name
    try:
        _make_grading_worktree(checkout.path, work)

        # Stage 2: apply the diff.
        apply_succeeded, apply_msg = _apply_diff(diff, work)
        raw["apply"] = apply_msg
        if not apply_succeeded:
            return GraderResult(
                ruff_ok=False,
                pytest_ok=False,
                ast_validation={},
                regression_ok=None,
                raw=raw,
                # The diff never landed — no coverage / shape stats
                # are meaningful. Leave them at the defaults (None).
                repro_red_to_green=0.0,
                regression_subset_green=0.0,
                apply_ok=False,  # M5.1: explicit typed signal
            )

        # Stage 3: repro_red_to_green.
        repro_results = [
            _budgeted_pytest(_run_one_pytest, work, nid)
            for nid in checkout.spec.bug_repro_tests
        ]
        repro_passed = sum(1 for r in repro_results if r.passed)
        repro_fraction = repro_passed / max(len(repro_results), 1)
        raw["repro"] = "\n".join(
            f"{r.nodeid}: {'PASS' if r.passed else 'FAIL'} (exit {r.exit_code})"
            for r in repro_results
        )

        # Stage 4: regression_subset_green.
        if checkout.spec.regression_subset:
            reg_results = [
                _budgeted_pytest(_run_one_pytest, work, nid)
                for nid in checkout.spec.regression_subset
            ]
            reg_passed = sum(1 for r in reg_results if r.passed)
            reg_fraction = reg_passed / max(len(reg_results), 1)
            raw["regression"] = "\n".join(
                f"{r.nodeid}: {'PASS' if r.passed else 'FAIL'} (exit {r.exit_code})"
                for r in reg_results
            )
        else:
            # Whole-suite fallback. Per the M3.1 RepoSpec floor, the
            # spec author already opted into the slower/flakier path
            # via `regression_subset_allow_empty=True`. Cap by remaining
            # aggregate budget (NOT timeout_per_test * 2) so the
            # whole-suite step can't blow through the budget alone.
            suite = _budgeted_pytest(
                _run_pytest_suite, work, timeout=timeout_per_test * 2
            )
            reg_fraction = 1.0 if suite.passed else 0.0
            raw["regression"] = (
                f"<whole-suite>: {'PASS' if suite.passed else 'FAIL'} "
                f"(exit {suite.exit_code})"
            )

        # Stage 5: diagnostic axes.
        diff_added, diff_removed, diff_files = parse_diff_shape(diff)
        coverage_changed = compute_coverage_changed_lines(work, diff)

        # `pytest_ok` is the safe-merge condition: every repro AND
        # every regression-subset test passes. M5's auto-merge gate
        # for bug-fix tasks should read this AND repro_red_to_green==1.0
        # AND regression_subset_green==1.0 as redundant safety.
        pytest_ok = repro_fraction == 1.0 and reg_fraction == 1.0

        # `ruff_ok` is whether the patched tree lints clean. Real
        # repos often have project-specific ruff configs the proposer
        # didn't ask for, so a ruff failure shouldn't auto-block the
        # merge in M5 — it's diagnostic. We still record it.
        # NOT budgeted under timeout_total: ruff is a lint-only run,
        # bounded by source size not test-suite size; the v0.9 M3.2
        # aggregate cap targets pytest specifically.
        # v0.9.1 (Security reviewer P1 #4): ruff also runs in sandboxed
        # env. Less critical than pytest (ruff doesn't import the
        # codebase under test) but consistent + cheap.
        from liquid_org.security import safe_subprocess_env
        ruff_proc = subprocess.run(
            ["ruff", "check", "."],
            cwd=work, capture_output=True, text=True,
            encoding="utf-8", errors="replace",
            env=safe_subprocess_env(),
        )
        ruff_ok = ruff_proc.returncode == 0
        raw["ruff"] = (ruff_proc.stdout or "") + (ruff_proc.stderr or "")

        return GraderResult(
            ruff_ok=ruff_ok,
            pytest_ok=pytest_ok,
            ast_validation={},  # bug-fix tasks don't carry AST snapshots
            regression_ok=reg_fraction == 1.0,
            raw=raw,
            diff_added_lines=diff_added,
            diff_removed_lines=diff_removed,
            diff_files_touched=diff_files,
            coverage_changed_lines=coverage_changed,
            repro_red_to_green=repro_fraction,
            regression_subset_green=reg_fraction,
            apply_ok=True,  # M5.1: typed contract for callers
        )
    except _PytestBudgetExceeded as exc:
        # Loop should treat this as infra (too-slow spec, NOT a model
        # failure). Re-raise as the public BugFixGraderError so callers
        # don't have to know about the internal exception type.
        raise BugFixGraderError(str(exc)) from exc
    finally:
        # Always tear down the worktree + remove the tmp parent. The
        # cache itself stays untouched — v0.9 M2.1 invariant + M3.2
        # worktree separation. `_remove_grading_worktree` is best-effort
        # (check=False on the git side); the rmtree on `work_root`
        # below catches anything the git command missed.
        _remove_grading_worktree(checkout.path, work)
        shutil.rmtree(work_root, ignore_errors=True)
