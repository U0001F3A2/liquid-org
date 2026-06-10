"""Outcome recorder — the only write path into the feedback half of the loop.

Reads a `GraderResult` for a graph, normalizes against prior raw outcomes in
the same task_class, and writes back:

  1. `org_graphs.raw_outcome` — the raw axis scores + the task_class label.
  2. `org_graphs.outcome_metrics_normalized` — z-scored axes + a composite.
  3. `talents.performance_history` — one append per member, scoped by task_class.
  4. v0.6-C: parent's `alpha`/`beta` counters (Thompson posterior update).
  5. v0.6-B: parent's `superseded_by` + `revise_reason` when child beats
     the current incumbent.
  6. v0.6-A: FTS5 `trace_excerpt` column refresh post-grading.

Contract 04 invariants observed:
  - Atomic write: the in-DB updates (1–5) all run in the same transaction.
    The FTS5 refresh (6) is best-effort and runs after the transaction
    commits — it's a read-side index, not a source of truth.
  - performance_history is append-only — we never rewrite existing entries.
  - task_class lives in `raw_outcome` JSON, not as a column. v0.1 has one
    task_class ('code_refactor'); future task classes will be filtered in
    Python rather than via an indexed column. If task_class count grows
    past ~10, revisit and add a column.

Composite-score formula (v0.1, frozen for `pre_registration.md`):
  composite = mean(ruff, pytest, ast)
  where:
    ruff   = 1.0 if all lint checks passed else 0.0
    pytest = 1.0 if all tests passed else 0.0
    ast    = fraction of validated functions whose signature was preserved;
             1.0 when no AST validation was performed (vacuously pass)

Additional axes (v0.7-grader-continuous, ADDITIVE — does not replace the
v0.1 composite, see `pre_registration_v0_7.md`):
  ruff_fraction         = 1 / (1 + violations)
  pytest_fraction       = passed / max(1, passed + failed + errors)
  composite_fine_grained = mean(ruff_fraction, pytest_fraction, ast)

When the v0.7 counts aren't available on a GraderResult (older callers,
or a parse failure), the new fractions mirror the binary axes so
existing data shape is preserved (ruff_fraction == ruff, etc.) and
composite_fine_grained == composite. v0.1 axis values are never altered.

v0.8 additive axes (BOTH arms shipped together):

- v0.8-diagnostic-dims (DIAGNOSTIC ONLY — never in any composite,
  never read by a gate):
    diff_lines     = max(added + removed, 1)   # /0-safe for z-scores
    files_touched  = files_touched or 0
  Recorded + z-scored alongside the other axes; matcher/Pareto/Revise/
  Thompson all continue to read ONLY `composite`. Non-promotion is
  deliberate (Goodhart trap — see v0.8 design review).

- v0.8-coverage-axis (ADDITIVE; load-bearing for the SELF-MOD GATE
  only — see `self_mod.py`):
    coverage_changed_lines = (# added Python lines executed by ≥1
                              passing test)
                             / (# added Python lines)
  When grade_refactor is invoked without a proposer diff (every
  pre-v0.8 dogfood call site), GraderResult.coverage_changed_lines is
  None; recorded axis value collapses to 1.0 (vacuous pass — same
  shape as AST validation's "no snapshots → 1.0"). The auto-merge
  gate in self_mod.py reads the RAW GraderResult field, distinguishing
  None (tooling failure → allow merge) from 0.0 (real dead-code
  refactor → block merge).

Both v0.1 composite and v0.7 fine-grained composite formulas are
UNCHANGED.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any



if TYPE_CHECKING:
    from liquid_org.eval.grader import GraderResult


# v0.8.1: provenance stamp written into every raw_outcome blob. Bump on any
# change to the grader contract that future readers might need to detect
# (new axes, new gates, new scoring formula). v0.7 axes were additive +
# back-compat so no version bump; v0.8 gates likewise — so v0.8.1 is the
# first version that even RECORDS this field. Pre-v0.8.1 rows have no
# `grader_version` key — readers must default to "v0.1".
GRADER_VERSION = "v0.8.3"

# v0.8.3 hotfix: the v0.8.1 snapshot was empty in production.
#
# Original v0.8.1 design: a `_gate_thresholds_snapshot()` function ran
# AT MODULE LOAD TIME, imported COVERAGE_VACUOUS_THRESHOLD from
# `liquid_org.self_mod`, and cached the result in `_GATE_THRESHOLDS_SNAPSHOT`.
# Two bugs compounded:
#   1. CIRCULAR IMPORT — self_mod imports recorder at its module top, so
#      when recorder tried to import-back from self_mod during recorder's
#      own load, the import returned a partial module without the
#      constant. The bare `except ImportError: return {}` silently
#      swallowed the failure. 6/6 v0.8.1 rows in the live DB had
#      `gate_thresholds={}` — the entire provenance stamp was empty.
#   2. MODULE-LOAD SNAPSHOT — even if the import had worked, capturing
#      the value once at module load would silently lie if any code path
#      later mutated the threshold (A/B experiments, runtime config).
#      Provenance must record the LIVE value at write time.
#
# v0.8.3 fix:
#   - Threshold constants live in their own module
#     `liquid_org.eval.thresholds` — neither `self_mod` nor `recorder`
#     imports the other to read them. Cycle broken.
#   - The snapshot is now a per-call lookup, not a module-load cache.
#     One dict construction per recorded outcome; trivial.


AXES = (
    "ruff",
    "pytest",
    "ast",
    "composite",
    # v0.7-grader-continuous (additive). Recorded alongside the v0.1
    # axes; never substituted for them. Existing dashboards/queries that
    # read `axes.composite` keep working byte-identically.
    "ruff_fraction",
    "pytest_fraction",
    "composite_fine_grained",
    # v0.8-diagnostic-dims (additive, DIAGNOSTIC ONLY — never in any
    # composite). Z-scored alongside the others; matcher / Pareto /
    # Revise / Thompson all continue to read `composite`.
    "diff_lines",
    "files_touched",
    # v0.8-coverage-axis (additive; load-bearing ONLY in the self_mod
    # auto-merge gate, never in any composite). Vacuously 1.0 in the
    # recorder when no diff was supplied (matches AST axis convention).
    # self_mod.py reads the RAW GraderResult field to distinguish None
    # (tooling failure → allow) from 0.0 (dead-code → block).
    "coverage_changed_lines",
    # v0.9 M3.1 (real-repo bug-fix axes). Additive. Vacuously 1.0 here
    # when None (non-bugfix grader paths) so existing dashboards and
    # `composite` z-scoring stay byte-stable. The M5 auto-merge gate for
    # `task_class="real_repo_bug_fix"` reads the RAW GraderResult fields
    # (not these vacuous-1.0 axes) to distinguish None vs 0.0 — same
    # split-brain convention coverage_changed_lines uses.
    # See v0.9 M3 adversarial review #3 (drift) + #4 (anti-overfit)
    # findings about orphan fields: persistence here is the fix.
    "repro_red_to_green",
    "regression_subset_green",
    # v0.9 M3.1 (additive composite for the bug-fix path). Computed
    # WITHOUT the vacuous-ast 1.0 boost that biased the legacy
    # `composite` UP for real_repo trials (Adv M3 #4 finding #1). The
    # frozen v0.1 `composite` formula stays untouched; M5's auto-merge
    # gate reads `bug_fix_composite` instead for real_repo merges.
    "bug_fix_composite",
)


def _ast_score(
    validation: dict[str, dict[str, dict[str, Any]]],
    *,
    task_class: str | None = None,
) -> float | None:
    """Fraction of validated functions whose signature was preserved.

    Empty validation (no before/after snapshots) returns 1.0 — vacuously
    pass, no evidence either way — for every task_class EXCEPT
    `self_mod`. Once patch-application lands, real validation populates
    this with meaningful signal.

    v1.5 GOODHART-1 carve-out: for ``task_class == "self_mod"``, an empty
    validation returns ``None`` instead of 1.0. The self-mod cycle in
    `liquid_org.orchestration.self_mod.run_self_mod_attempt` builds its
    GraderResult with `ast_validation={}` because no AST refactor
    snapshots exist for that grading path — but the legacy "vacuous
    1.0" collapse meant the recorded composite was structurally pinned
    to (ruff + pytest + 1.0) / 3.0, mechanically rewarding the
    self-mod axis. Returning None propagates the "no AST signal"
    through `grader_result_to_axes` so the composite excludes the axis
    entirely (mean over the available continuous axes only). Other
    task_classes (`code_refactor`, `bug_fix`, `real_repo_bug_fix`)
    keep the vacuous-1.0 convention for byte-stable back-compat —
    their grading paths populate ast_validation when they have
    snapshots, and the historical no-snapshot case is a CI-mode "no
    refactor occurred" signal, not a missing-by-design gap.

    `task_class=None` (legacy callers) also returns 1.0 to preserve
    every existing call site that passes only the validation dict.
    """
    flat = [
        report
        for file_reports in validation.values()
        for report in file_reports.values()
    ]
    if not flat:
        if task_class == "self_mod":
            return None
        return 1.0
    passed = sum(
        1
        for r in flat
        if r.get("function_preserved") and r.get("signature_match")
    )
    return passed / len(flat)


def _ruff_fraction(result: "GraderResult") -> float:
    """Continuous ruff signal in [0, 1]. 1.0 means zero violations.

    Decay shape: `1 / (1 + n_violations)`. Chosen over `1 - n/lines` because
    the grader doesn't track lines-checked, and over `passing_files /
    total_files` because the typical refactor patch touches 1-2 files
    (file-level granularity would collapse to a 2-bucket binary). Monotone
    decreasing in violation count, asymptotic at 0, agrees with the binary
    `ruff_ok` at the endpoints.

    Falls back to the binary `1.0 if ruff_ok else 0.0` when violation count
    isn't available (pre-v0.7 callers or a JSON-parse failure).
    """
    if result.ruff_violations is None:
        return 1.0 if result.ruff_ok else 0.0
    return 1.0 / (1.0 + result.ruff_violations)


def _pytest_fraction(result: "GraderResult") -> float:
    """Continuous pytest signal in [0, 1] = passed / (passed+failed+errors).

    Skipped tests are excluded from the denominator — they're neither
    evidence-for nor evidence-against, and including them would let a
    test-suite author depress the score by adding @pytest.mark.skip
    decorations. Collection errors are counted as failures because a
    collection error means the test file couldn't even import (a
    syntax-error in the refactor or a broken `from` line) — strictly
    worse than a runtime failure.

    Returns the binary `1.0 if pytest_ok else 0.0` when no counts are
    available OR when the only signal is "0 passed, 0 failed" (an empty
    test suite — fall back to the exit code, don't divide by zero).
    """
    passed = result.pytest_passed or 0
    failed = result.pytest_failed or 0
    errors = result.pytest_errors or 0
    denom = passed + failed + errors
    if denom == 0:
        # No counts at all (parse failed) or empty suite — defer to binary.
        return 1.0 if result.pytest_ok else 0.0
    return passed / denom


def _diff_lines(result: "GraderResult") -> float:
    """Total touched lines from the proposer diff, floored at 1.

    `max(added + removed, 1)` — never zero. Two reasons: (a) downstream
    z-score consumers eventually take ratios / logs, and a zero would
    propagate as NaN / -inf without warning; (b) when the diff WAS
    supplied but parsed to "0 added, 0 removed" (a pathological case —
    e.g., a diff that only flips file modes), treating it as one unit of
    "size" is more honest than zero. Falls back to 0.0 when no diff was
    supplied at all (parser returned None) — that's the no-information
    signal and it's distinguishable from "diff parsed to zero" via the
    raw GraderResult fields the recorder doesn't surface.
    """
    added = result.diff_added_lines
    removed = result.diff_removed_lines
    if added is None and removed is None:
        return 0.0
    total = (added or 0) + (removed or 0)
    return float(max(total, 1))


def _files_touched(result: "GraderResult") -> float:
    """Number of files in the proposer diff. 0.0 when no diff was supplied.

    Binary-only diffs DO count files (parse_diff_shape includes binary
    markers in the file count) but contribute 0 to diff_lines. That's
    intentional — a binary flip is real work for `files_touched` but
    has no meaningful line-count signal for `diff_lines`.
    """
    n = result.diff_files_touched
    return float(n or 0)


def _coverage_axis(result: "GraderResult") -> float:
    """v0.8 coverage axis value for storage.

    None on the GraderResult (no diff, or coverage instrumentation
    failed) becomes 1.0 — vacuous pass, matching the AST axis
    convention (`_ast_score({}) == 1.0`). The auto-merge gate in
    `self_mod.py` reads the raw `GraderResult.coverage_changed_lines`
    attribute DIRECTLY to distinguish None from a real 0.0; the
    None→1.0 collapse here is purely for the stored-axis representation
    (it keeps z-scoring well-defined and existing dashboards stable).
    """
    if result.coverage_changed_lines is None:
        return 1.0
    return float(result.coverage_changed_lines)


def _repro_red_to_green_axis(result: "GraderResult") -> float:
    """v0.9 M3.1 stored-axis value for `repro_red_to_green`.

    None (non-bug-fix grader paths — `grade_refactor`, self-mod inline)
    becomes 1.0 vacuous. The M5 auto-merge gate for bug-fix tasks reads
    the RAW `GraderResult.repro_red_to_green` field DIRECTLY to
    distinguish None (not a bug-fix trial — silently allow) from 0.0
    (bug-fix trial that did not flip the repro test — hard block).
    Same split-brain convention as `_coverage_axis`.
    """
    if result.repro_red_to_green is None:
        return 1.0
    return float(result.repro_red_to_green)


def _regression_subset_green_axis(result: "GraderResult") -> float:
    """v0.9 M3.1 stored-axis value for `regression_subset_green`.

    Same None→1.0 vacuous-pass convention as `_repro_red_to_green_axis`.
    The M5 auto-merge gate reads the RAW GraderResult field directly.
    """
    if result.regression_subset_green is None:
        return 1.0
    return float(result.regression_subset_green)


def _bug_fix_composite(
    ruff_frac: float,
    pytest_frac: float,
    repro_axis: float,
    regression_axis: float,
) -> float:
    """v0.9 M3.1 — additive composite for the bug-fix grading path.

    Average of four CONTINUOUS axes: ruff_fraction, pytest_fraction,
    repro_red_to_green, regression_subset_green. Critically, this
    composite does NOT include `ast` (which is vacuously 1.0 on every
    bug-fix trial because `grade_bug_fix` doesn't populate
    `ast_validation`). Including ast would inflate the composite by
    a constant ~0.25 for real_repo vs toy refactor — the Adv M3 #4
    finding #1 "vacuous-ast 1.0 boost."

    For NON-bug-fix trials, the inputs collapse to vacuous-1.0 on the
    two repro/regression axes, so `bug_fix_composite` reduces to
    `(ruff_fraction + pytest_fraction + 2.0) / 4.0` — a stable but
    meaningless value the matcher will see as a constant within
    those task_classes. The matcher's existing within-class
    normalization (`_fetch_prior_axes` filters by task_class) keeps
    this from polluting cross-class comparisons.

    M5's bug-fix auto-merge gate reads this composite. Frozen v0.1
    `composite` and v0.7 `composite_fine_grained` stay untouched.
    """
    return (ruff_frac + pytest_frac + repro_axis + regression_axis) / 4.0


def grader_result_to_axes(
    result: "GraderResult",
    *,
    task_class: str | None = None,
) -> dict[str, float | None]:
    """Convert a GraderResult into the per-axis raw scores the recorder stores.

    v0.1 axes (`ruff`, `pytest`, `ast`, `composite`) are frozen — formula
    matches `pre_registration.md`. v0.7 additive axes (`ruff_fraction`,
    `pytest_fraction`, `composite_fine_grained`) live alongside them and
    never alter the v0.1 values. See `pre_registration_v0_7.md`.

    v0.8 axes are all additive:
      - `diff_lines`, `files_touched` (diagnostic; never read by gates)
      - `coverage_changed_lines` (vacuously 1.0 here; auto-merge gate in
        `self_mod.py` reads the RAW GraderResult field to distinguish
        None vs 0.0)
    None of the v0.8 axes enter any composite.

    v1.5 GOODHART-1 task_class threading: when ``task_class == "self_mod"``
    and `result.ast_validation` is empty (the self-mod cycle never has
    AST snapshots), `_ast_score` returns ``None`` instead of 1.0 and
    the `ast` axis + the `composite` / `composite_fine_grained` axes
    propagate None — the mean is degenerate, so the recorder reports
    "no signal" instead of mechanically pinning composite to a
    (ruff + pytest + 1.0) / 3.0 lower-bound. Non-self_mod task_classes
    (and `task_class=None` legacy callers) keep the byte-stable vacuous
    1.0 behavior.
    """
    # v0.1 (frozen formulas; v1.5 GOODHART-1: ast/composite can be None
    # for self_mod with no AST snapshots).
    ruff = 1.0 if result.ruff_ok else 0.0
    pytest_ = 1.0 if result.pytest_ok else 0.0
    ast_ = _ast_score(result.ast_validation, task_class=task_class)
    if ast_ is None:
        composite = None
    else:
        composite = (ruff + pytest_ + ast_) / 3.0

    # v0.7 (additive; ast is already continuous and unchanged). Same
    # None propagation as v0.1 composite.
    ruff_frac = _ruff_fraction(result)
    pytest_frac = _pytest_fraction(result)
    if ast_ is None:
        composite_fg = None
    else:
        composite_fg = (ruff_frac + pytest_frac + ast_) / 3.0

    # v0.8 (additive — none enter any composite). Diagnostic-dims:
    # never read by gates. coverage_changed_lines: read by the
    # self_mod.py auto-merge gate via the RAW GraderResult field
    # (not via this dict's vacuous-1.0 collapse).
    diff_lines = _diff_lines(result)
    files_touched = _files_touched(result)
    coverage_changed = _coverage_axis(result)

    # v0.9 M3.1 (additive — bug-fix axes). Vacuously 1.0 for non-bugfix
    # callers so dashboards stay byte-stable. M5's bug-fix auto-merge
    # gate reads the RAW GraderResult fields to distinguish None vs
    # 0.0 (same split-brain pattern as coverage_changed_lines).
    repro_red_to_green = _repro_red_to_green_axis(result)
    regression_subset_green = _regression_subset_green_axis(result)
    bug_fix_composite = _bug_fix_composite(
        ruff_frac, pytest_frac, repro_red_to_green, regression_subset_green
    )

    return {
        "ruff": ruff,
        "pytest": pytest_,
        "ast": ast_,
        "composite": composite,
        "ruff_fraction": ruff_frac,
        "pytest_fraction": pytest_frac,
        "composite_fine_grained": composite_fg,
        "diff_lines": diff_lines,
        "files_touched": files_touched,
        "coverage_changed_lines": coverage_changed,
        "repro_red_to_green": repro_red_to_green,
        "regression_subset_green": regression_subset_green,
        "bug_fix_composite": bug_fix_composite,
    }

