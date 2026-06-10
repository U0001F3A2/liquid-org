"""Outcome recorder package.

Split out of the original 816-LOC `liquid_org/feedback/recorder.py`
in v1.4-m7. Public API preserved via re-exports — every existing
`from liquid_org.feedback.recorder import record_outcome_for_graph`
call site continues to work unchanged.

Two sub-modules:

  - `axes.py` — pure-function axis computation. Holds
    `GRADER_VERSION`, the `AXES` tuple of recorded dimensions, the
    per-axis helpers (`_ast_score`, `_ruff_fraction`,
    `_pytest_fraction`, `_diff_lines`, `_files_touched`,
    `_coverage_axis`, `_repro_red_to_green_axis`,
    `_regression_subset_green_axis`, `_bug_fix_composite`), and
    the top-level `grader_result_to_axes(result) -> dict[str, float]`
    converter. Zero DB / IO; deterministic + fully unit-testable
    on a fixture GraderResult.

  - `persistence.py` — the DB-write half. Holds the
    `record_outcome_for_graph` top-level entry point + helpers
    (`_fetch_prior_axes`, `_append_history_entry`,
    `_maybe_supersede_parent`, `_update_thompson_counters`).
    Imports from `axes.py`; never imported the other way around
    (one-way dependency, easy to reason about).

New code can import either module directly for clarity:
  from liquid_org.feedback.recorder.axes import grader_result_to_axes
  from liquid_org.feedback.recorder.persistence import record_outcome_for_graph

The package-level re-exports below are the back-compat layer.
"""

from __future__ import annotations

from liquid_org.feedback.recorder.axes import (
    AXES,
    GRADER_VERSION,
    _ast_score,
    _bug_fix_composite,
    _coverage_axis,
    _diff_lines,
    _files_touched,
    _pytest_fraction,
    _regression_subset_green_axis,
    _repro_red_to_green_axis,
    _ruff_fraction,
    grader_result_to_axes,
)
from liquid_org.feedback.recorder.persistence import (
    record_outcome_for_graph,
)

__all__ = [
    "AXES",
    "GRADER_VERSION",
    "grader_result_to_axes",
    "record_outcome_for_graph",
    # Internal axis helpers re-exported for test compatibility:
    "_ast_score",
    "_bug_fix_composite",
    "_coverage_axis",
    "_diff_lines",
    "_files_touched",
    "_pytest_fraction",
    "_regression_subset_green_axis",
    "_repro_red_to_green_axis",
    "_ruff_fraction",
]
