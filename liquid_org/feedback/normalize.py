"""Outcome normalization.

Sample-stddev z-score against prior outcomes in the same task class.
Constraints from contract 04:
  - sample stddev (n-1 denominator), not population
  - n < 3 returns 0.0 (insufficient data — explicit "we don't know yet" signal)
  - z-scores clipped to [-3, +3] to limit outlier dominance
  - v0.8.1: prior stddev < `MIN_STDDEV_FOR_SIGNAL` returns `None` (NOT 0.0).
    The prior v0.1 contract collapsed degenerate distributions to 0.0,
    silently conflating "I'm exactly average" with "the prior gives no
    signal." That was load-bearing for the v0.8 self-mod monoculture
    failure mode the reviewer flagged: 7/7 self_mod composites were
    exactly 1.0 → stddev=0 → every future self_mod z_score was 0.0
    forever, which the matcher / Pareto / Thompson layers all read as
    "uninteresting" rather than "no information." None propagates the
    no-signal semantics correctly: orchestrator's `isinstance(_, int |
    float)` filters skip the axis, and the matcher's `outcome_z_score:
    float | None` schema already tolerated this case.

v1.5 COMPOUNDING-2 cross-reference: `MIN_STDDEV_FOR_SIGNAL` does the
right thing inside `z_score`, but if EVERY z_score call on a task_class
returns None because the in-class pool is degenerate, the matcher /
Pareto / Thompson layers go silent across the board. The recorder's
`_fetch_prior_axes` (in `liquid_org.feedback.recorder.persistence`)
detects that monoculture-window state ON THE COMPOSITE AXIS and falls
back to cross-class priors for the in-window record — same shape as
the existing cold-start fallback. This module's threshold stays at
0.05 (unchanged); the fix lives entirely upstream in pool selection.
"""

from __future__ import annotations

import math
from typing import Iterable


Z_CLIP = 3.0
MIN_PRIOR_N = 3

# v0.8.1: the prior stddev floor below which we return None instead of
# z-scoring. 0.05 is well above floating-point noise but below any
# meaningful spread on the [0, 1]-bounded axes we record (ruff /
# pytest / ast / composite). A bucket of priors that varies less than
# 0.05 in stddev across the task_class is operationally indistinguishable
# from a constant — the recorded grader signal carries no separation
# information for the matcher / Thompson stages.
MIN_STDDEV_FOR_SIGNAL = 0.05


def z_score(
    current: float | None, prior_scores: Iterable[float]
) -> float | None:
    """Sample-stddev z-score of `current` against `prior_scores`.

    Returns 0.0 when n < MIN_PRIOR_N — the contract-04 "not enough
    evidence yet, treat as unknown but writeable" signal that the rest
    of the pipeline interprets as average. Distinguishing this from a
    real-zero z is intentionally a v2 problem.

    v0.8.1: returns None when the prior stddev is below
    `MIN_STDDEV_FOR_SIGNAL`. This is a STRONGER no-information signal
    than n<3 — we have plenty of priors but they're all bunched up, so
    the standardized scale is meaningless. Downstream consumers
    (matcher, orchestrator Pareto top-scorer, Thompson) handle None as
    "skip this row's signal on this axis" — see normalize_axes for the
    dict shape contract.

    Existing v0.1 behavior for n<3 (returns 0.0) is preserved — that's
    a different "I have no data" case that the codebase's downstream
    arithmetic depends on (e.g. `composite_z = 0.0` for first-run
    talents). The v0.8.1 change targets the degenerate-distribution
    case specifically.

    v1.5 GOODHART-1: ``current`` may now be ``None`` when an axis
    (ast / composite / composite_fine_grained for the self_mod path
    with empty ast_validation) had no signal to record. The
    normalized result is also ``None`` — propagating the "no signal"
    semantics through. Same return-value shape as the degenerate-
    stddev case above, which downstream consumers already tolerate.
    """
    if current is None:
        # v1.5 GOODHART-1: nothing to z-score against. Propagate the
        # no-signal value rather than collapse to 0.0 (which would
        # silently let the matcher learn "no AST data == exactly
        # average" — the very same conflation v0.8.1 fixed for
        # degenerate priors).
        return None
    priors = [float(x) for x in prior_scores]
    if len(priors) < MIN_PRIOR_N:
        return 0.0

    n = len(priors)
    mean = sum(priors) / n
    sq_diff_sum = sum((x - mean) ** 2 for x in priors)
    sample_var = sq_diff_sum / (n - 1)
    stddev = math.sqrt(sample_var)

    if stddev < MIN_STDDEV_FOR_SIGNAL:
        # v0.8.1: degenerate priors — no separation signal exists on this
        # axis for this task_class. Return None so downstream can tell
        # "uninformative" from "exactly average."
        return None

    raw = (float(current) - mean) / stddev
    return max(-Z_CLIP, min(Z_CLIP, raw))


def normalize_axes(
    current_axes: dict[str, float | None],
    prior_axes: dict[str, list[float]],
) -> dict[str, float | None]:
    """Per-axis z-score; preserves all input keys.

    v0.8.1: axis values may now be `None` when the prior distribution for
    that axis has collapsed (stddev < MIN_STDDEV_FOR_SIGNAL). The dict
    KEY is always preserved — recorder code paths (`normalized["composite"]`,
    `set(normalized.keys()) == set(AXES)` assertion in tests) keep working.
    Downstream consumers that need a numeric value (e.g. dogfood's
    `float(result.normalized["composite"])` table column) must continue to
    treat the first-run / "no priors" case (which returns 0.0) and the
    "degenerate priors" case (which returns None) differently — the
    latter only arises after MIN_PRIOR_N graphs have accumulated in the
    same task_class with no spread, which is the v0.8 self-mod
    monoculture pattern.
    """
    return {
        axis: z_score(current_axes[axis], prior_axes.get(axis, []))
        for axis in current_axes
    }
