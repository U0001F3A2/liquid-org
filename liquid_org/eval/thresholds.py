"""Centralized gate thresholds.

v0.8.3 hotfix: lives in its own module to break the circular import
between `liquid_org.self_mod` (which uses the constants to gate merges)
and `liquid_org.feedback.recorder` (which snapshots them into
`raw_outcome.gate_thresholds` for provenance). The circular import
silently produced empty provenance stamps on every v0.8.1 row (6/6
in the live DB had `gate_thresholds={}` until this fix landed). Adversarial
review #1 of the v0.8.1 milestone caught it.

Both modules now import from here; neither imports the other at module
load. The cycle is broken.

Any future gate threshold added to the system should land in this module,
not back in `self_mod`.
"""

from __future__ import annotations

# v0.8 (coverage-axis). Self-mod auto-merge refuses a diff whose new
# Python lines have coverage_changed_lines < this threshold AND the
# value is a real float (not None). Tuned from a one-shot backfill on
# 239 historical composite=1.0 graphs (37.2% would have been blocked
# at 0.5; bimodal histogram with empty middle confirms robustness).
COVERAGE_VACUOUS_THRESHOLD: float = 0.5

# v0.8.1-Y. Normalize.py returns None (not 0.0) when a task_class's
# prior axis values have stddev below this floor. Conflating "no signal"
# with "exactly average" silently disables matcher selection pressure
# on degenerate buckets (e.g. self_mod where every passing run = 1.0).
MIN_STDDEV_FOR_SIGNAL: float = 0.05

# v1.5 COMPOUNDING-2. Upper bound on the in-class prior pool size at
# which the recorder's "monoculture window" cross-class fallback can
# fire. While the in-class pool sits in the window
# [MIN_PRIOR_N, MAX_IN_CLASS_POOL) AND its stddev on the composite axis
# is below MIN_STDDEV_FOR_SIGNAL, the recorder treats the pool as still
# bootstrapping (a degenerate but small in-class history) and falls
# back per-axis to the cross-class pool — same shape as the cold-start
# branch. Once the in-class pool grows past MAX_IN_CLASS_POOL the
# fallback is suppressed even if the pool is degenerate: at that
# scale a persistent collapse is more usefully surfaced as a structural
# problem (alerting / dashboards) than auto-papered-over by mixing in
# unrelated task classes. 50 is a deliberately loose guess — tunable.
MAX_IN_CLASS_POOL: int = 50


def snapshot() -> dict[str, float]:
    """Return the live threshold values as a dict.

    Called per-record in `recorder.record_outcome_for_graph` (NOT at
    module load — that was the v0.8.1 bug, captured stale values for
    any process that ran past a threshold tune). The cost is one dict
    construction per recorded outcome; trivial.
    """
    return {
        "coverage_vacuous": COVERAGE_VACUOUS_THRESHOLD,
        "min_stddev_for_signal": MIN_STDDEV_FOR_SIGNAL,
        "max_in_class_pool": float(MAX_IN_CLASS_POOL),
    }
