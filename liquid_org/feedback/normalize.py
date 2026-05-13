"""Outcome normalization.

Sample-stddev z-score against prior outcomes in the same task class.
Constraints from contract 04:
  - sample stddev (n-1 denominator), not population
  - n < 3 returns 0.0 (insufficient data — explicit "we don't know yet" signal)
  - z-scores clipped to [-3, +3] to limit outlier dominance
  - stddev == 0 returns 0.0 (all priors identical; nothing to normalize against)
"""

from __future__ import annotations

import math
from typing import Iterable


Z_CLIP = 3.0
MIN_PRIOR_N = 3


def z_score(current: float, prior_scores: Iterable[float]) -> float:
    priors = [float(x) for x in prior_scores]
    if len(priors) < MIN_PRIOR_N:
        return 0.0

    n = len(priors)
    mean = sum(priors) / n
    sq_diff_sum = sum((x - mean) ** 2 for x in priors)
    sample_var = sq_diff_sum / (n - 1)
    stddev = math.sqrt(sample_var)

    if stddev == 0.0:
        return 0.0

    raw = (float(current) - mean) / stddev
    return max(-Z_CLIP, min(Z_CLIP, raw))


def normalize_axes(
    current_axes: dict[str, float],
    prior_axes: dict[str, list[float]],
) -> dict[str, float]:
    return {
        axis: z_score(current_axes[axis], prior_axes.get(axis, []))
        for axis in current_axes
    }
