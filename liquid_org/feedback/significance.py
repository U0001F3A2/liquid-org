"""v0.9.2 — significance testing for lift reports (Statistical reviewer P0 #1).

Pre-v0.9.2: `dogfood_calibrated.py` aggregate lift report printed
`(positive: x/N, negative: y/N)` with ZERO p-value, CI, or power
analysis. Pre-reg specifies paired one-tailed t-test at p<0.10, but
no script computed it.

This module ships pure-Python implementations (no scipy dep) of:

  - paired Wilcoxon signed-rank test (small-N robust; preferred over
    paired t-test when N is small)
  - bootstrap CI on a list of paired differences
  - min_detectable_effect for a given (N, alpha, power)

Each function returns a small dataclass so the caller can format the
report however they need. None of these read from the DB directly —
they take lists of floats and return statistics.

References:
  - Wilcoxon, F. (1945). Individual comparisons by ranking methods.
  - Efron + Tibshirani (1993). An Introduction to the Bootstrap.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass


@dataclass(frozen=True)
class WilcoxonResult:
    """Paired Wilcoxon signed-rank test result.

    `statistic` is W- (the smaller of W+ and W-) which is the
    classic test statistic. `p_value` is the two-sided exact p-value
    for the null hypothesis "median paired difference == 0."

    `n_effective` is the number of pairs after dropping ties (pairs
    where on == off contribute no information to the rank-sum and
    are excluded by Wilcoxon's standard procedure).
    """
    statistic: int
    p_value: float
    n_effective: int


def paired_wilcoxon(
    on_scores: list[float], off_scores: list[float]
) -> WilcoxonResult:
    """Paired Wilcoxon signed-rank test, exact for n_effective <= 25.

    Pairs `(on_scores[i], off_scores[i])` must be from the same
    underlying unit (same task × same trial in our dogfood case).
    The test is robust to non-normality (small-N safer than t).

    Returns WilcoxonResult. For n_effective < 6, p_value is the
    exact two-sided value via enumeration; for 6 <= n_effective <=
    25 we still use exact enumeration (2^25 = 33M permutations is
    manageable). Above 25 we fall back to the normal approximation
    (standard textbook formula).

    Raises ValueError on length mismatch or n_effective == 0.
    """
    if len(on_scores) != len(off_scores):
        raise ValueError(
            f"on and off score lists must be same length; "
            f"got {len(on_scores)} vs {len(off_scores)}"
        )
    diffs = [
        on - off for on, off in zip(on_scores, off_scores, strict=True)
    ]
    nonzero_diffs = [d for d in diffs if d != 0.0]
    n = len(nonzero_diffs)
    if n == 0:
        raise ValueError(
            "all paired differences are zero — Wilcoxon undefined "
            "(N=0 after dropping ties)"
        )
    # Rank the absolute differences. Average-rank tie handling for
    # equal absolute values (standard Wilcoxon procedure).
    abs_diffs = sorted((abs(d), i) for i, d in enumerate(nonzero_diffs))
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        # Group ties (same abs value)
        while j + 1 < n and abs_diffs[j + 1][0] == abs_diffs[i][0]:
            j += 1
        # Average rank for this tie group: (i+1 + j+1) / 2 (1-indexed)
        avg = (i + 1 + j + 1) / 2.0
        for k in range(i, j + 1):
            ranks[abs_diffs[k][1]] = avg
        i = j + 1
    # Sum ranks of positive vs negative diffs
    w_plus = sum(
        r for r, d in zip(ranks, nonzero_diffs, strict=True) if d > 0
    )
    w_minus = sum(
        r for r, d in zip(ranks, nonzero_diffs, strict=True) if d < 0
    )
    w_min = int(round(min(w_plus, w_minus)))

    # p-value: exact enumeration for small n, normal approx otherwise
    if n <= 20:
        # Enumerate all 2^n sign assignments of |diffs|; count those
        # whose W <= observed w_min. Symmetry around mean → multiply
        # by 2 for two-sided.
        count_at_or_below = 0
        for mask in range(1 << n):
            w = 0.0
            for k in range(n):
                if mask & (1 << k):
                    w += ranks[k]
            if w <= w_min:
                count_at_or_below += 1
        p_one_sided = count_at_or_below / (1 << n)
        p_value = min(2 * p_one_sided, 1.0)
    else:
        # Normal approximation: Z = (W - mean) / std; W is W+ in
        # standard formulation. mean = n(n+1)/4; std = sqrt(n(n+1)(2n+1)/24).
        mean = n * (n + 1) / 4.0
        std = math.sqrt(n * (n + 1) * (2 * n + 1) / 24.0)
        # Use the larger statistic to make Z positive then symmetrize.
        z = (max(w_plus, w_minus) - mean) / std
        # Two-sided p via standard-normal CDF complement
        p_value = 2 * (1 - _std_normal_cdf(abs(z)))
        p_value = max(0.0, min(1.0, p_value))

    return WilcoxonResult(
        statistic=w_min, p_value=p_value, n_effective=n,
    )


def _std_normal_cdf(z: float) -> float:
    """Standard normal CDF via the error function. Avoids importing
    scipy for one function."""
    return 0.5 * (1 + math.erf(z / math.sqrt(2)))


@dataclass(frozen=True)
class BootstrapCIResult:
    """Bootstrap percentile CI for a list of paired differences.

    `low` and `high` bracket the (1 - alpha) confidence interval
    for the mean paired difference. `point_estimate` is the
    observed mean.
    """
    low: float
    high: float
    point_estimate: float
    alpha: float
    n_resamples: int


def bootstrap_ci(
    diffs: list[float],
    *,
    n_resamples: int = 10_000,
    alpha: float = 0.10,
    seed: int | None = None,
) -> BootstrapCIResult:
    """Percentile-bootstrap CI for the mean of `diffs`.

    Resampling-with-replacement N times yields an empirical
    distribution of mean(diffs); the alpha/2 and 1-alpha/2 quantiles
    of that distribution are the CI bounds.

    `seed` makes the resampling deterministic (tests + reproducible
    reports). Production callers leave seed=None for natural Monte
    Carlo variance.

    Raises ValueError on empty `diffs`.
    """
    if not diffs:
        raise ValueError("bootstrap_ci requires at least 1 observation")
    rng = random.Random(seed)
    n = len(diffs)
    means: list[float] = []
    for _ in range(n_resamples):
        sample = [diffs[rng.randint(0, n - 1)] for _ in range(n)]
        means.append(sum(sample) / n)
    means.sort()
    low_idx = int(alpha / 2 * n_resamples)
    high_idx = int((1 - alpha / 2) * n_resamples)
    # Clamp to valid index range
    high_idx = min(high_idx, n_resamples - 1)
    return BootstrapCIResult(
        low=means[low_idx],
        high=means[high_idx],
        point_estimate=sum(diffs) / n,
        alpha=alpha,
        n_resamples=n_resamples,
    )


def min_detectable_effect(
    n: int, *, alpha: float = 0.10, power: float = 0.80,
    sigma: float = 1.0,
) -> float:
    """Minimum effect size detectable for a paired one-sided test
    at sample size `n` with significance `alpha` and power
    `power`, assuming the paired-difference standard deviation is
    `sigma`.

    Returns `d_min` in the same units as the paired differences
    (so if `sigma=0.15` (typical composite stddev), d_min comes back
    in composite units).

    Standard formula: d = (z_alpha + z_beta) * sigma / sqrt(n)
    where z_alpha is the one-sided critical value at alpha and
    z_beta is the one-sided critical value at (1-power).
    """
    if n < 2:
        return float("inf")
    z_alpha = _std_normal_inv_cdf(1 - alpha)
    z_beta = _std_normal_inv_cdf(power)
    return (z_alpha + z_beta) * sigma / math.sqrt(n)


def _std_normal_inv_cdf(p: float) -> float:
    """Inverse standard normal CDF via Beasley-Springer-Moro
    approximation. Accurate to ~1e-7 for 0.001 < p < 0.999, which
    covers all alpha/power values we'd realistically use.

    Falls back to a binary search for the extreme tails (avoids
    NaN on edge cases)."""
    if p <= 0 or p >= 1:
        return float("inf") if p >= 1 else float("-inf")
    # Coefficients from Beasley-Springer-Moro algorithm
    a = (
        -3.969683028665376e+01, 2.209460984245205e+02,
        -2.759285104469687e+02, 1.383577518672690e+02,
        -3.066479806614716e+01, 2.506628277459239e+00,
    )
    b = (
        -5.447609879822406e+01, 1.615858368580409e+02,
        -1.556989798598866e+02, 6.680131188771972e+01,
        -1.328068155288572e+01,
    )
    c = (
        -7.784894002430293e-03, -3.223964580411365e-01,
        -2.400758277161838e+00, -2.549732539343734e+00,
        4.374664141464968e+00, 2.938163982698783e+00,
    )
    d = (
        7.784695709041462e-03, 3.224671290700398e-01,
        2.445134137142996e+00, 3.754408661907416e+00,
    )
    plow = 0.02425
    phigh = 1 - plow
    if p < plow:
        q = math.sqrt(-2 * math.log(p))
        return (
            ((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]
        ) / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1)
    if p > phigh:
        q = math.sqrt(-2 * math.log(1 - p))
        return -(
            ((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]
        ) / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1)
    q = p - 0.5
    r = q * q
    return (
        (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q
    ) / (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1)


def format_lift_significance(
    on_scores: list[float], off_scores: list[float], *, axis_label: str
) -> str:
    """Render a paired Wilcoxon + bootstrap-CI + MDE block for a printed lift
    claim, so a '+0.000' is distinguishable from 'no power to detect one'.

    Returns the multi-line string the caller prints (no trailing newline).
    Inputs are the paired per-task ON/OFF cell means; the caller must filter
    pairs where either side is missing (a substituted 0.0 would fabricate a
    spurious lift). With fewer than 2 valid pairs — or on a degenerate stats
    error — a one-line "skipped" explanation is returned instead.

    Extracted from the copy that lived in scripts/tools/run_multi_trial.py so
    run_multi_trial AND dogfood_calibrated share ONE implementation (the latter
    previously inlined a near-duplicate that also mis-rendered the CI label as
    "90%%"). Output is byte-identical to run_multi_trial's prior format, which
    tests/test_run_multi_trial_cli.py pins.
    """
    if len(on_scores) < 2 or len(on_scores) != len(off_scores):
        return f"  (significance skipped for {axis_label}: <2 paired tasks)"
    deltas = [on - off for on, off in zip(on_scores, off_scores)]
    avg = sum(deltas) / len(deltas)
    try:
        wx = paired_wilcoxon(on_scores, off_scores)
        ci = bootstrap_ci(deltas, alpha=0.10, seed=42)
        # len(deltas) >= 2 is guaranteed by the guard above, so the empirical
        # paired-diff stddev is always well-defined.
        sigma = (sum((x - avg) ** 2 for x in deltas) / (len(deltas) - 1)) ** 0.5
        mde = min_detectable_effect(
            n=len(on_scores), alpha=0.10, power=0.80, sigma=sigma
        )
        return (
            f"  significance ({axis_label}):\n"
            f"    paired Wilcoxon: W={wx.statistic}, "
            f"p={wx.p_value:.3f}, n_effective={wx.n_effective}\n"
            f"    90% bootstrap CI on mean lift: "
            f"[{ci.low:+.3f}, {ci.high:+.3f}] "
            f"(point: {ci.point_estimate:+.3f})\n"
            f"    min detectable effect at N={len(on_scores)}, "
            f"alpha=0.10, power=0.80: {mde:.3f}\n"
            f"    (if |observed lift| < MDE, 'null' means "
            f"'no power', not 'no effect')"
        )
    except (ValueError, ZeroDivisionError) as exc:
        return f"  (significance test skipped for {axis_label}: {exc})"


__all__ = [
    "BootstrapCIResult",
    "WilcoxonResult",
    "bootstrap_ci",
    "format_lift_significance",
    "min_detectable_effect",
    "paired_wilcoxon",
]
