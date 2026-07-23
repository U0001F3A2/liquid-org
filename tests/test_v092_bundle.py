"""v0.9.2 — tests for the watchdog + budget + significance bundle.

Tests are organized by module so a failure points at one helper:
  - watchdog.py: timeout behavior, exception passthrough
  - budget.py: usage accumulation, dollar conversion, cap check
  - feedback/significance.py: Wilcoxon p-values, bootstrap CI, MDE
"""

from __future__ import annotations

import time

import pytest

from liquid_org.runtime.safety import (
    BudgetExceededError,
    UsageTracker,
    check_budget,
    global_tracker,
    record_usage,
)
from liquid_org.feedback.significance import (
    bootstrap_ci,
    format_lift_significance,
    min_detectable_effect,
    paired_wilcoxon,
)
from liquid_org.runtime.safety import (
    WatchdogTimeoutError,
    run_with_watchdog,
)


# ---------------------------------------------------------------------------
# watchdog.py (Reliability reviewer P0 #2)
# ---------------------------------------------------------------------------


def test_watchdog_returns_value_when_function_completes_in_time():
    """v0.9.2: happy path. Fast function returns its value through
    the watchdog wrapper unchanged."""
    def fast_add(a, b):
        return a + b
    assert run_with_watchdog(fast_add, 2, 3, timeout_s=5.0) == 5


def test_watchdog_raises_timeout_error_on_hang():
    """v0.9.2 core contract: a function that exceeds the timeout
    raises WatchdogTimeoutError so the M6 breaker can classify it
    as `infra_class="watchdog"`."""
    def hang():
        time.sleep(2.0)
        return "shouldn't get here"

    with pytest.raises(WatchdogTimeoutError, match="watchdog"):
        run_with_watchdog(hang, timeout_s=0.2)


def test_watchdog_passes_through_non_timeout_exceptions():
    """If the wrapped function raises something OTHER than a
    timeout, it must propagate unchanged so callers' existing
    classifier logic still fires."""
    def boom():
        raise ValueError("specific model failure")

    with pytest.raises(ValueError, match="specific model failure"):
        run_with_watchdog(boom, timeout_s=5.0)


def test_watchdog_carries_function_name_in_error_message():
    """The fn_name surfaces in the error so operators tailing logs
    know which trial timed out."""
    def slow_real_repo_trial():
        time.sleep(1.0)

    with pytest.raises(WatchdogTimeoutError, match="slow_real_repo_trial"):
        run_with_watchdog(slow_real_repo_trial, timeout_s=0.1)


# ---------------------------------------------------------------------------
# budget.py (Cost reviewer P0 #2)
# ---------------------------------------------------------------------------


def test_usage_tracker_accumulates_tokens_and_dollars():
    """Basic invariant: record_usage adds to running totals; dollar
    conversion uses the pricing table."""
    tracker = UsageTracker()
    tracker.record_usage("claude-haiku-4-5", 1_000_000, 500_000)
    # Haiku: $0.80/M input, $4.00/M output
    # Expected: 1M * 0.80 + 0.5M * 4.00 = 0.80 + 2.00 = $2.80
    assert tracker.input_tokens == 1_000_000
    assert tracker.output_tokens == 500_000
    assert tracker.dollars == pytest.approx(2.80, abs=0.01)


def test_usage_tracker_unknown_model_uses_default_pricing():
    """An unknown model name falls back to default pricing (Sonnet-
    shaped). Better than $0 which would silently under-report."""
    tracker = UsageTracker()
    tracker.record_usage("totally-fake-model-name", 1_000_000, 0)
    # Default: ($3.00, $15.00) → 1M input = $3
    assert tracker.dollars == pytest.approx(3.00, abs=0.01)


def test_check_budget_raises_when_cap_crossed():
    """v0.9.2 contract: BudgetExceededError fires when dollars > cap.
    Caller (CLI loop) catches + aborts."""
    tracker = global_tracker()
    tracker.reset()
    record_usage("claude-opus-4-7", 1_000_000, 0)  # = $15
    with pytest.raises(BudgetExceededError):
        check_budget(cap_usd=10.0)
    # Same call with cap=20 doesn't raise
    check_budget(cap_usd=20.0)


def test_check_budget_with_none_cap_is_noop():
    """Default behavior preserved: None cap means no budget check,
    legacy callers see no change."""
    tracker = global_tracker()
    tracker.reset()
    record_usage("claude-opus-4-7", 1_000_000, 1_000_000)  # = $90
    check_budget(cap_usd=None)  # no exception


def test_usage_tracker_per_model_breakdown():
    """The by_model dict lets the summary line show which model
    dominated cost — guides operator's --max-trials sizing."""
    tracker = UsageTracker()
    tracker.record_usage("claude-haiku-4-5", 100_000, 50_000)
    tracker.record_usage("claude-opus-4-7", 50_000, 25_000)
    tracker.record_usage("claude-haiku-4-5", 100_000, 50_000)
    haiku_in, haiku_out, haiku_dollars = tracker.by_model["claude-haiku-4-5"]
    assert haiku_in == 200_000
    assert haiku_out == 100_000
    opus_in, opus_out, opus_dollars = tracker.by_model["claude-opus-4-7"]
    assert opus_in == 50_000
    assert opus_out == 25_000
    # Opus is 5x Sonnet which is 5x Haiku — Opus dominates dollars
    assert opus_dollars > haiku_dollars


def test_usage_tracker_reset_zeros_everything():
    """After reset(), the tracker behaves as freshly-constructed."""
    tracker = UsageTracker()
    tracker.record_usage("claude-haiku-4-5", 1_000_000, 1_000_000)
    assert tracker.dollars > 0
    tracker.reset()
    assert tracker.input_tokens == 0
    assert tracker.output_tokens == 0
    assert tracker.dollars == 0.0
    assert tracker.by_model == {}


def test_pricing_table_includes_all_default_fallback_chain_models():
    """Regression-pin: every model that appears in the default
    ModelFallbackCaller chain (Haiku, Sonnet, Opus) must be in the
    pricing table — otherwise the fallback path silently
    under-reports cost."""
    from liquid_org.runtime.safety import _PRICING_USD_PER_M
    required = {
        "claude-haiku-4-5-20251001",
        "claude-sonnet-4-6",
        "claude-opus-4-7",
    }
    assert required.issubset(set(_PRICING_USD_PER_M.keys()))


# ---------------------------------------------------------------------------
# feedback/significance.py (Statistical reviewer P0 #1)
# ---------------------------------------------------------------------------


def test_wilcoxon_obvious_positive_lift_low_p_value():
    """When ON consistently beats OFF by a clear margin, the
    Wilcoxon p-value should be small. Tests aren't precision-pinned
    — just sanity check direction + magnitude."""
    on = [0.8, 0.9, 0.85, 0.95, 0.7, 0.88, 0.92]
    off = [0.5, 0.6, 0.55, 0.65, 0.4, 0.58, 0.62]
    result = paired_wilcoxon(on, off)
    assert result.p_value < 0.10
    assert result.n_effective == 7


def test_wilcoxon_no_lift_high_p_value():
    """When ON and OFF are statistically interchangeable, p ≈ 1."""
    on = [0.5, 0.6, 0.7, 0.5, 0.6, 0.7]
    off = [0.5, 0.6, 0.7, 0.5, 0.6, 0.7]
    # All differences are zero → undefined
    with pytest.raises(ValueError, match="undefined"):
        paired_wilcoxon(on, off)


def test_wilcoxon_drops_zero_difference_pairs():
    """Ties (on == off) are dropped from the rank-sum per Wilcoxon's
    standard procedure. n_effective reflects this."""
    on = [0.8, 0.7, 0.5, 0.6]
    off = [0.6, 0.7, 0.4, 0.6]  # 2 ties (index 1, 3)
    result = paired_wilcoxon(on, off)
    assert result.n_effective == 2


def test_wilcoxon_length_mismatch_raises():
    with pytest.raises(ValueError, match="same length"):
        paired_wilcoxon([1.0, 2.0], [1.0, 2.0, 3.0])


def test_bootstrap_ci_covers_observed_mean():
    """The CI must bracket the point estimate (the observed mean of
    diffs). If it doesn't, the resampling is broken."""
    diffs = [0.1, 0.2, -0.05, 0.15, 0.08, 0.12]
    ci = bootstrap_ci(diffs, n_resamples=2000, seed=42)
    assert ci.low <= ci.point_estimate <= ci.high


def test_bootstrap_ci_deterministic_with_seed():
    """Tests + reproducible reports need stable bounds."""
    diffs = [0.1, 0.2, -0.05, 0.15]
    a = bootstrap_ci(diffs, n_resamples=1000, seed=123)
    b = bootstrap_ci(diffs, n_resamples=1000, seed=123)
    assert a.low == b.low
    assert a.high == b.high


def test_bootstrap_ci_narrows_with_more_data():
    """With identical data shape, more resamples → tighter CI (in
    expectation; verify with a generous tolerance)."""
    diffs = [0.05, 0.1, 0.15, 0.2, 0.0, 0.08, 0.12, 0.18, 0.03, 0.07] * 5
    narrow = bootstrap_ci(diffs, n_resamples=5000, seed=42)
    # Half the data
    coarse = bootstrap_ci(diffs[:25], n_resamples=5000, seed=42)
    assert (narrow.high - narrow.low) <= (coarse.high - coarse.low)


def test_min_detectable_effect_decreases_with_n():
    """Larger N → smaller MDE (standard statistical intuition)."""
    mde_small = min_detectable_effect(n=5, alpha=0.10, power=0.80, sigma=0.15)
    mde_large = min_detectable_effect(n=50, alpha=0.10, power=0.80, sigma=0.15)
    assert mde_large < mde_small


def test_min_detectable_effect_increases_with_power():
    """Higher required power → larger MDE (we need a bigger effect
    to detect with higher confidence)."""
    mde_low = min_detectable_effect(n=10, alpha=0.10, power=0.50, sigma=0.15)
    mde_high = min_detectable_effect(n=10, alpha=0.10, power=0.95, sigma=0.15)
    assert mde_high > mde_low


# ---------------------------------------------------------------------------
# format_lift_significance (shared by run_multi_trial + dogfood_calibrated)
# ---------------------------------------------------------------------------


def test_format_lift_significance_renders_full_block():
    """With >= 2 paired tasks the rendered block carries Wilcoxon + bootstrap
    CI + MDE, labelled by axis, and uses a SINGLE percent sign (regression
    guard for the old dogfood_calibrated '90%%' typo)."""
    on = [1.0, 0.6, 0.9]
    off = [0.8, 0.7, 0.7]
    out = format_lift_significance(on, off, axis_label="binary composite")
    assert "significance (binary composite):" in out
    assert "paired Wilcoxon:" in out
    assert "90% bootstrap CI on mean lift:" in out
    assert "min detectable effect at N=3" in out
    assert "%%" not in out  # the old inline copy mis-rendered this


def test_format_lift_significance_skips_below_two_pairs():
    """Fewer than 2 paired tasks → a one-line 'skipped' explanation, not a
    bare delta (and never a crash)."""
    out = format_lift_significance([1.0], [0.5], axis_label="fine-grained")
    assert out == "  (significance skipped for fine-grained: <2 paired tasks)"


def test_format_lift_significance_skips_on_length_mismatch():
    """Mismatched ON/OFF list lengths are treated as 'skipped', not scored."""
    out = format_lift_significance([1.0, 0.9], [0.5], axis_label="x")
    assert "significance skipped for x" in out


def test_format_lift_significance_returns_string_does_not_print(capsys):
    """The helper RETURNS the block (caller prints) — it must not print
    anything itself, so callers control spacing."""
    format_lift_significance([1.0, 0.6], [0.8, 0.7], axis_label="x")
    assert capsys.readouterr().out == ""
