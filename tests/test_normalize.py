"""z-score normalization tests."""

from __future__ import annotations

import pytest

from liquid_org.feedback.normalize import normalize_axes, z_score


def test_returns_zero_when_fewer_than_three_priors():
    assert z_score(5.0, []) == 0.0
    assert z_score(5.0, [3.0]) == 0.0
    assert z_score(5.0, [3.0, 4.0]) == 0.0


def test_returns_zero_when_all_priors_identical():
    # stddev is exactly zero -> we cannot z-score against degenerate data.
    assert z_score(7.0, [5.0, 5.0, 5.0]) == 0.0


def test_uses_sample_stddev_not_population():
    # priors: 1, 2, 3 -> mean 2, sample variance = (1 + 0 + 1) / 2 = 1, stddev = 1.
    # If population variance were used (denominator n=3), variance ≈ 0.667.
    # With current=3, z = (3-2)/1.0 = 1.0 (sample). Population z would be ~1.225.
    assert z_score(3.0, [1.0, 2.0, 3.0]) == pytest.approx(1.0)


def test_clips_to_plus_minus_three():
    # priors flat: 0,1,2 (mean 1, sd 1). current = 100 -> raw z = 99; clip to 3.
    assert z_score(100.0, [0.0, 1.0, 2.0]) == 3.0
    assert z_score(-100.0, [0.0, 1.0, 2.0]) == -3.0


def test_normalize_axes_dispatches_per_axis():
    out = normalize_axes(
        current_axes={"ruff": 1.0, "pytest": 5.0},
        prior_axes={"ruff": [0.0, 1.0, 2.0], "pytest": [0.0, 1.0, 2.0]},
    )
    assert out["ruff"] == pytest.approx(0.0)
    assert out["pytest"] == 3.0  # clipped


def test_normalize_axes_handles_missing_priors_axis():
    out = normalize_axes(
        current_axes={"a": 5.0},
        prior_axes={},  # nothing for 'a' -> n < 3
    )
    assert out["a"] == 0.0
