"""v1.2-m1.1 — Tests for env-var feature flag.

The flag exists so v1.2-m2's orchestrator wiring can be disabled at
runtime WITHOUT a code revert if production observations go sideways.
Default OFF — opting in is explicit.
"""

from __future__ import annotations

import pytest

from liquid_org.config import feature_flags
from liquid_org.config.feature_flags import EXTRACTOR_ENABLED_ENV, extractor_enabled


def test_extractor_disabled_by_default(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv(EXTRACTOR_ENABLED_ENV, raising=False)
    assert extractor_enabled() is False


@pytest.mark.parametrize("truthy", ["1", "true", "TRUE", "yes", "on", " 1 "])
def test_extractor_enabled_on_truthy_values(
    monkeypatch: pytest.MonkeyPatch, truthy: str
):
    monkeypatch.setenv(EXTRACTOR_ENABLED_ENV, truthy)
    assert extractor_enabled() is True


@pytest.mark.parametrize(
    "falsy", ["0", "false", "no", "off", "", "random", "yesplease"]
)
def test_extractor_disabled_on_falsy_or_garbage_values(
    monkeypatch: pytest.MonkeyPatch, falsy: str
):
    monkeypatch.setenv(EXTRACTOR_ENABLED_ENV, falsy)
    assert extractor_enabled() is False


def test_env_var_key_is_canonical():
    """If this assertion ever fails, someone renamed the env var
    without updating callers. Caught at test time, not at production
    deploy time."""
    assert EXTRACTOR_ENABLED_ENV == "LIQUID_V1_2_EXTRACTOR_ENABLED"
    assert hasattr(feature_flags, "extractor_enabled")
