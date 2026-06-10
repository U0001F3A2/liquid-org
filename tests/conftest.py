"""Shared pytest fixtures."""

from __future__ import annotations

import pytest

import liquid_org.store.artifacts as _artifacts


@pytest.fixture(autouse=True)
def _isolate_artifacts(tmp_path, monkeypatch):
    """Redirect on-disk artifact writes to a per-test tmp_path.

    The orchestrator + recorder write per-graph artifacts under
    `liquid_artifacts/` by default; without this fixture every test that
    exercises those paths would litter the project root. Override:
    monkeypatch the resolver function so all calls return a tmp_path subdir.
    """
    root = tmp_path / "liquid_artifacts"
    monkeypatch.setattr(_artifacts, "default_artifacts_root", lambda project_root=None: root)


@pytest.fixture(autouse=True)
def _reset_caller_cache():
    """v0.3.1: reset the process-global ModelFallbackCaller cache between
    tests. Without this, a `_known_failing_models` set populated by one
    test (e.g. via real-anthropic auth tests) could leak into another."""
    from liquid_org.orchestrator import reset_caller_cache

    reset_caller_cache()
    yield
    reset_caller_cache()
