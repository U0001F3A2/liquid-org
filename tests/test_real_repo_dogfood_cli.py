"""v1.5 ANTI-OVERFIT-1 — pin that
`scripts/real_repo_dogfood.py --use-claude-code` threads the bridge.

The script's REGISTRY ships empty (v0.9 M4 framework-only); to drive
the trial loop the test injects a single RepoSpec via monkeypatch and
stubs out `run_with_watchdog` / `run_one_real_repo_trial` so no real
clone / pytest / LLM call happens.
"""

from __future__ import annotations

import importlib
import sys
from pathlib import Path


_TRUE_REPO_ROOT = Path(__file__).resolve().parent.parent


def _import_script_module(dotted: str):
    if str(_TRUE_REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(_TRUE_REPO_ROOT))
    return importlib.import_module(dotted)


def _fake_spec():
    """Minimal RepoSpec stand-in for the trial loop. The CLI only reads
    `.key` from each spec; a SimpleNamespace is enough."""
    from types import SimpleNamespace
    return SimpleNamespace(key="fake-spec-1")


def _fake_trial_result(spec_key: str = "fake-spec-1"):
    """Stub RealRepoTrialResult — the CLI prints a row and aggregates
    pass rates from a handful of attributes."""
    from types import SimpleNamespace
    return SimpleNamespace(
        spec_key=spec_key,
        bug_category="api_misuse",
        apply_ok=True,
        repro_red_to_green=1.0,
        regression_subset_green=1.0,
        pytest_ok=True,
    )


def test_use_claude_code_flag_threads_bridge_to_trial_runner(monkeypatch, capsys):
    """--use-claude-code: the seam dict must reach run_one_real_repo_trial."""
    module = _import_script_module("scripts.real_repo_dogfood")

    # Inject a one-entry REGISTRY so _select_specs has something to dispatch.
    fake_spec = _fake_spec()
    monkeypatch.setattr(module, "REGISTRY", (fake_spec,))
    # _select_specs reads the module-level REGISTRY tuple via the
    # `from liquid_org.real_repo import REGISTRY` line — patch that name
    # specifically (and also the registry module for safety).
    import liquid_org.real_repo as real_repo_mod
    monkeypatch.setattr(real_repo_mod, "REGISTRY", (fake_spec,))

    captured: list[dict] = []

    def _fake_run_with_watchdog(fn, spec, **kwargs):
        # run_with_watchdog forwards **kwargs to fn — capture for the
        # assertion. Strip the watchdog-only kwargs before forwarding
        # so the assertion sees the trial-runner's kwargs cleanly.
        trial_kwargs = {
            k: v for k, v in kwargs.items()
            if k not in ("timeout_s", "fn_name")
        }
        captured.append(trial_kwargs)
        return _fake_trial_result(spec.key)

    monkeypatch.setattr(module, "run_with_watchdog", _fake_run_with_watchdog)

    # Stub DB / talent seeding (no real engine needed).
    monkeypatch.setattr(module, "make_engine", lambda *_a, **_kw: object())
    monkeypatch.setattr(module, "create_all", lambda *_a, **_kw: None)
    monkeypatch.setattr(module, "seed_talents_into", lambda *_a, **_kw: 0)
    monkeypatch.setattr(module, "start_run", lambda *_a, **_kw: "run-fake")
    monkeypatch.setattr(module, "complete_run", lambda *_a, **_kw: None)
    monkeypatch.setattr(module, "abort_run", lambda *_a, **_kw: None)
    # Skip the prior-pool drift lookup (it would touch the engine).
    monkeypatch.setattr(
        module, "prior_per_category_pass_rate", lambda *_a, **_kw: {}
    )
    # check_budget should be a no-op in this test.
    monkeypatch.setattr(module, "check_budget", lambda *_a, **_kw: None)

    # Track the bridge.
    from liquid_org.composition import bridge as bridge_mod

    bridge_calls: list[str] = []
    real_build = bridge_mod.build_claude_code_seams

    def _spy_build(model: str = "opus"):
        bridge_calls.append(model)
        return real_build(model)

    monkeypatch.setattr(bridge_mod, "build_claude_code_seams", _spy_build)

    monkeypatch.setattr(sys, "argv", [
        "real_repo_dogfood", "--max-trials", "1", "--use-claude-code",
    ])

    module.main()
    capsys.readouterr()

    assert bridge_calls == ["opus"], (
        f"--use-claude-code must call build_claude_code_seams('opus'); "
        f"got {bridge_calls!r}"
    )

    assert captured, "trial runner was never invoked"
    trial_kwargs = captured[0]
    for key in (
        "llm_factory", "signature_client", "matcher_client",
        "signature_cache", "judge_client",
    ):
        assert trial_kwargs.get(key) is not None, (
            f"--use-claude-code must forward {key!r} to "
            f"run_one_real_repo_trial; got {trial_kwargs.get(key)!r}"
        )


def test_default_path_does_not_construct_bridge(monkeypatch, capsys):
    """No --use-claude-code: every bridge kwarg None, helper never called."""
    module = _import_script_module("scripts.real_repo_dogfood")

    fake_spec = _fake_spec()
    monkeypatch.setattr(module, "REGISTRY", (fake_spec,))
    import liquid_org.real_repo as real_repo_mod
    monkeypatch.setattr(real_repo_mod, "REGISTRY", (fake_spec,))

    captured: list[dict] = []

    def _fake_run_with_watchdog(fn, spec, **kwargs):
        trial_kwargs = {
            k: v for k, v in kwargs.items()
            if k not in ("timeout_s", "fn_name")
        }
        captured.append(trial_kwargs)
        return _fake_trial_result(spec.key)

    monkeypatch.setattr(module, "run_with_watchdog", _fake_run_with_watchdog)
    monkeypatch.setattr(module, "make_engine", lambda *_a, **_kw: object())
    monkeypatch.setattr(module, "create_all", lambda *_a, **_kw: None)
    monkeypatch.setattr(module, "seed_talents_into", lambda *_a, **_kw: 0)
    monkeypatch.setattr(module, "start_run", lambda *_a, **_kw: "run-fake")
    monkeypatch.setattr(module, "complete_run", lambda *_a, **_kw: None)
    monkeypatch.setattr(module, "abort_run", lambda *_a, **_kw: None)
    monkeypatch.setattr(
        module, "prior_per_category_pass_rate", lambda *_a, **_kw: {}
    )
    monkeypatch.setattr(module, "check_budget", lambda *_a, **_kw: None)

    from liquid_org.composition import bridge as bridge_mod

    def _no_bridge(*_a, **_kw):
        raise RuntimeError(
            "default path constructed the claude-code bridge — "
            "anti-overfit-1 contract violation"
        )

    monkeypatch.setattr(bridge_mod, "build_claude_code_seams", _no_bridge)

    monkeypatch.setattr(sys, "argv", ["real_repo_dogfood", "--max-trials", "1"])

    module.main()
    capsys.readouterr()

    assert captured, "trial runner was never invoked"
    trial_kwargs = captured[0]
    for key in (
        "llm_factory", "signature_client", "matcher_client",
        "signature_cache", "judge_client",
    ):
        assert trial_kwargs.get(key) is None, (
            f"default path must pass {key}=None; got {trial_kwargs.get(key)!r}"
        )
