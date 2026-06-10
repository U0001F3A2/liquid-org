"""Pin that `scripts/tools/run_multi_trial.py --agent-sdk` threads the
PRODUCTION agent-sdk bridge — and that it stays mutually exclusive with
the DEPRECATED --use-claude-code path.

Mirrors test_run_multi_trial_cli.py: invoke main() in-process with a
monkeypatched `run_multi_trial` to capture the kwargs and assert the seam
set propagates. Fully offline — no live model/API call: build_agent_sdk_seams
is lazy-import-safe (it never imports claude_agent_sdk at construction), and
the AgentSdkCaller seams are never exercised because run_multi_trial is faked.
"""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

import pytest


_TRUE_REPO_ROOT = Path(__file__).resolve().parent.parent


def _import_script_module(dotted: str):
    if str(_TRUE_REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(_TRUE_REPO_ROOT))
    return importlib.import_module(dotted)


def _patch_runner_stubs(module, monkeypatch, captured: dict) -> None:
    """Replace the runner + reporting helpers so main() stays offline."""

    def _fake_run_multi_trial(*args, **kwargs):
        captured.update(kwargs)
        return []

    monkeypatch.setattr(module, "run_multi_trial", _fake_run_multi_trial)
    monkeypatch.setattr(module, "make_engine", lambda *_a, **_kw: object())
    monkeypatch.setattr(module, "create_all", lambda *_a, **_kw: None)
    monkeypatch.setattr(module, "seed_talents_into", lambda *_a, **_kw: 0)
    monkeypatch.setattr(module, "cell_summary", lambda _r: {})
    monkeypatch.setattr(module, "trial_records_to_table", lambda _r: "")


def test_agent_sdk_flag_threads_bridge(monkeypatch, capsys):
    """--agent-sdk: build_agent_sdk_seams('opus') is called and every seam
    is forwarded to run_multi_trial."""
    module = _import_script_module("scripts.tools.run_multi_trial")

    captured: dict = {}
    _patch_runner_stubs(module, monkeypatch, captured)

    from liquid_org.composition import bridge as bridge_mod

    bridge_calls: list[str] = []
    real_build = bridge_mod.build_agent_sdk_seams

    def _spy_build(model: str = "opus", **kwargs):
        bridge_calls.append(model)
        return real_build(model, **kwargs)

    monkeypatch.setattr(bridge_mod, "build_agent_sdk_seams", _spy_build)
    # Guard: the agent-sdk path must NOT fall back to the claude-cli bridge.
    monkeypatch.setattr(
        bridge_mod,
        "build_claude_code_seams",
        lambda *_a, **_kw: pytest.fail(
            "--agent-sdk must not build the claude-code bridge"
        ),
    )

    monkeypatch.setattr(sys, "argv", ["run_multi_trial", "1", "--agent-sdk"])

    module.main()
    capsys.readouterr()

    assert bridge_calls == ["opus"], (
        f"--agent-sdk must call build_agent_sdk_seams('opus'); "
        f"got {bridge_calls!r}"
    )
    # All five seams from the agent-sdk bridge must reach the runner.
    for key in (
        "llm_factory", "signature_client", "matcher_client",
        "signature_cache", "judge_client",
    ):
        assert captured.get(key) is not None, (
            f"--agent-sdk must forward {key!r}; got {captured.get(key)!r}"
        )

    # The llm_factory threaded through is the agent-sdk one: invoking it on a
    # minimal talent yields an AgentSdkCaller (no live call — construction only).
    from liquid_org.composition.llm import AgentSdkCaller

    caller = captured["llm_factory"]({"persona_prompt": "you are a tester"})
    assert isinstance(caller, AgentSdkCaller), (
        f"llm_factory must produce an AgentSdkCaller; got {type(caller)!r}"
    )


def test_agent_sdk_and_use_claude_code_are_mutually_exclusive(monkeypatch):
    """Passing BOTH transport flags is rejected by the parser (SystemExit)."""
    module = _import_script_module("scripts.tools.run_multi_trial")

    captured: dict = {}
    _patch_runner_stubs(module, monkeypatch, captured)

    monkeypatch.setattr(sys, "argv", [
        "run_multi_trial", "1", "--agent-sdk", "--use-claude-code",
    ])

    with pytest.raises(SystemExit):
        module.main()

    # The runner must never have been reached.
    assert captured == {}, (
        "main() must abort before run_multi_trial when both transport "
        f"flags are passed; got captured kwargs {captured!r}"
    )


def test_default_path_does_not_construct_agent_sdk_bridge(monkeypatch, capsys):
    """Default path (no transport flag): all bridge kwargs are None and
    neither bridge builder is called."""
    module = _import_script_module("scripts.tools.run_multi_trial")

    captured: dict = {}
    _patch_runner_stubs(module, monkeypatch, captured)

    from liquid_org.composition import bridge as bridge_mod

    def _no_agent_sdk(*_a, **_kw):
        raise RuntimeError(
            "default path constructed the agent-sdk bridge — "
            "the no-flag default must stay byte-identical to today"
        )

    def _no_claude_code(*_a, **_kw):
        raise RuntimeError(
            "default path constructed the claude-code bridge"
        )

    monkeypatch.setattr(bridge_mod, "build_agent_sdk_seams", _no_agent_sdk)
    monkeypatch.setattr(bridge_mod, "build_claude_code_seams", _no_claude_code)

    monkeypatch.setattr(sys, "argv", ["run_multi_trial", "1"])

    module.main()
    capsys.readouterr()

    for key in (
        "llm_factory", "signature_client", "matcher_client",
        "signature_cache", "judge_client",
    ):
        assert captured.get(key) is None, (
            f"default path must pass {key}=None; got {captured.get(key)!r}"
        )
