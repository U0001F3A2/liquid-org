"""v1.5 ANTI-OVERFIT-1 — pin that
`scripts/tools/run_multi_trial.py --use-claude-code` threads the bridge.

Mirrors test_dogfood_calibrated_cli.py: invoke main() in-process with
monkeypatched `run_multi_trial` to capture the kwargs and assert the
seam set propagates.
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


def test_use_claude_code_flag_threads_bridge(monkeypatch, capsys):
    """--use-claude-code: every seam must be forwarded to run_multi_trial."""
    module = _import_script_module("scripts.tools.run_multi_trial")

    captured: dict = {}

    def _fake_run_multi_trial(*args, **kwargs):
        captured.update(kwargs)
        return []

    monkeypatch.setattr(module, "run_multi_trial", _fake_run_multi_trial)
    monkeypatch.setattr(module, "make_engine", lambda *_a, **_kw: object())
    monkeypatch.setattr(module, "create_all", lambda *_a, **_kw: None)
    monkeypatch.setattr(module, "seed_talents_into", lambda *_a, **_kw: 0)
    monkeypatch.setattr(module, "cell_summary", lambda _r: {})
    monkeypatch.setattr(module, "trial_records_to_table", lambda _r: "")

    from liquid_org.composition import bridge as bridge_mod

    bridge_calls: list[str] = []
    real_build = bridge_mod.build_claude_code_seams

    def _spy_build(model: str = "opus"):
        bridge_calls.append(model)
        return real_build(model)

    monkeypatch.setattr(bridge_mod, "build_claude_code_seams", _spy_build)

    monkeypatch.setattr(sys, "argv", [
        "run_multi_trial", "1", "--use-claude-code",
    ])

    module.main()
    capsys.readouterr()

    assert bridge_calls == ["opus"], (
        f"--use-claude-code must call build_claude_code_seams('opus'); "
        f"got {bridge_calls!r}"
    )
    # run_multi_trial in this CLI's call chain does NOT exercise the judge
    # (no judge_enabled flag wired through), but the seam dict is built and
    # the four composition seams plus judge_client must reach the runner.
    for key in (
        "llm_factory", "signature_client", "matcher_client",
        "signature_cache", "judge_client",
    ):
        assert captured.get(key) is not None, (
            f"--use-claude-code must forward {key!r}; got {captured.get(key)!r}"
        )


def test_default_path_does_not_construct_bridge(monkeypatch, capsys):
    """Default path (no flag): all bridge kwargs are None; the helper
    must not be called."""
    module = _import_script_module("scripts.tools.run_multi_trial")

    captured: dict = {}

    def _fake_run_multi_trial(*args, **kwargs):
        captured.update(kwargs)
        return []

    monkeypatch.setattr(module, "run_multi_trial", _fake_run_multi_trial)
    monkeypatch.setattr(module, "make_engine", lambda *_a, **_kw: object())
    monkeypatch.setattr(module, "create_all", lambda *_a, **_kw: None)
    monkeypatch.setattr(module, "seed_talents_into", lambda *_a, **_kw: 0)
    monkeypatch.setattr(module, "cell_summary", lambda _r: {})
    monkeypatch.setattr(module, "trial_records_to_table", lambda _r: "")

    from liquid_org.composition import bridge as bridge_mod

    def _no_bridge(*_a, **_kw):
        raise RuntimeError(
            "default path constructed the claude-code bridge — "
            "anti-overfit-1 contract violation"
        )

    monkeypatch.setattr(bridge_mod, "build_claude_code_seams", _no_bridge)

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
