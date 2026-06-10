"""v1.5 ANTI-OVERFIT-1 — pin that
`scripts/tools/dogfood_calibrated.py --use-claude-code` threads the bridge.

The default-path test pins that NO live-model wiring is constructed when
the flag is omitted (byte-identical to the pre-v1.5 behavior). The bridge
test pins that the helper's seam dict reaches `run_multi_trial` via the
matching kwargs.

These tests run the script's `main()` in-process with monkeypatched seams
so no real LLM / subprocess / tempfile work happens.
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


def _stub_calibration(tmp_path: Path, monkeypatch) -> None:
    """Stub out the calibration_results.json read so the script doesn't
    care about the real cwd. The dogfood CLI exits 2 if the file is
    missing — point Path('calibration_results.json') at a tmp file."""
    cal = tmp_path / "calibration_results.json"
    # One in-band task so the path through tasks filtering survives.
    cal.write_text(
        '{"error-msg-preservation": {"in_variance_band": true, "pass_rate": 0.5}}'
    )
    monkeypatch.chdir(tmp_path)


def test_use_claude_code_flag_threads_bridge(monkeypatch, tmp_path, capsys):
    """When --use-claude-code is set, the bridge helper's seam dict
    must reach `run_multi_trial` via the matching kwargs."""
    module = _import_script_module("scripts.tools.dogfood_calibrated")

    _stub_calibration(tmp_path, monkeypatch)

    captured: dict = {}

    def _fake_run_multi_trial(*args, **kwargs):
        captured.update(kwargs)
        return []

    monkeypatch.setattr(module, "run_multi_trial", _fake_run_multi_trial)
    # Avoid touching the real DB.
    monkeypatch.setattr(module, "make_engine", lambda *_a, **_kw: object())
    monkeypatch.setattr(module, "create_all", lambda *_a, **_kw: None)
    monkeypatch.setattr(module, "seed_talents_into", lambda *_a, **_kw: 0)
    # cell_summary + trial_records_to_table get called on empty records;
    # the real ones cope, but stub them for stability and silence.
    monkeypatch.setattr(module, "cell_summary", lambda _r: {})
    monkeypatch.setattr(module, "trial_records_to_table", lambda _r: "")

    # Track the bridge helper: was it called, and was its dict used?
    from liquid_org.composition import bridge as bridge_mod

    bridge_calls: list[str] = []
    real_build = bridge_mod.build_claude_code_seams

    def _spy_build(model: str = "opus"):
        bridge_calls.append(model)
        return real_build(model)

    monkeypatch.setattr(bridge_mod, "build_claude_code_seams", _spy_build)
    # Force the dogfood module to re-resolve through bridge_mod (the
    # import happens inside main() — already the case in our patch).

    monkeypatch.setattr(sys, "argv", [
        "dogfood_calibrated", "1", "--use-claude-code",
    ])

    # The script's main() returns via sys.exit(0) on success, so wrap.
    module.main()
    capsys.readouterr()

    assert bridge_calls == ["opus"], (
        f"--use-claude-code must call build_claude_code_seams('opus'); "
        f"got call args {bridge_calls!r}"
    )

    # The seam kwargs must reach run_multi_trial. Each one must be NON-None
    # (the bridge produces real instances) — the default path test below
    # pins the opposite case.
    for key in (
        "llm_factory", "signature_client", "matcher_client",
        "signature_cache", "judge_client",
    ):
        assert captured.get(key) is not None, (
            f"--use-claude-code must forward {key!r} to run_multi_trial; "
            f"got {captured.get(key)!r}"
        )


def test_default_path_does_not_construct_bridge(monkeypatch, tmp_path, capsys):
    """The default path (no --use-claude-code) must be byte-identical
    to the pre-v1.5 harness: every bridge seam kwarg is None."""
    module = _import_script_module("scripts.tools.dogfood_calibrated")

    _stub_calibration(tmp_path, monkeypatch)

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

    # Forbid bridge construction on the default path.
    from liquid_org.composition import bridge as bridge_mod

    def _no_bridge(*_a, **_kw):
        raise RuntimeError(
            "default path constructed the claude-code bridge — "
            "the v1.5 anti-overfit-1 contract says the default flow "
            "is byte-identical to the pre-v1.5 harness."
        )

    monkeypatch.setattr(bridge_mod, "build_claude_code_seams", _no_bridge)

    monkeypatch.setattr(sys, "argv", ["dogfood_calibrated", "1"])

    module.main()
    capsys.readouterr()

    # Default path: every bridge kwarg should be None.
    for key in (
        "llm_factory", "signature_client", "matcher_client",
        "signature_cache", "judge_client",
    ):
        assert captured.get(key) is None, (
            f"default path must pass {key}=None; got {captured.get(key)!r}"
        )
