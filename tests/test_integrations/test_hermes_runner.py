"""Offline tests for the hermes skill-toggle runner — verify the config
toggle/restore + opt-in guard WITHOUT spawning the real agent (fake _runner)."""
from __future__ import annotations

from pathlib import Path

import pytest

from liquid_org.integrations.hermes_runner import (
    make_pair_runner,
    run_hermes_with_skill,
)

ORIGINAL_CFG = "model: gpt-5.5\nskills:\n  external_dirs:\n    - /some/dir\n"


def _home(tmp_path: Path) -> Path:
    (tmp_path / "config.yaml").write_text(ORIGINAL_CFG, encoding="utf-8")
    return tmp_path


def test_opt_in_required(tmp_path, monkeypatch):
    monkeypatch.delenv("LIQUID_BENCHMARK_ALLOW_HERMES", raising=False)
    with pytest.raises(RuntimeError, match="opt in"):
        run_hermes_with_skill("t", disable=["x"], hermes_home=_home(tmp_path))


def test_toggle_applied_then_restored(tmp_path, monkeypatch):
    monkeypatch.setenv("LIQUID_BENCHMARK_ALLOW_HERMES", "1")
    home = _home(tmp_path)
    cfg_path = home / "config.yaml"
    seen = {}

    def fake_runner(argv, **kw):
        import yaml

        # Capture the config + argv + HERMES_HOME AS SEEN during the run.
        seen["cfg"] = yaml.safe_load(cfg_path.read_text())
        seen["argv"] = argv
        seen["home"] = kw["env"]["HERMES_HOME"]

        class P:
            stdout = "FINAL"

        return P()

    out = run_hermes_with_skill(
        "do the task", disable=["github-code-review"], hermes_home=home,
        hermes_bin=Path("/fake/hermes"), _runner=fake_runner,
    )
    assert out == "FINAL"
    # During the run the target skill was disabled and external_dirs preserved.
    assert seen["cfg"]["skills"]["disabled"] == ["github-code-review"]
    assert seen["cfg"]["skills"]["external_dirs"] == ["/some/dir"]
    assert seen["argv"] == ["/fake/hermes", "-z", "do the task"]
    assert seen["home"] == str(home)
    # After the run the original config is restored BYTE-FOR-BYTE.
    assert cfg_path.read_text(encoding="utf-8") == ORIGINAL_CFG


def test_restored_even_on_error(tmp_path, monkeypatch):
    monkeypatch.setenv("LIQUID_BENCHMARK_ALLOW_HERMES", "1")
    home = _home(tmp_path)
    cfg_path = home / "config.yaml"

    def boom(argv, **kw):
        raise RuntimeError("subprocess blew up")

    with pytest.raises(RuntimeError, match="blew up"):
        run_hermes_with_skill("t", disable=["x"], hermes_home=home,
                              hermes_bin=Path("/fake/h"), _runner=boom)
    assert cfg_path.read_text(encoding="utf-8") == ORIGINAL_CFG  # restored


def test_pair_runner_present_vs_absent(tmp_path, monkeypatch):
    monkeypatch.setenv("LIQUID_BENCHMARK_ALLOW_HERMES", "1")
    home = _home(tmp_path)
    cfg_path = home / "config.yaml"
    disabled_seen = []

    def fake_runner(argv, **kw):
        import yaml

        disabled_seen.append(yaml.safe_load(cfg_path.read_text())["skills"].get("disabled", []))

        class P:
            stdout = "ok"

        return P()

    pair = make_pair_runner("github-code-review", hermes_home=home,
                            hermes_bin=Path("/fake/h"), _runner=fake_runner)
    pair("task", "github-code-review")  # PRESENT arm
    pair("task", None)                  # ABSENT arm
    assert disabled_seen[0] == []                       # present: nothing disabled
    assert disabled_seen[1] == ["github-code-review"]   # absent: target disabled
