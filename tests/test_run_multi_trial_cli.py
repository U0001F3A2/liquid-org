"""v1.5 ANTI-OVERFIT-1 — pin `scripts/tools/run_multi_trial.py` behavior.

Mirrors test_dogfood_calibrated_cli.py: invoke main() in-process with
monkeypatched `run_multi_trial` to capture the kwargs and assert the
seam set propagates.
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


def test_lift_blocks_print_significance(monkeypatch, capsys):
    """2026-06-12 sweep (practitioner-pain P0): every printed lift claim
    must carry Wilcoxon + bootstrap CI + MDE, on BOTH the binary and the
    fine-grained axis, so '+0.000' is distinguishable from 'no power'."""
    module = _import_script_module("scripts.tools.run_multi_trial")

    def _cell(comp: float, fine: float) -> dict:
        return {
            "mean_raw_composite": comp,
            "stddev_raw_composite": 0.0,
            "apply_rate": "1/1",
            "mean_fine_grained": fine,
        }

    fake_summary = {
        "task-a": {"on": _cell(1.0, 0.9), "off": _cell(0.8, 0.7)},
        "task-b": {"on": _cell(0.6, 0.5), "off": _cell(0.7, 0.6)},
    }

    monkeypatch.setattr(module, "run_multi_trial", lambda *_a, **_kw: [])
    monkeypatch.setattr(module, "make_engine", lambda *_a, **_kw: object())
    monkeypatch.setattr(module, "create_all", lambda *_a, **_kw: None)
    monkeypatch.setattr(module, "seed_talents_into", lambda *_a, **_kw: 0)
    monkeypatch.setattr(module, "cell_summary", lambda _r: fake_summary)
    monkeypatch.setattr(module, "trial_records_to_table", lambda _r: "")

    monkeypatch.setattr(sys, "argv", ["run_multi_trial", "1"])

    module.main()
    out = capsys.readouterr().out

    assert "significance (binary composite)" in out
    assert "significance (fine-grained)" in out
    assert out.count("paired Wilcoxon") == 2
    assert out.count("90% bootstrap CI on mean lift") == 2
    assert out.count("min detectable effect") == 2


def test_lift_significance_skips_below_two_pairs(monkeypatch, capsys):
    """<2 paired tasks: the report must say significance was SKIPPED
    rather than silently printing bare deltas."""
    module = _import_script_module("scripts.tools.run_multi_trial")

    monkeypatch.setattr(module, "run_multi_trial", lambda *_a, **_kw: [])
    monkeypatch.setattr(module, "make_engine", lambda *_a, **_kw: object())
    monkeypatch.setattr(module, "create_all", lambda *_a, **_kw: None)
    monkeypatch.setattr(module, "seed_talents_into", lambda *_a, **_kw: 0)
    monkeypatch.setattr(module, "cell_summary", lambda _r: {})
    monkeypatch.setattr(module, "trial_records_to_table", lambda _r: "")

    monkeypatch.setattr(sys, "argv", ["run_multi_trial", "1"])

    module.main()
    out = capsys.readouterr().out

    assert "significance skipped for binary composite: <2 paired tasks" in out
    assert "significance skipped for fine-grained: <2 paired tasks" in out


def test_binary_lift_filters_one_sided_tasks(monkeypatch, capsys):
    """A task with only ON (or only OFF) must be reported as no-signal and
    NOT contribute a fabricated 0.0 pair to the significance test — the
    helper's contract requires the caller to filter missing pairs."""
    module = _import_script_module("scripts.tools.run_multi_trial")

    def _cell(comp):
        return {"mean_raw_composite": comp, "stddev_raw_composite": 0.0,
                "apply_rate": "1/1", "mean_fine_grained": comp}

    fake_summary = {
        "task-a": {"on": _cell(1.0), "off": _cell(0.8)},
        "task-b": {"on": _cell(0.5)},               # one-sided → no pair
        "task-c": {"on": _cell(0.9), "off": _cell(0.7)},
    }
    monkeypatch.setattr(module, "run_multi_trial", lambda *_a, **_kw: [])
    monkeypatch.setattr(module, "make_engine", lambda *_a, **_kw: object())
    monkeypatch.setattr(module, "create_all", lambda *_a, **_kw: None)
    monkeypatch.setattr(module, "seed_talents_into", lambda *_a, **_kw: 0)
    monkeypatch.setattr(module, "cell_summary", lambda _r: fake_summary)
    monkeypatch.setattr(module, "trial_records_to_table", lambda _r: "")
    monkeypatch.setattr(sys, "argv", ["run_multi_trial", "1"])

    module.main()
    out = capsys.readouterr().out

    # the one-sided task is flagged as no-signal, not scored as a +0.5 lift
    assert "(no signal)" in out
    # significance ran on exactly the 2 real pairs (a, c); a fabricated
    # task-b pair would make this N=3.
    binary_section = out.split("=== retrieval lift (ON")[1]
    assert "significance (binary composite)" in binary_section
    assert "min detectable effect at N=2" in binary_section


# ---------------------------------------------------------------------------
# v0.9.3 — flag-parity with dogfood_calibrated.py (--only / --version /
# --no-significance / --repos-dir). Same in-process main() harness.
# ---------------------------------------------------------------------------


def _patch_run_deps(monkeypatch, module, *, summary, run=None):
    """Monkeypatch the heavy deps so main() runs without a real LLM/engine."""
    monkeypatch.setattr(module, "run_multi_trial", run or (lambda *_a, **_kw: []))
    monkeypatch.setattr(module, "make_engine", lambda *_a, **_kw: object())
    monkeypatch.setattr(module, "create_all", lambda *_a, **_kw: None)
    monkeypatch.setattr(module, "seed_talents_into", lambda *_a, **_kw: 0)
    monkeypatch.setattr(module, "cell_summary", lambda _r: summary)
    monkeypatch.setattr(module, "trial_records_to_table", lambda _r: "")


def test_only_flag_filters_tasks_to_single_key(monkeypatch):
    """--only KEY restricts the run to the one matching task (parity with
    dogfood_calibrated.py)."""
    module = _import_script_module("scripts.tools.run_multi_trial")
    captured: dict = {}

    def _capture(tasks, *_a, **_kw):
        captured["tasks"] = tasks
        return []

    _patch_run_deps(monkeypatch, module, summary={}, run=_capture)
    monkeypatch.setattr(sys, "argv", ["run_multi_trial", "1", "--only", "spaces"])

    module.main()
    assert [t.key for t in captured["tasks"]] == ["spaces"]


def test_only_flag_unknown_key_exits_2(monkeypatch, capsys):
    """An --only key with no matching task exits 2 and lists the available
    keys on stderr — not a silent empty run."""
    module = _import_script_module("scripts.tools.run_multi_trial")
    _patch_run_deps(monkeypatch, module, summary={})
    monkeypatch.setattr(sys, "argv", ["run_multi_trial", "1", "--only", "nope"])

    with pytest.raises(SystemExit) as exc:
        module.main()
    assert exc.value.code == 2
    assert "no task with key 'nope'" in capsys.readouterr().err


def test_version_flag_prints_and_exits_zero(monkeypatch, capsys):
    """--version prints the prog + version and exits 0 without running."""
    module = _import_script_module("scripts.tools.run_multi_trial")
    monkeypatch.setattr(sys, "argv", ["run_multi_trial", "--version"])

    with pytest.raises(SystemExit) as exc:
        module.main()
    assert exc.value.code == 0
    # prog is basename(sys.argv[0]); here that is "run_multi_trial" (no .py).
    captured = capsys.readouterr()
    combined = captured.out + captured.err
    assert "run_multi_trial" in combined
    assert "0.1.0" in combined


def test_no_significance_flag_suppresses_significance(monkeypatch, capsys):
    """--no-significance drops BOTH significance blocks but keeps the lift
    section + per-task deltas printing."""
    module = _import_script_module("scripts.tools.run_multi_trial")

    def _cell(comp, fine):
        return {
            "mean_raw_composite": comp,
            "stddev_raw_composite": 0.0,
            "apply_rate": "1/1",
            "mean_fine_grained": fine,
        }

    summary = {
        "task-a": {"on": _cell(1.0, 0.9), "off": _cell(0.8, 0.7)},
        "task-b": {"on": _cell(0.6, 0.5), "off": _cell(0.7, 0.6)},
    }
    _patch_run_deps(monkeypatch, module, summary=summary)
    monkeypatch.setattr(sys, "argv", ["run_multi_trial", "1", "--no-significance"])

    module.main()
    out = capsys.readouterr().out
    assert "paired Wilcoxon" not in out          # suppressed
    assert "retrieval lift" in out               # lift section still prints


def test_repos_dir_flag_persists_directory(monkeypatch, tmp_path):
    """--repos-dir PATH passes that dir to run_multi_trial and does NOT
    delete it (so failed trials can be inspected)."""
    module = _import_script_module("scripts.tools.run_multi_trial")
    captured: dict = {}

    def _capture(_tasks, *_a, **_kw):
        captured["repos_dir"] = _kw.get("repos_dir")
        return []

    _patch_run_deps(monkeypatch, module, summary={}, run=_capture)
    rd = tmp_path / "persisted_repos"
    monkeypatch.setattr(
        sys, "argv", ["run_multi_trial", "1", "--repos-dir", str(rd)]
    )

    module.main()
    assert captured["repos_dir"] == rd
    assert rd.is_dir()  # created and not auto-deleted
