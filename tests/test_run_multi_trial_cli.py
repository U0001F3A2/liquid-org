"""v1.5 ANTI-OVERFIT-1 — pin `scripts/tools/run_multi_trial.py` behavior.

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

    monkeypatch.setattr(
        sys,
        "argv",
        ["run_multi_trial", "1", "--warmup-corpus-id", "warm-test"],
    )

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

    monkeypatch.setattr(
        sys,
        "argv",
        ["run_multi_trial", "1", "--warmup-corpus-id", "warm-test"],
    )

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
    monkeypatch.setattr(
        sys,
        "argv",
        ["run_multi_trial", "1", "--warmup-corpus-id", "warm-test"],
    )

    module.main()
    out = capsys.readouterr().out

    # the one-sided task is flagged as no-signal, not scored as a +0.5 lift
    assert "(no signal)" in out
    # significance ran on exactly the 2 real pairs (a, c); a fabricated
    # task-b pair would make this N=3.
    binary_section = out.split("=== retrieval lift (ON")[1]
    assert "significance (binary composite)" in binary_section
    assert "min detectable effect at N=2" in binary_section
