"""calibrate_tasks.py must not silently swallow systematic infra failures.

Review finding (2026-06-12 sweep, silent-failure dimension): a per-trial
`except Exception` caught a systematic infra failure (e.g. an expired
OAuth token → 401 on every trial), scored it as pass_rate 0.0 / "floor",
persisted it, and exited 0 — poisoning calibration_results.json with
garbage that `dogfood_calibrated.py` + `self_evolve_loop.py` then trust.

These pin the fix:
  - `_infra_class` tags typed + textual infra errors, None for app bugs.
  - N consecutive infra crashes → loud abort, exit 4, nothing persisted.
  - a task whose EVERY trial infra-crashed is NOT recorded (no signal) and
    the run exits 5 so the failure is visible.
  - a genuine application crash (non-infra) is still recorded as a real
    "floor" datapoint and the run exits 0 (legit signal, not swallowed).
"""

from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

_TRUE_REPO_ROOT = Path(__file__).resolve().parent.parent


def _module():
    if str(_TRUE_REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(_TRUE_REPO_ROOT))
    return importlib.import_module("scripts.calibrate_tasks")


def _fake_task(key: str):
    return SimpleNamespace(
        key=key,
        description=f"task {key}",
        bootstrap=lambda repo: repo.mkdir(parents=True, exist_ok=True),
    )


def _stub_engine(monkeypatch, mod):
    monkeypatch.setattr(mod, "make_engine", lambda *_a, **_k: object())
    monkeypatch.setattr(mod, "create_all", lambda *_a, **_k: None)
    monkeypatch.setattr(mod, "seed_talents_into", lambda *_a, **_k: 0)


def test_infra_class_typed_textual_and_app():
    mod = _module()
    # textual fallback (CLI / agent-sdk RuntimeError)
    assert mod._infra_class(RuntimeError("HTTP 429: rate limit exceeded")) == "infra"
    assert mod._infra_class(RuntimeError("401 Unauthorized")) == "infra"
    assert mod._infra_class(RuntimeError("origin 529 overloaded")) == "infra"
    # an ordinary application error is NOT infra
    assert mod._infra_class(ValueError("could not parse diff")) is None


def test_systematic_infra_aborts_without_persisting(monkeypatch, tmp_path):
    mod = _module()
    _stub_engine(monkeypatch, mod)
    monkeypatch.setattr(mod, "CANDIDATE_TASKS", [_fake_task("only")])

    def _always_infra(*_a, **_k):
        raise RuntimeError("HTTP 429: rate limited")

    monkeypatch.setattr(mod, "run_one_dogfood_task", _always_infra)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["calibrate_tasks", "4"])  # 4 trials → hits abort

    with pytest.raises(SystemExit) as ei:
        mod.main()
    assert ei.value.code == 4
    assert not (tmp_path / "calibration_results.json").exists(), (
        "a systematically-failed run must persist NOTHING"
    )


def test_all_infra_task_not_recorded_and_exits_nonzero(monkeypatch, tmp_path):
    mod = _module()
    _stub_engine(monkeypatch, mod)
    monkeypatch.setattr(mod, "CANDIDATE_TASKS", [_fake_task("flaky")])

    def _always_infra(*_a, **_k):
        raise RuntimeError("connection error to api")

    monkeypatch.setattr(mod, "run_one_dogfood_task", _always_infra)
    monkeypatch.chdir(tmp_path)
    # 2 trials < abort threshold (4) → no abort, but all-infra → exit 5
    monkeypatch.setattr(sys, "argv", ["calibrate_tasks", "2"])

    with pytest.raises(SystemExit) as ei:
        mod.main()
    assert ei.value.code == 5
    out = tmp_path / "calibration_results.json"
    # file may be written (empty merge) but the infra task must be ABSENT
    if out.exists():
        assert "flaky" not in json.loads(out.read_text())


def test_application_crash_is_recorded_as_floor(monkeypatch, tmp_path):
    """A non-infra crash is a real failure of the org — record it as a
    'floor' datapoint and exit 0 (must NOT be treated as swallowed infra)."""
    mod = _module()
    _stub_engine(monkeypatch, mod)
    monkeypatch.setattr(mod, "CANDIDATE_TASKS", [_fake_task("buggy")])

    def _app_crash(*_a, **_k):
        raise ValueError("proposer emitted an unparseable diff")

    monkeypatch.setattr(mod, "run_one_dogfood_task", _app_crash)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["calibrate_tasks", "2"])

    mod.main()  # returns normally, exit 0
    data = json.loads((tmp_path / "calibration_results.json").read_text())
    assert data["buggy"]["pass_rate"] == 0.0
    assert data["buggy"]["in_variance_band"] is False
