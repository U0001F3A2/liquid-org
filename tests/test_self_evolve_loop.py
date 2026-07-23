"""v0.9 M3.3 — AND-shaped external-dogfood quorum tests.

Pre-M3.3: `_check_external_dogfood_recency` used `MAX(created_at)`
across all classes in `_EXTERNAL_TASK_CLASSES` — an OR-shape where
one fresh class masked another's indefinite decay (Adv M3 #4 finding
#3). M3.3 enforces per-class: every class must have a row within
`_MAX_HOURS_SINCE_EXTERNAL_DOGFOOD`.

These tests pin the AND-shape contract by seeding controlled
created_at values and asserting both the ok/halt verdict and the
diagnostic message shape (per-class status; named stale entries).

v0.9 M4.1 (Adv M4 #3 finding A): real_repo_bug_fix is conditional
on REGISTRY being non-empty. The `_registry_with_specs` fixture
monkeypatches REGISTRY for tests that need the full multi-class
active set (the AND-shape behavior these tests pin).
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from liquid_org.orgs.schema import org_graphs
from liquid_org.real_repo.spec import RepoSpec
from liquid_org.store.db import create_all, make_engine
from scripts.self_evolve_loop import (
    _MAX_HOURS_SINCE_EXTERNAL_DOGFOOD,
    _PER_TASK_FAIL_CAP,
    _check_external_dogfood_recency,
    _class_has_live_catalog,
    _max_hours_for_class,
    _next_actionable_task,
    _register_failure,
)


# ---------------------------------------------------------------------------
# v1.6 skip-stuck-task loop robustness (pure helpers)
# ---------------------------------------------------------------------------


class _FakeTask:
    """Minimal stand-in for SelfModTask: a key + a predicate over repo_root."""

    def __init__(self, key, done):
        self.key = key
        self._done = done

    def predicate(self, _repo_root):
        return self._done


def test_next_actionable_skips_done_and_skipped_picks_first():
    tasks = [
        _FakeTask("a", done=True),    # already satisfied → skip
        _FakeTask("b", done=False),   # would be picked...
        _FakeTask("c", done=False),
    ]
    # b is the first incomplete, non-skipped task.
    assert _next_actionable_task(tasks, set(), repo_root=None).key == "b"
    # once b is skipped, the loop moves on to c (NOT stuck on b).
    assert _next_actionable_task(tasks, {"b"}, repo_root=None).key == "c"
    # all done-or-skipped → None (loop terminates instead of spinning).
    assert _next_actionable_task(tasks, {"b", "c"}, repo_root=None) is None


def test_register_failure_skips_after_cap():
    counts, skipped = {}, set()
    # First failures below the cap do NOT skip.
    for _ in range(_PER_TASK_FAIL_CAP - 1):
        assert _register_failure(counts, skipped, "x") is False
    assert "x" not in skipped
    # The failure that reaches the cap returns True and skips the task.
    assert _register_failure(counts, skipped, "x") is True
    assert "x" in skipped
    assert counts["x"] == _PER_TASK_FAIL_CAP


def test_stuck_task_does_not_starve_the_rest_of_the_backlog():
    """End-to-end of the skip logic: a task that keeps failing gets skipped so
    a later achievable task is still reachable (the bug this fixes: the loop
    pinned on the first failing task until the global circuit-breaker)."""
    tasks = [_FakeTask("hard", done=False), _FakeTask("easy", done=False)]
    counts, skipped = {}, set()
    # 'hard' is picked and fails up to the cap → gets skipped.
    while True:
        nxt = _next_actionable_task(tasks, skipped, repo_root=None)
        if nxt is None or nxt.key != "hard":
            break
        _register_failure(counts, skipped, nxt.key)
    # After 'hard' is exhausted, 'easy' is now the actionable task.
    assert "hard" in skipped
    assert _next_actionable_task(tasks, skipped, repo_root=None).key == "easy"


@pytest.fixture
def _registry_with_specs(monkeypatch):
    """Monkeypatch REGISTRY to non-empty so real_repo_bug_fix joins
    the active quorum set (v0.9 M4.1 made this conditional). Tests
    that pin the multi-class AND-shape behavior need to opt in via
    this fixture; tests that want the empty-registry single-class
    semantics omit it."""
    import liquid_org.real_repo.registry as registry_mod
    fake_spec = RepoSpec(
        key="fake",
        clone_url="file:///nonexistent",
        commit_sha="a" * 40,
        bug_repro_tests=("t::t",),
        allowlist=("x.py",),
        regression_subset=("t::t",),
        bug_category="off_by_one",
    )
    monkeypatch.setattr(registry_mod, "REGISTRY", (fake_spec,))
    return registry_mod.REGISTRY


def _engine_with_class_rows(class_ages_hours: dict[str, float]):
    """Seed a fresh in-memory engine with one org_graphs row per
    `class_ages_hours` entry, with `created_at = now - <hours>`."""
    engine = make_engine("sqlite:///:memory:")
    create_all(engine)
    now = datetime.now(timezone.utc)
    with engine.begin() as conn:
        for i, (cls, hours) in enumerate(class_ages_hours.items()):
            conn.execute(
                org_graphs.insert().values(
                    id=f"g-{cls}-{i}",
                    task_signature_v2={},
                    runtime_config={"runtime": "langgraph", "topology": "linear"},
                    raw_outcome={
                        "task_class": cls,
                        "axes": {"composite": 1.0},
                    },
                    created_at=now - timedelta(hours=hours),
                )
            )
    return engine


def test_empty_db_returns_warn_only_pass():
    """v0.9 M3.3 bootstrap concession: a fresh DB with zero external
    rows in EVERY class returns (True, warn-only). Anti-overfit
    invariant becomes enforceable only after the first row lands —
    until then, the loop can run self-evolution to bootstrap itself.
    """
    engine = make_engine("sqlite:///:memory:")
    create_all(engine)
    ok, msg = _check_external_dogfood_recency(engine)
    assert ok is True
    assert "no external history" in msg
    assert "warn-only" in msg


def test_both_classes_fresh_returns_ok(_registry_with_specs):
    """Happy path: every class in the active quorum set has a row
    within the recency window."""
    engine = _engine_with_class_rows({
        "code_refactor": 1.0,         # 1h ago
        "real_repo_bug_fix": 2.0,     # 2h ago
    })
    ok, msg = _check_external_dogfood_recency(engine)
    assert ok is True
    assert "ok" in msg
    # Per-class status in the diagnostic — both classes named.
    assert "code_refactor" in msg
    assert "real_repo_bug_fix" in msg


def test_one_class_fresh_one_stale_returns_halt(_registry_with_specs):
    """v0.9 M3.3 AND-shape: when ONE class is stale while another is
    fresh, the loop halts. Pre-M3.3 OR-shape would have ok=True
    here (latest of the two is fresh) — proving the regression.

    v0.9 M5.1: per-class budget (real_repo_bug_fix=72h). Test uses
    the actual real_repo budget + 10h so the stale assertion is
    correct for the new budget shape, not the legacy 24h global.
    """
    real_repo_budget = _max_hours_for_class("real_repo_bug_fix")
    engine = _engine_with_class_rows({
        "code_refactor": 1.0,
        "real_repo_bug_fix": real_repo_budget + 10.0,
    })
    ok, msg = _check_external_dogfood_recency(engine)
    assert ok is False
    assert "AND-shaped quorum failed" in msg
    # The stale class is named in the "stale or missing" list.
    assert "real_repo_bug_fix" in msg
    assert "override: --allow-stale-external" in msg


def test_one_class_missing_other_fresh_returns_halt(_registry_with_specs):
    """One class has NO rows ever, another is fresh. The missing
    class must trip the AND-shape (a class that never ran is
    indistinguishable from one that ran 100 days ago — both fail
    the invariant). The `_registry_with_specs` fixture ensures
    real_repo_bug_fix is in the active set (v0.9 M4.1)."""
    engine = _engine_with_class_rows({
        "code_refactor": 1.0,
        # real_repo_bug_fix entirely absent
    })
    ok, msg = _check_external_dogfood_recency(engine)
    assert ok is False
    assert "AND-shaped quorum failed" in msg
    assert "real_repo_bug_fix" in msg
    assert "no rows yet" in msg


# ---------------------------------------------------------------------------
# v0.9 M4.1 — bootstrap deadlock fix (Adv M4 #3 finding A)
# ---------------------------------------------------------------------------


def test_registry_empty_excludes_real_repo_class_from_quorum(monkeypatch):
    """v0.9 M4.1 (Adv M4 #3 A): when REGISTRY is empty, `real_repo_bug_fix`
    is NOT part of the quorum — otherwise the moment code_refactor
    produces a row the AND-quorum hard-fails forever (M5 has no spec
    to dispatch, so the class can never satisfy the quorum on its own).

    Setup: REGISTRY=() (the v0.9 M4 ship default) + 1 fresh code_refactor
    row + zero real_repo_bug_fix rows. Pre-M4.1 this returned ok=False
    (real_repo class halts the loop). Post-M4.1: ok=True because the
    real_repo class is gated out of the active set when the registry
    has nothing to dispatch.
    """
    # Ensure REGISTRY is empty (it is in v0.9 M4 by default; pin for safety).
    import liquid_org.real_repo.registry as registry_mod
    monkeypatch.setattr(registry_mod, "REGISTRY", ())

    engine = _engine_with_class_rows({"code_refactor": 1.0})
    ok, msg = _check_external_dogfood_recency(engine)
    assert ok is True, (
        f"REGISTRY=() + fresh code_refactor row must pass the AND-quorum "
        f"(real_repo_bug_fix is gated out until REGISTRY has specs). "
        f"Got: {msg}"
    )
    # real_repo_bug_fix should NOT appear in the message (the class isn't
    # active when REGISTRY is empty).
    assert "real_repo_bug_fix" not in msg


def test_registry_non_empty_includes_real_repo_class_in_quorum(monkeypatch):
    """v0.9 M4.1 companion test: once REGISTRY has specs, real_repo_bug_fix
    rejoins the quorum. This is the regression-pin against M4.1 over-
    correcting and PERMANENTLY excluding real_repo from the invariant."""
    import liquid_org.real_repo.registry as registry_mod
    from liquid_org.real_repo.spec import RepoSpec

    fake_spec = RepoSpec(
        key="fake",
        clone_url="file:///nonexistent",
        commit_sha="a" * 40,
        bug_repro_tests=("t::t",),
        allowlist=("x.py",),
        regression_subset=("t::t",),
        bug_category="off_by_one",
    )
    monkeypatch.setattr(registry_mod, "REGISTRY", (fake_spec,))

    engine = _engine_with_class_rows({"code_refactor": 1.0})
    ok, msg = _check_external_dogfood_recency(engine)
    # real_repo_bug_fix is now in the active set; has no rows → halt.
    assert ok is False
    assert "real_repo_bug_fix" in msg


# ---------------------------------------------------------------------------
# v0.9 M5.1 — per-class recency budget (Adv M5 #3 finding A)
# ---------------------------------------------------------------------------


def test_real_repo_budget_is_larger_than_code_refactor():
    """v0.9 M5.1: real_repo trials take 10-30 min each; code_refactor
    toys take <1s. The per-class budget must reflect this asymmetry,
    otherwise an overnight self_evolve run while real_repo trials
    are queued behind an infra failure will hit the AND-quorum HALT
    at 24h and the operator's only escape is --allow-stale-external
    (which is the exact failure mode the quorum was built to prevent).
    """
    assert _max_hours_for_class("real_repo_bug_fix") > _max_hours_for_class(
        "code_refactor"
    )


def test_unknown_task_class_falls_back_to_global_budget():
    """Backward-compat: a class not in _MAX_HOURS_PER_CLASS uses the
    legacy global cap so new external classes can ship without
    touching the quorum code path."""
    assert _max_hours_for_class("entirely_new_class") == _MAX_HOURS_SINCE_EXTERNAL_DOGFOOD


# ---------------------------------------------------------------------------
# v0.9 M5.2 — symmetric quorum / per-class live-catalog check
# (Adv M5 #4 finding #1)
# ---------------------------------------------------------------------------


def test_unknown_task_class_defaults_to_active():
    """v0.9 M5.2 backward-compat: new external task classes get
    active-by-default behavior — they don't need to wire up a
    catalog check to participate in the quorum."""
    assert _class_has_live_catalog("entirely_new_class") is True


def test_real_repo_class_inactive_when_registry_empty(monkeypatch):
    """v0.9 M5.2 (formerly M4.1 contract, lifted into the symmetric
    framework): real_repo_bug_fix joins the active set only when
    REGISTRY has specs to dispatch."""
    import liquid_org.real_repo.registry as registry_mod
    monkeypatch.setattr(registry_mod, "REGISTRY", ())
    assert _class_has_live_catalog("real_repo_bug_fix") is False


def test_real_repo_class_active_when_registry_non_empty(monkeypatch):
    """Companion: with even one spec, real_repo_bug_fix joins."""
    import liquid_org.real_repo.registry as registry_mod
    from liquid_org.real_repo.spec import RepoSpec

    fake_spec = RepoSpec(
        key="fake",
        clone_url="file:///x",
        commit_sha="a" * 40,
        bug_repro_tests=("t::t",),
        allowlist=("x.py",),
        regression_subset=("t::t",),
        bug_category="off_by_one",
    )
    monkeypatch.setattr(registry_mod, "REGISTRY", (fake_spec,))
    assert _class_has_live_catalog("real_repo_bug_fix") is True


def test_code_refactor_class_inactive_when_calibration_empty(monkeypatch, tmp_path):
    """v0.9 M5.2 (Adv M5 #4 finding #1): if calibration_results.json
    has ZERO in_variance_band tasks, code_refactor has no live
    catalog → drops from the active set. Pre-M5.2 it was hardcoded
    ALWAYS, which created the asymmetric trap door."""
    import json
    # Write a calibration file with no in-band tasks.
    cal = tmp_path / "calibration_results.json"
    cal.write_text(json.dumps({
        "easy_task": {"in_variance_band": False, "pass_rate": 0.95},
        "hard_task": {"in_variance_band": False, "pass_rate": 0.05},
    }))
    monkeypatch.chdir(tmp_path)
    assert _class_has_live_catalog("code_refactor") is False


def test_code_refactor_class_active_when_calibration_has_in_band(monkeypatch, tmp_path):
    """Companion: code_refactor stays active when calibration has at
    least one task in the variance band."""
    import json
    cal = tmp_path / "calibration_results.json"
    cal.write_text(json.dumps({
        "in_band_task": {"in_variance_band": True, "pass_rate": 0.5},
        "easy_task": {"in_variance_band": False, "pass_rate": 0.95},
    }))
    monkeypatch.chdir(tmp_path)
    assert _class_has_live_catalog("code_refactor") is True


def test_code_refactor_active_by_default_when_no_calibration_file(monkeypatch, tmp_path):
    """v0.9 M5.2: missing calibration_results.json means
    pre-calibration loop (the v0.8 default) — keep code_refactor
    active so existing operator workflows don't break."""
    monkeypatch.chdir(tmp_path)  # no calibration_results.json here
    assert _class_has_live_catalog("code_refactor") is True


# ---------------------------------------------------------------------------
# v0.9 M6.2 — heartbeat path + per-class --allow-stale-class
# (Adv M6 #3 finding #3, Adv M6 #4 finding #4)
# ---------------------------------------------------------------------------


def test_heartbeat_keeps_quorum_alive_when_breaker_aborted(_registry_with_specs):
    """v0.9 M6.2 (Adv M6 #3 #3): when M6's circuit-breaker aborts a
    real_repo run, NO org_graphs row gets written for that period.
    Pre-M6.2 the AND-quorum then halted indefinitely on "real_repo
    = no rows yet" until --allow-stale-external silenced ALL classes.

    The fix: the `runs` table heartbeat path. An aborted run with
    zero successful trials STILL writes a runs.ended_at — and the
    quorum reads that as "you tried within the window," keeping
    real_repo active without requiring a graph row."""
    from datetime import datetime, timedelta, timezone

    from liquid_org.feedback.runs import abort_run, start_run

    engine = _engine_with_class_rows({"code_refactor": 1.0})
    # Simulate: breaker aborted a real_repo run 2h ago, zero graph rows.
    now = datetime.now(timezone.utc)
    run_id = start_run(engine, source_script="real_repo_dogfood")
    abort_run(
        engine, run_id,
        abort_reason="circuit-breaker: bootstrap fail",
        abort_class="bootstrap",
        trials_attempted=3, trials_succeeded=0,
        now=now - timedelta(hours=2),
    )
    ok, msg = _check_external_dogfood_recency(engine)
    assert ok is True, (
        f"M6.2 heartbeat should keep real_repo_bug_fix active even "
        f"with zero graph rows when there's a recent run record. "
        f"Got: {msg}"
    )
    assert "heartbeat" in msg.lower() or "real_repo_bug_fix" in msg


def test_per_class_allow_stale_exempts_specific_class(_registry_with_specs):
    """v0.9 M6.2 (Adv M6 #4 #4): `exempt_classes` lets the operator
    silence ONE stale class (e.g. real_repo_bug_fix when real-repo
    bootstrap is broken) without silencing ALL classes via the
    nuclear --allow-stale-external."""
    engine = _engine_with_class_rows({
        "code_refactor": 1.0,
        # real_repo absent → would normally halt
    })
    # With no exemption, real_repo's missing-row trips the halt.
    ok, _ = _check_external_dogfood_recency(engine)
    assert ok is False
    # Per-class exemption: real_repo is silently skipped; code_refactor
    # alone keeps the quorum happy.
    ok, msg = _check_external_dogfood_recency(
        engine, exempt_classes=frozenset({"real_repo_bug_fix"}),
    )
    assert ok is True, f"per-class exempt should pass; got: {msg}"
    # real_repo_bug_fix shouldn't appear in the per-class status now.
    assert "real_repo_bug_fix" not in msg


def test_real_repo_within_budget_passes_quorum(_registry_with_specs):
    """v0.9 M5.1 regression-pin: a real_repo row at 30h (which would
    HAVE been stale under the legacy 24h cap) now passes because
    the per-class budget for real_repo_bug_fix is 72h. Without
    this, the most common operator scenario (overnight self_evolve
    with a real-repo trial that ran during the day) would always
    halt."""
    engine = _engine_with_class_rows({
        "code_refactor": 1.0,
        "real_repo_bug_fix": 30.0,  # > legacy 24h cap, < M5.1 72h budget
    })
    ok, msg = _check_external_dogfood_recency(engine)
    assert ok is True, (
        f"M5.1 per-class budget should accept real_repo at 30h "
        f"(budget=72h). Got: {msg}"
    )


def test_both_classes_stale_returns_halt_with_both_named(_registry_with_specs):
    """When all classes are stale, the diagnostic lists every one
    so the operator knows exactly which dogfood scripts to run.

    v0.9 M5.1: ages set above each class's own per-class budget."""
    engine = _engine_with_class_rows({
        "code_refactor": _max_hours_for_class("code_refactor") + 5.0,
        "real_repo_bug_fix": _max_hours_for_class("real_repo_bug_fix") + 8.0,
    })
    ok, msg = _check_external_dogfood_recency(engine)
    assert ok is False
    assert "code_refactor" in msg
    assert "real_repo_bug_fix" in msg
    # Both should appear in the stale-or-missing list, not just the
    # per-class status line.
    assert msg.count("code_refactor") >= 2  # in stale list AND per-class status
    assert msg.count("real_repo_bug_fix") >= 2
