"""v0.9 M6.2 — runs table CRUD + heartbeat lookup tests."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import sqlalchemy as sa

from liquid_org.feedback.runs import (
    abort_run,
    complete_run,
    completed_run_ids,
    latest_attempt_per_class,
    start_run,
)
from liquid_org.orgs.schema import runs
from liquid_org.store.db import create_all, make_engine


def _engine():
    eng = make_engine("sqlite:///:memory:")
    create_all(eng)
    return eng


def test_start_run_returns_unique_id_and_inserts_row():
    """start_run inserts a new row with `started_at` populated and
    `ended_at`/`completed` null (in-flight)."""
    engine = _engine()
    run_id = start_run(engine, source_script="real_repo_dogfood")
    assert run_id.startswith("run-")
    with engine.connect() as conn:
        row = conn.execute(
            sa.select(runs).where(runs.c.id == run_id)
        ).one()
    assert row.source_script == "real_repo_dogfood"
    assert row.started_at is not None
    assert row.ended_at is None
    assert row.completed is None


def test_complete_run_marks_completed_with_counts():
    engine = _engine()
    run_id = start_run(engine, source_script="real_repo_dogfood")
    complete_run(
        engine, run_id, trials_attempted=15, trials_succeeded=12,
    )
    with engine.connect() as conn:
        row = conn.execute(
            sa.select(runs).where(runs.c.id == run_id)
        ).one()
    assert row.completed is True
    assert row.ended_at is not None
    assert row.trials_attempted == 15
    assert row.trials_succeeded == 12
    assert row.abort_reason is None
    assert row.abort_class is None


def test_abort_run_records_class_and_reason():
    """v0.9 M6.2 (Adv M6 #3 #3): breaker abort writes a heartbeat
    row so the AND-quorum can see "you tried." abort_class is the
    machine-readable tag the per-class --allow-stale-external
    override matches against."""
    engine = _engine()
    run_id = start_run(engine, source_script="real_repo_dogfood")
    abort_run(
        engine, run_id,
        abort_reason="circuit-breaker: 3 consecutive bootstrap errors",
        abort_class="bootstrap",
        trials_attempted=4,
        trials_succeeded=1,
    )
    with engine.connect() as conn:
        row = conn.execute(
            sa.select(runs).where(runs.c.id == run_id)
        ).one()
    assert row.completed is False
    assert row.abort_class == "bootstrap"
    assert "circuit-breaker" in row.abort_reason
    assert row.trials_attempted == 4
    assert row.trials_succeeded == 1


def test_completed_run_ids_returns_only_successful():
    """v0.9 M5.2/M6.2: the drift-detection helper filters its prior
    pool to completed runs only — partial-abort distributions over-
    represent early-REGISTRY specs and would poison the baseline.
    """
    engine = _engine()
    good = start_run(engine, source_script="real_repo_dogfood")
    bad = start_run(engine, source_script="real_repo_dogfood")
    inflight = start_run(engine, source_script="real_repo_dogfood")
    complete_run(engine, good, trials_attempted=5, trials_succeeded=5)
    abort_run(
        engine, bad,
        abort_reason="breaker", abort_class="bootstrap",
        trials_attempted=3, trials_succeeded=0,
    )
    # inflight has no ended_at — should NOT appear in completed set
    ids = completed_run_ids(engine)
    assert ids == {good}
    assert bad not in ids
    assert inflight not in ids


def test_latest_attempt_per_class_reads_run_heartbeat():
    """v0.9 M6.2 (Adv M6 #3 #3): the AND-quorum heartbeat path —
    even a breaker-aborted run satisfies "you tried within the
    window" by virtue of having an ended_at."""
    engine = _engine()
    # Two real_repo_dogfood runs: one completed 5h ago, one aborted 1h ago
    now = datetime.now(timezone.utc)
    run_old = start_run(engine, source_script="real_repo_dogfood")
    complete_run(
        engine, run_old, trials_attempted=5, trials_succeeded=5,
        now=now - timedelta(hours=5),
    )
    run_new = start_run(engine, source_script="real_repo_dogfood")
    abort_run(
        engine, run_new,
        abort_reason="breaker", abort_class="bootstrap",
        trials_attempted=3, trials_succeeded=0,
        now=now - timedelta(hours=1),
    )
    # No code_refactor runs.
    heartbeats = latest_attempt_per_class(
        engine, classes=("real_repo_bug_fix", "code_refactor"),
    )
    assert heartbeats["real_repo_bug_fix"] is not None
    # The 1h-old aborted run wins (MAX of ended_at).
    age = (now - heartbeats["real_repo_bug_fix"]).total_seconds() / 3600
    assert 0.9 < age < 1.1, f"expected ~1h-old heartbeat; got {age}h"
    assert heartbeats["code_refactor"] is None


def test_latest_attempt_per_class_ignores_inflight_runs():
    """An in-flight run (no ended_at) doesn't count as a heartbeat
    — only ended_at, completed-or-aborted, qualifies. Otherwise an
    operator starting a run that hangs forever would satisfy quorum
    indefinitely."""
    engine = _engine()
    start_run(engine, source_script="real_repo_dogfood")
    heartbeats = latest_attempt_per_class(
        engine, classes=("real_repo_bug_fix",),
    )
    assert heartbeats["real_repo_bug_fix"] is None
