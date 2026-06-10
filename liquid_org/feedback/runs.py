"""v0.9 M6.2 — run-record CRUD + quorum-aware run lookup.

The `runs` table (defined in `liquid_org/orgs/schema.py`) tracks
each `scripts/real_repo_dogfood.py` invocation so the system can
distinguish three states the M6 circuit-breaker created:

  1. Run completed (all trials attempted) — its rows are safe to
     use as prior-pool basis.
  2. Run breaker-aborted — its rows ARE real data, but the
     distribution is biased toward early-REGISTRY specs (the
     later ones never ran). Excluded from drift-detection priors.
  3. Run attempted but produced zero rows because every trial hit
     infra failure — the AND-quorum should see this as "you tried
     within the window" (heartbeat), not "no rows yet."

This module is the thin layer the CLI + quorum use to read/write
those three states.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone

import sqlalchemy as sa
from sqlalchemy.engine import Engine

from liquid_org.orgs.schema import runs


def start_run(
    engine: Engine,
    *,
    source_script: str,
    now: datetime | None = None,
) -> str:
    """Insert a new `runs` row and return the generated run_id.

    `source_script` is the short tag used by quorum / dashboard
    queries (e.g. "real_repo_dogfood", "self_evolve_loop",
    "dogfood_calibrated"). Convention: match the basename of the
    invoking script without `.py`.

    Returns a fresh uuid4 hex prefix. The caller threads this id
    through every per-trial recorder write via M5-A `extra_metadata`
    so each `org_graphs` row carries `raw_outcome.run_id`.
    """
    run_id = f"run-{uuid.uuid4().hex[:12]}"
    ts = now or datetime.now(timezone.utc)
    with engine.begin() as conn:
        conn.execute(
            runs.insert().values(
                id=run_id,
                source_script=source_script,
                started_at=ts,
            )
        )
    return run_id


def complete_run(
    engine: Engine,
    run_id: str,
    *,
    trials_attempted: int,
    trials_succeeded: int,
    now: datetime | None = None,
) -> None:
    """Mark a run as completed (graceful end-of-loop). Sets
    `ended_at` + `completed=True` + the per-run counts."""
    ts = now or datetime.now(timezone.utc)
    with engine.begin() as conn:
        conn.execute(
            runs.update().where(runs.c.id == run_id).values(
                ended_at=ts,
                completed=True,
                trials_attempted=trials_attempted,
                trials_succeeded=trials_succeeded,
            )
        )


def abort_run(
    engine: Engine,
    run_id: str,
    *,
    abort_reason: str,
    abort_class: str | None,
    trials_attempted: int,
    trials_succeeded: int,
    now: datetime | None = None,
) -> None:
    """Mark a run as breaker-aborted. Sets `ended_at` + `completed=False`
    + `abort_reason` (human-readable) + `abort_class` (the infra-error
    tag — used by per-class --allow-stale-external)."""
    ts = now or datetime.now(timezone.utc)
    with engine.begin() as conn:
        conn.execute(
            runs.update().where(runs.c.id == run_id).values(
                ended_at=ts,
                completed=False,
                abort_reason=abort_reason,
                abort_class=abort_class,
                trials_attempted=trials_attempted,
                trials_succeeded=trials_succeeded,
            )
        )


def latest_attempt_per_class(
    engine: Engine,
    *,
    classes: tuple[str, ...],
) -> dict[str, datetime | None]:
    """For each class in `classes`, return the most recent run's
    `ended_at` regardless of completed/aborted status. The AND-quorum
    uses this as the "you tried within the window" heartbeat (so a
    breaker-aborted run still keeps the class active).

    Mapping of source_script → external task_class:
      - real_repo_dogfood → real_repo_bug_fix
      - dogfood_calibrated → code_refactor
    These are conventional but explicit so M6.2's quorum reads
    don't need to know the script-name mapping at every callsite.

    Returns None for any class with no run records.
    """
    script_to_class = {
        "real_repo_dogfood": "real_repo_bug_fix",
        "dogfood_calibrated": "code_refactor",
    }
    class_to_script = {v: k for k, v in script_to_class.items()}
    out: dict[str, datetime | None] = {cls: None for cls in classes}
    with engine.connect() as conn:
        for cls in classes:
            script = class_to_script.get(cls)
            if script is None:
                # Unknown class — no run mapping. Quorum falls back
                # to its org_graphs query for this class.
                continue
            row = conn.execute(
                sa.select(sa.func.max(runs.c.ended_at))
                .where(runs.c.source_script == script)
            ).scalar()
            if row is not None and isinstance(row, str):
                row = datetime.fromisoformat(row)
            if row is not None and row.tzinfo is None:
                row = row.replace(tzinfo=timezone.utc)
            out[cls] = row
    return out


def completed_run_ids(engine: Engine) -> set[str]:
    """Set of run_ids whose runs completed successfully. The
    M5.2 drift-detection helper filters its prior-window query
    to ONLY these rows so partial-abort distributions don't poison
    the baseline."""
    with engine.connect() as conn:
        rows = conn.execute(
            sa.select(runs.c.id).where(runs.c.completed.is_(True))
        ).all()
    return {r.id for r in rows}


__all__ = [
    "start_run",
    "complete_run",
    "abort_run",
    "latest_attempt_per_class",
    "completed_run_ids",
]
