"""Outcome recorder — persistence half.

Split out of the original `liquid_org/feedback/recorder.py` in
v1.4-m7. This half holds the DB-write paths (prior-axes fetch,
performance_history append, supersede-parent logic, Thompson
bandit counter updates) + the top-level entry point
`record_outcome_for_graph` that orchestrates them in one
transaction.

The pure-function axis computation lives in `axes.py` (which
this module imports).
"""

from __future__ import annotations

import logging
import os
from collections.abc import Iterable
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any

import sqlalchemy as sa
from sqlalchemy.engine import Engine

if TYPE_CHECKING:
    from liquid_org.eval.grader import GraderResult

from liquid_org.eval.thresholds import (
    snapshot as _gate_thresholds_snapshot,
)
from liquid_org.feedback.normalize import normalize_axes
from liquid_org.feedback.recorder.axes import (
    AXES,
    GRADER_VERSION,
    grader_result_to_axes,
)
from liquid_org.orgs.schema import org_graphs, org_nodes
from liquid_org.store.artifacts import (
    build_trace_excerpt,
    load_patch_diff,
    write_outcome_artifact,
)
from liquid_org.store.fts_index import update_graph_post_grading
from liquid_org.talents.schema import talents

logger = logging.getLogger(__name__)

# v1.5 GOODHART-2: when set to "1", a self_mod row whose grader_result
# carries neither a `judge_verdict` nor a `coverage_changed_lines` signal
# (i.e. neither production gate fired) is REFUSED at persist time rather
# than merely stamped "ungated". Default OFF so the live loop keeps
# functioning while operators bake the strict mode in.
_REFUSE_UNGATED_SELF_MOD_ENV = "LIQUID_REFUSE_UNGATED_SELF_MOD"


def _refuse_ungated_self_mod() -> bool:
    """v1.5 GOODHART-2: read the env override fresh on every call so tests
    can monkeypatch ``os.environ`` between cases without module reload."""
    return os.environ.get(_REFUSE_UNGATED_SELF_MOD_ENV, "").strip() == "1"


# v1.5 AutoScientists-import-2: the composite floor below which a recorded
# mutant counts as a FAILURE for dead-end indexing. Mirrors the matcher's
# `MIN_PARENT_COMPOSITE` (1.0) WITHOUT importing the orchestrator (which
# imports this recorder — the import would be circular). A mutant whose
# composite is below this floor — OR below its parent's composite — is a
# losing edit; its mutation_signature is recorded as a dead-end. Kept in
# lockstep with `liquid_org.orchestrator.MIN_PARENT_COMPOSITE` by value.
_DEAD_END_FAILURE_FLOOR = 1.0


def _compute_dead_end_signature(
    *,
    raw_axes: dict[str, Any],
    extra_metadata: dict[str, Any] | None,
) -> str | None:
    """Compute the dead-end mutation signature for a row, or None.

    Returns None unless the row is a MUTANT — i.e. its `extra_metadata`
    carried both a `mutation_op` and a `parent_topology_hash` +
    `mutant_topology_hash` from the proposer call site. Also returns None
    when `failing_axis(raw_axes)` is None (composite is None → no signal
    to attribute a failure to; GOODHART-1). The signature itself is
    failure-agnostic (it encodes WHICH mutation on WHICH axis) — whether
    the row is actually a *failure* is decided separately at write time.
    """
    if not extra_metadata:
        return None
    operator = extra_metadata.get("mutation_op")
    parent_hash = extra_metadata.get("parent_topology_hash")
    mutant_hash = extra_metadata.get("mutant_topology_hash")
    if not operator or not parent_hash or not mutant_hash:
        return None
    # Import locally: the dead_end_registry module is part of the same
    # `feedback` package and pulls in the schema (which imports store.db).
    # A module-level import here is fine, but a local import keeps the
    # recorder's import surface unchanged on the flag-off path and avoids
    # any import-order surprise during the package's own initialization.
    from liquid_org.feedback.dead_end_registry import (
        failing_axis as _failing_axis,
    )
    from liquid_org.feedback.dead_end_registry import (
        mutation_signature as _mutation_signature,
    )

    axis = _failing_axis(raw_axes)
    if axis is None:
        return None
    return _mutation_signature(
        operator=str(operator),
        parent_topology_hash=str(parent_hash),
        mutant_topology_hash=str(mutant_hash),
        failing_axis=axis,
    )


def _fetch_parent_composite(engine: Engine, parent_graph_id: str) -> float | None:
    """The parent graph's raw composite (for the "child below parent"
    failure test), or None when the parent has no recorded composite."""
    with engine.begin() as conn:
        raw = conn.execute(
            sa.select(org_graphs.c.raw_outcome).where(
                org_graphs.c.id == parent_graph_id
            )
        ).scalar_one_or_none()
    if not raw:
        return None
    composite = (raw.get("axes") or {}).get("composite")
    if isinstance(composite, (int, float)) and not isinstance(composite, bool):
        return float(composite)
    return None


def _maybe_record_dead_end(
    engine: Engine,
    *,
    signature: str,
    extra_metadata: dict[str, Any] | None,
    raw_axes: dict[str, Any],
    child_composite: float | None,
    parent_graph_id: str,
    task_class: str,
    now: str,
) -> None:
    """Write a dead-end row iff this mutant is a FAILURE.

    Failure := child composite is below its parent's composite, OR below
    the `_DEAD_END_FAILURE_FLOOR` (1.0 — the same floor the matcher's
    parent-quality gate uses). A child that matched or beat its parent
    AND cleared the floor is NOT a dead-end. `child_composite` is None
    only when there is no signal (GOODHART-1) — but in that case
    `_compute_dead_end_signature` already returned None, so `signature`
    would be None and we never reach here; the `is None` guard is purely
    defensive.

    Caller has already confirmed the registry flag is ON and that
    `extra_metadata` carried the operator + topology hashes (the
    signature was computed from them).
    """
    if child_composite is None:
        return
    parent_composite = _fetch_parent_composite(engine, parent_graph_id)
    is_failure = child_composite < _DEAD_END_FAILURE_FLOOR
    if parent_composite is not None and child_composite < parent_composite:
        is_failure = True
    if not is_failure:
        return

    from liquid_org.feedback.dead_end_registry import (
        failing_axis as _failing_axis,
    )
    from liquid_org.feedback.dead_end_registry import record_dead_end

    axis = _failing_axis(raw_axes)
    if axis is None:  # defensive — signature implies axis is non-None
        return
    meta = extra_metadata or {}
    record_dead_end(
        engine,
        signature=signature,
        operator=str(meta.get("mutation_op")),
        parent_topology_hash=str(meta.get("parent_topology_hash")),
        mutant_topology_hash=str(meta.get("mutant_topology_hash")),
        failing_axis=axis,
        task_class=task_class,
        now=now,
    )

def _fetch_prior_axes(
    engine: Engine,
    task_class: str,
    *,
    exclude_graph_id: str | None,
) -> dict[str, list[float]]:
    """Collect prior per-axis raw scores for `task_class`.

    Default behavior (≥ MIN_PRIOR_N rows in-class with real spread):
    strict within-class pooling. The matcher z-scores against rows that
    share the same task_class semantics — keeps self-mod, code_refactor,
    and real_repo_bug_fix from cross-contaminating each other's priors.

    v0.9 M3.3 cold-start mitigation (Adv M3 #3 finding #5): when the
    in-class pool has fewer than MIN_PRIOR_N rows on `composite`
    (the universal axis present in every grader path), the matcher
    has no meaningful normalization basis — z-scores collapse to 0
    for the first 3 trials regardless of the trial's actual signal,
    so the loop runs blind during the bootstrap window. To avoid
    this, fall back to CROSS-CLASS priors during the bootstrap
    window.

    v0.9 M4.1 (Adv M4 #3 finding B): cold-start fallback is PER-AXIS.
    Some axes are vacuously 1.0 in some grader paths — e.g.
    `repro_red_to_green` is None→1.0 for every non-bug-fix row, so the
    cross-class pool for that axis has stddev=0 and `MIN_STDDEV_FOR_SIGNAL`
    causes z_score to return None. That's WORSE than the cold-start
    problem we're trying to solve: the matcher / Pareto / Thompson
    layers treat None as "no signal," which silences the very axes
    M5's auto-merge gate depends on for the first 3 bug-fix trials.

    The per-axis logic:
      - if in_class has ≥ MIN_PRIOR_N on this axis → use in_class
      - elif cross-class for this axis has meaningful spread
        (stddev ≥ MIN_STDDEV_FOR_SIGNAL) → use cross-class
      - else → leave empty (z_score falls back to n<3 → returns 0.0,
        the "I have no data" signal — better than None which signals
        "I have data but it's degenerate")

    Once ≥ MIN_PRIOR_N in-class rows exist on the composite axis,
    strict within-class isolation USED TO resume for ALL axes (the
    step-function gate is coarse on purpose).

    v1.5 COMPOUNDING-2 monoculture window: the step-function above
    breaks when the in-class pool is degenerate AT the boundary it's
    supposed to switch on. Self_mod's auto-merge gate +
    MIN_PARENT_COMPOSITE=1.0 filter floods the in-class pool with
    composite=1.0 rows; once the pool grows past MIN_PRIOR_N but
    stddev stays below MIN_STDDEV_FOR_SIGNAL, normalize.z_score
    returns None on every axis the matcher / Pareto / Thompson
    layers use — silently blinding them to any future regression.

    The new gate is two-arm:
      - cold-start window (existing): in_class composite has fewer than
        MIN_PRIOR_N rows → per-axis cross-class fallback. Applies to
        EVERY task_class (unchanged from M3.3).
      - monoculture window (new, COMPOUNDING-2): in_class composite has
        MIN_PRIOR_N ≤ N < MAX_IN_CLASS_POOL rows AND the in_class
        composite stddev < MIN_STDDEV_FOR_SIGNAL → per-axis cross-class
        fallback (same shape as cold-start). The fallback only kicks in
        while the pool has not yet outgrown the cross-class noise floor;
        past MAX_IN_CLASS_POOL we treat persistent collapse as a
        structural problem the operator should see directly (via the
        structured WARN emitted on every fallback firing) rather than
        auto-paper-over with cross-class mixing.

        v1.5 R2: the monoculture window fires ONLY for
        task_class == "self_mod". The COMPOUNDING-2 finding was
        specifically about the self_mod auto-merge pool collapsing to
        [1.0, 1.0, ...]. Other task_classes (code_refactor, bug_fix,
        real_repo_bug_fix) keep the strict pre-COMPOUNDING-2 (main)
        contract: once the bootstrap window passes, a degenerate
        in-class pool flows straight to normalize.z_score and records
        None — there is NO cross-class fallback for them. This keeps
        non-self_mod normalization byte-identical to main (a degenerate
        code_refactor corpus records None, not a real number / 0.0).

    Risk acknowledged in the design: cross-class fallback may pull
    real_repo_bug_fix priors into self_mod normalization. This is the
    SAME mixing the cold-start branch has always done; the choice here
    is consistency with the existing escape hatch over preserving the
    information-free in-class pool.
    """
    in_class: dict[str, list[float]] = {axis: [] for axis in AXES}
    all_classes: dict[str, list[float]] = {axis: [] for axis in AXES}
    with engine.connect() as conn:
        rows = conn.execute(
            sa.select(org_graphs.c.id, org_graphs.c.raw_outcome).where(
                org_graphs.c.raw_outcome.is_not(None)
            )
        ).all()
    for r in rows:
        if exclude_graph_id is not None and r.id == exclude_graph_id:
            continue
        outcome = r.raw_outcome
        if not outcome:
            continue
        axes = outcome.get("axes") or {}
        row_class = outcome.get("task_class")
        for axis in AXES:
            value = axes.get(axis)
            # v1.5 COMPOUNDING-2: the isinstance check below already
            # drops None values (introduced by GOODHART-1's no-signal
            # composite/ast carve-out for self_mod). No additional
            # explicit None filter needed — `isinstance(None, (int,
            # float))` is False. Documented here because a future
            # refactor that "tightens" this check (e.g. to
            # `value is not None`) would silently let None into the
            # pool and crash the stddev/mean math below.
            if isinstance(value, (int, float)):
                all_classes[axis].append(float(value))
                if row_class == task_class:
                    in_class[axis].append(float(value))

    # v0.9 M3.3 / M4.1 — per-axis cold-start.
    # v1.5 COMPOUNDING-2 — monoculture window (same fallback shape).
    # Local imports keep the cycle out of module load (normalize.py
    # has no recorder dependency; this file imports recorder symbols
    # transitively at module load time elsewhere).
    from liquid_org.feedback.normalize import (
        MIN_PRIOR_N,
        MIN_STDDEV_FOR_SIGNAL,
    )
    from liquid_org.eval.thresholds import MAX_IN_CLASS_POOL
    import math as _math

    in_class_composite = in_class.get("composite", [])
    n_composite = len(in_class_composite)

    # Cold-start (M3.3): in_class composite below MIN_PRIOR_N → fallback.
    in_bootstrap_window = n_composite < MIN_PRIOR_N

    # Monoculture window (COMPOUNDING-2): in_class composite has enough
    # rows to "look ready" by the M3.3 step-function but is degenerate
    # (stddev < MIN_STDDEV_FOR_SIGNAL) AND has not yet grown past
    # MAX_IN_CLASS_POOL. Past MAX_IN_CLASS_POOL we deliberately do NOT
    # paper over the collapse with cross-class data — the operator
    # should see the structural signal (WARN below) and intervene.
    #
    # v1.5 R2 fix: the monoculture window is SCOPED to task_class ==
    # "self_mod". The original COMPOUNDING-2 finding was specifically
    # about the self_mod auto-merge pool collapsing to [1.0, 1.0, ...]
    # (auto-merge gate + MIN_PARENT_COMPOSITE=1.0 floods it with
    # composite=1.0 rows). For every OTHER task_class the function must
    # behave EXACTLY as it did pre-COMPOUNDING-2 (main): strict in-class
    # pooling with NO cross-class fallback once the bootstrap window has
    # passed — so a degenerate non-self_mod pool records None (the
    # v0.8.1 "degenerate priors, no signal" marker), not a real number /
    # 0.0. A fully-passing code_refactor / bug_fix corpus is degenerate
    # BY CONSTRUCTION (composite == 1.0 on every row); letting the
    # monoculture window fire on it would silently change the recorded
    # normalized composite from None (main) to a cross-class-derived
    # value, a byte-identity regression.
    in_monoculture_window = False
    if (
        task_class == "self_mod"
        and not in_bootstrap_window
        and n_composite < MAX_IN_CLASS_POOL
    ):
        mean_c = sum(in_class_composite) / n_composite
        var_c = sum((v - mean_c) ** 2 for v in in_class_composite) / (
            n_composite - 1
        )
        if _math.sqrt(var_c) < MIN_STDDEV_FOR_SIGNAL:
            in_monoculture_window = True

    if not in_bootstrap_window and not in_monoculture_window:
        return in_class

    # In bootstrap-or-monoculture window — decide per-axis whether the
    # cross-class pool has enough spread to be useful. Vacuous axes
    # (all 1.0) fall back to empty, which z_score treats as n<3 →
    # returns 0.0 instead of None (the desired "I have no data"
    # signal). The monoculture branch reuses this same per-axis shape
    # so the two fallbacks behave identically downstream.
    out: dict[str, list[float]] = {}
    for axis in AXES:
        # In the cold-start branch, an axis with its own ≥ MIN_PRIOR_N
        # in-class pool is preferred over cross-class. In the
        # monoculture branch the in-class pool is degenerate BY
        # DEFINITION on `composite`, but a peripheral axis may still
        # have spread; the test is the same either way (in-class wins
        # whenever it has any spread of its own).
        if len(in_class[axis]) >= MIN_PRIOR_N:
            if in_monoculture_window and not in_bootstrap_window:
                # Only consider in-class on this axis when its OWN
                # spread clears the floor. Otherwise we'd just hand
                # z_score back a degenerate pool and re-collapse to
                # None — the exact bug COMPOUNDING-2 is closing.
                mean_a = sum(in_class[axis]) / len(in_class[axis])
                var_a = sum((v - mean_a) ** 2 for v in in_class[axis]) / (
                    len(in_class[axis]) - 1
                )
                if _math.sqrt(var_a) >= MIN_STDDEV_FOR_SIGNAL:
                    out[axis] = in_class[axis]
                    continue
                # else: fall through to cross-class check below.
            else:
                out[axis] = in_class[axis]
                continue
        cross = all_classes[axis]
        if len(cross) < MIN_PRIOR_N:
            # Not enough cross-class data either — let z_score's n<3
            # path handle it (returns 0.0).
            out[axis] = cross
            continue
        # Cheap stddev check: if the cross-class pool would trigger
        # MIN_STDDEV_FOR_SIGNAL (returning None for this axis), we
        # prefer the n<3 → 0.0 signal instead. Don't import statistics
        # for one calculation; sample-stddev formula is 4 lines.
        mean = sum(cross) / len(cross)
        var = sum((v - mean) ** 2 for v in cross) / (len(cross) - 1)
        stddev = _math.sqrt(var)
        if stddev < MIN_STDDEV_FOR_SIGNAL:
            # Vacuous cross-class — would normalize to None. Drop to
            # empty so z_score returns 0.0 via the n<3 fallback.
            out[axis] = []
        else:
            out[axis] = cross

    # v1.5 COMPOUNDING-2: emit a structured WARN exactly once per
    # record_outcome_for_graph call when the monoculture-window
    # fallback fires. We deliberately do NOT WARN on every call after
    # the pool transitions — the bootstrap branch fires hundreds of
    # times during early task_class life and would drown the operator
    # in noise. The monoculture branch is the unusual case (the pool
    # SHOULD have outgrown collapse by now) so a per-call WARN is
    # acceptable signal density.
    if in_monoculture_window and not in_bootstrap_window:
        # Recompute composite stddev for the log line (cheap; we
        # already have the pool). exclude_graph_id is the proxy for
        # graph_id here — the caller has it, but threading it through
        # would expand the signature for a logging concern; we let
        # the caller emit the more-detailed warn (see
        # `record_outcome_for_graph`).
        mean_c = sum(in_class_composite) / n_composite
        var_c = sum((v - mean_c) ** 2 for v in in_class_composite) / (
            n_composite - 1
        )
        logger.warning(
            "compounding-2: monoculture-window fallback fired for "
            "task_class=%s (in-class composite pool size=%d, "
            "stddev=%.6f < MIN_STDDEV_FOR_SIGNAL=%.3f); "
            "falling back to cross-class priors per-axis to keep "
            "the matcher/Pareto/Thompson from going blind to "
            "future regressions.",
            task_class,
            n_composite,
            _math.sqrt(var_c),
            MIN_STDDEV_FOR_SIGNAL,
        )
    return out


def _append_history_entry(
    history: Iterable[dict] | None, entry: dict
) -> list[dict]:
    base = list(history or [])
    base.append(entry)
    return base


def _raw_composite(raw_outcome: dict | None) -> float | None:
    """Return the raw composite axis from a `raw_outcome` blob, or None if
    the blob is missing or malformed. Used by the v0.6-B Revise step to
    compare child vs parent (or child vs current superseder)."""
    if not raw_outcome:
        return None
    axes = raw_outcome.get("axes") or {}
    value = axes.get("composite")
    if isinstance(value, (int, float)):
        return float(value)
    return None


def _maybe_supersede_parent(
    conn,
    *,
    new_graph_id: str,
    new_raw_composite: float,
    parent_graph_id: str,
) -> None:
    """v0.6-B Revise step: if the new graph outperforms its parent (or, if
    the parent is already superseded, outperforms the current superseder),
    mark the parent's `superseded_by` to point at `new_graph_id` and record
    a human-readable reason. Otherwise, leave state untouched.

    Conservative semantics: we never DEMOTE a child by re-pointing back to
    something worse. If the parent is already superseded by X, we re-point
    to the new graph only when the new graph's composite is strictly
    greater than X's composite. Equal composites stay with the existing
    superseder (incumbent wins ties for stability across re-runs).

    Runs inside the caller's transaction so the parent update is atomic
    with the new graph's outcome write.
    """
    parent_row = conn.execute(
        sa.select(
            org_graphs.c.id,
            org_graphs.c.raw_outcome,
            org_graphs.c.superseded_by,
        ).where(org_graphs.c.id == parent_graph_id)
    ).one_or_none()
    if parent_row is None:
        return

    if parent_row.superseded_by is None:
        incumbent_id = parent_row.id
        incumbent_composite = _raw_composite(parent_row.raw_outcome)
    else:
        existing = conn.execute(
            sa.select(org_graphs.c.id, org_graphs.c.raw_outcome).where(
                org_graphs.c.id == parent_row.superseded_by
            )
        ).one_or_none()
        if existing is None:
            incumbent_id = parent_row.id
            incumbent_composite = _raw_composite(parent_row.raw_outcome)
        else:
            incumbent_id = existing.id
            incumbent_composite = _raw_composite(existing.raw_outcome)

    if incumbent_composite is None:
        return
    if new_raw_composite <= incumbent_composite:
        return

    revise_reason = (
        f"superseded by {new_graph_id}: new composite "
        f"{new_raw_composite:.2f} > "
        f"{'parent' if incumbent_id == parent_row.id else 'prior superseder'} "
        f"composite {incumbent_composite:.2f}"
    )
    conn.execute(
        sa.update(org_graphs)
        .where(org_graphs.c.id == parent_graph_id)
        .values(
            superseded_by=new_graph_id,
            revise_reason=revise_reason,
        )
    )


def _update_thompson_counters(
    conn,
    *,
    parent_graph_id: str,
    child_raw_composite: float,
) -> None:
    """v0.6-C Beta-Bernoulli posterior update.

    Increments the parent's `alpha` when the child matches OR beats the
    parent's recorded raw composite; increments `beta` otherwise. Tie
    counts as success — matching the parent is a "did not regress" signal,
    which is what Thompson sampling should reward (it's about future
    expected utility, not strict improvement).

    Comparison uses raw composite (not z-score) so the signal isn't
    sensitive to changing task_class priors. No-op if parent has no
    recorded composite yet (untouched Beta(1,1) is preserved).
    """
    parent_row = conn.execute(
        sa.select(
            org_graphs.c.raw_outcome,
            org_graphs.c.alpha,
            org_graphs.c.beta,
        ).where(org_graphs.c.id == parent_graph_id)
    ).one_or_none()
    if parent_row is None:
        return

    parent_axes = (parent_row.raw_outcome or {}).get("axes") or {}
    parent_composite = parent_axes.get("composite")
    if not isinstance(parent_composite, (int, float)):
        return

    if child_raw_composite >= parent_composite:
        conn.execute(
            sa.update(org_graphs)
            .where(org_graphs.c.id == parent_graph_id)
            .values(alpha=parent_row.alpha + 1)
        )
    else:
        conn.execute(
            sa.update(org_graphs)
            .where(org_graphs.c.id == parent_graph_id)
            .values(beta=parent_row.beta + 1)
        )


def record_outcome_for_graph(
    graph_id: str,
    grader_result: "GraderResult",
    *,
    task_class: str,
    engine: Engine,
    now: datetime | None = None,
    change_applied: bool = True,
    no_op_reason: str | None = None,
    extra_metadata: dict[str, Any] | None = None,
) -> dict[str, float]:
    """Persist a graded outcome for `graph_id`, normalized against task_class priors.

    Returns the normalized per-axis dict (the same content written to
    `org_graphs.outcome_metrics_normalized`).

    When `change_applied=False`, every axis is forced to 0.0 regardless of
    grader output. This is the explicit no-op signal: the grader graded the
    UNCHANGED baseline (because the proposer emitted no diff, or the diff
    failed to apply), so its 'pass' verdict reflects baseline cleanliness,
    not refactor success. Zeroing the axes prevents the matcher from
    rewarding do-nothing orgs.

    Idempotency: re-calling this for the same `graph_id` *overwrites*
    `raw_outcome` and `outcome_metrics_normalized` but *appends* a new
    history entry to each member talent. That matches contract 04 invariant
    #2 (performance_history is append-only) — a re-grade is a new event.

    `extra_metadata` (v0.9 M5-A): optional task-class-specific metadata
    merged into `raw_outcome_blob` so per-class analysis tools have the
    context they need. The dict is merged ABOVE the base keys (task_class,
    axes, graded_at, change_applied, grader_version, gate_thresholds)
    — those base keys can't be overridden (a KeyError-shaped silent
    overwrite would be the worst form of data corruption). Use this for
    bug-fix `bug_category` + `repo_key` + `commit_sha` so the matcher's
    per-category lift analysis (a v0.9 design doc deliverable) actually
    has the fields it expects.
    """
    ts = (now or datetime.now(timezone.utc)).isoformat()

    # v1.5 GOODHART-1: thread `task_class` through so `_ast_score`
    # can refuse the vacuous 1.0 collapse for the self_mod path
    # (where `ast_validation` is structurally empty). Other task
    # classes keep the byte-stable 1.0 vacuous behavior — the kwarg
    # is purely additive.
    raw_axes = grader_result_to_axes(grader_result, task_class=task_class)
    if not change_applied:
        raw_axes = {axis: 0.0 for axis in raw_axes}

    prior_axes = _fetch_prior_axes(
        engine, task_class, exclude_graph_id=graph_id
    )
    normalized = normalize_axes(raw_axes, prior_axes)

    raw_outcome_blob: dict[str, Any] = {
        "task_class": task_class,
        "axes": raw_axes,
        "graded_at": ts,
        "change_applied": change_applied,
        # v0.8.1 (rollback-cost mitigation): stamp every raw_outcome
        # write with provenance for the grading regime that produced
        # it. Lets future code (and future humans) partition the DB by
        # schema-version + threshold-in-effect without having to infer
        # from created_at. Adds ~80 bytes per graph; zero runtime cost.
        # See `~/.claude/projects/.../memory/adversarial-review-on-milestone.md`
        # for the adversarial-review #5 finding that motivated this.
        "grader_version": GRADER_VERSION,
        "gate_thresholds": _gate_thresholds_snapshot(),
    }
    # v0.9 M5-A: merge extra_metadata BELOW the base keys so the base
    # keys are authoritative — `extra_metadata={"task_class": "fake"}`
    # silently overriding the recorder's source-of-truth task_class
    # would be a data-corruption attack surface. Skip keys that collide.
    if extra_metadata:
        protected = set(raw_outcome_blob.keys())
        for k, v in extra_metadata.items():
            if k in protected:
                continue
            raw_outcome_blob[k] = v
    if not change_applied and no_op_reason:
        raw_outcome_blob["no_op_reason"] = no_op_reason
    # v0.8 (llm-judge): surface the judge verdict for audit only. NOT
    # mirrored into `outcome_metrics_normalized` and NOT consumed by
    # matcher / Thompson / Revise — it's a merge-gate signal, not a
    # training target. See `liquid_org/eval/judge.py`.
    if grader_result.judge_verdict is not None:
        raw_outcome_blob["judge_verdict"] = grader_result.judge_verdict

    # v1.5 GOODHART-2: stamp gate provenance on self_mod rows so the
    # matcher candidate pool can refuse rows that bypassed the
    # production gates (judge + coverage). A self_mod row whose
    # GraderResult carries NEITHER `judge_verdict` NOR
    # `coverage_changed_lines` came from a debug path that did not run
    # the live merge gate — the matcher must not learn to reuse those
    # successes as if they were gated. We only inspect/stamp for
    # task_class == "self_mod" + change_applied == True; other task
    # classes (code_refactor, bug_fix, real_repo_bug_fix) remain
    # byte-stable (no `gated_by` key). Legacy rows persisted before
    # this change also remain stamp-free — the orchestrator-side
    # filter only excludes rows that explicitly say
    # `gated_by == "ungated"`.
    if task_class == "self_mod" and change_applied:
        has_judge = grader_result.judge_verdict is not None
        has_coverage = grader_result.coverage_changed_lines is not None
        if not has_judge and not has_coverage:
            raw_outcome_blob["gated_by"] = "ungated"
            logger.warning(
                "goodhart-2: persisting ungated self_mod row "
                "(graph_id=%s task_class=%s judge_verdict=None "
                "coverage_changed_lines=None)",
                graph_id,
                task_class,
            )
            if _refuse_ungated_self_mod():
                # Future strict mode: refuse-to-persist so the live
                # loop cannot accidentally write rows the matcher will
                # later be forced to ignore. Off by default — gate
                # honesty during rollout, hard gate once corpus is
                # known clean.
                raise ValueError(
                    f"refuse-to-persist ungated self_mod row {graph_id!r}: "
                    "no judge verdict and no coverage signal "
                    f"(LIQUID_REFUSE_UNGATED_SELF_MOD=1)"
                )
        else:
            # Explicit positive provenance — at least one production
            # gate fired. Stamping "full" lets future tooling tell
            # legacy-unstamped rows apart from rows that were
            # affirmatively gated post-goodhart-2.
            raw_outcome_blob["gated_by"] = "full"

    # v1.5 AutoScientists-import-2: compute the dead-end mutation
    # signature when this row is a mutant (its `extra_metadata` carried
    # the mutation_op + topology hashes from the proposer). The whole
    # computation AND the `mutation_signature` write are GATED behind
    # `LIQUID_DEAD_END_REGISTRY`, so with the flag OFF the `raw_outcome`
    # blob is byte-identical to a build without the registry — regardless
    # of what `extra_metadata` a future producer threads. (A row recorded
    # while the flag was OFF carries no signature; the registry is
    # forward-looking, so the flag is flipped for the run in which the
    # producer is wired.) `_dead_end_signature` is None when the row is
    # not a mutant (no mutation_op) or when there is no signal to
    # attribute a failure to (composite is None → failing_axis returns
    # None — GOODHART-1).
    from liquid_org.feedback.dead_end_registry import (
        dead_end_registry_enabled,
    )

    _dead_end_signature = None
    if dead_end_registry_enabled():
        _dead_end_signature = _compute_dead_end_signature(
            raw_axes=raw_axes, extra_metadata=extra_metadata
        )
        if _dead_end_signature is not None:
            raw_outcome_blob["mutation_signature"] = _dead_end_signature

    with engine.begin() as conn:
        # Confirm the graph exists and grab parent_graph_id in one read —
        # the v0.6-B Revise step and v0.6-C Thompson update both need it.
        existing = conn.execute(
            sa.select(
                org_graphs.c.id, org_graphs.c.parent_graph_id
            ).where(org_graphs.c.id == graph_id)
        ).one_or_none()
        if existing is None:
            raise ValueError(f"no org_graphs row with id {graph_id!r}")
        parent_graph_id = existing.parent_graph_id

        # 1. Update org_graphs with the new outcome.
        conn.execute(
            sa.update(org_graphs)
            .where(org_graphs.c.id == graph_id)
            .values(
                raw_outcome=raw_outcome_blob,
                outcome_metrics_normalized=normalized,
            )
        )

        # 2. Append per-member performance_history entries.
        member_rows = conn.execute(
            sa.select(org_nodes.c.talent_id, org_nodes.c.node_label).where(
                org_nodes.c.graph_id == graph_id
            )
        ).all()
        for mrow in member_rows:
            current = conn.execute(
                sa.select(talents.c.performance_history).where(
                    talents.c.id == mrow.talent_id
                )
            ).scalar_one()
            entry = {
                "task_class": task_class,
                "graph_id": graph_id,
                "node_label": mrow.node_label,
                "composite_z": normalized["composite"],
                "graded_at": ts,
            }
            conn.execute(
                sa.update(talents)
                .where(talents.c.id == mrow.talent_id)
                .values(
                    performance_history=_append_history_entry(current, entry)
                )
            )

        # 3. v0.6-C Thompson posterior update + v0.6-B Revise step.
        # Counter update first (cheap, unconditional), then maybe-supersede
        # (reads parent again to compare composites). Both run in the same
        # transaction as the child's outcome write so partial state is
        # impossible.
        #
        # v1.5 GOODHART-1: composite may now be None (no signal case
        # — self_mod with empty ast_validation). Skip BOTH Thompson
        # counter updates and the supersede step in that case — None
        # is not comparable to the parent's composite, and a None
        # child carries no evidence that the parent's bandit
        # posterior should move either way.
        child_composite = raw_axes["composite"]
        if parent_graph_id is not None and child_composite is not None:
            _update_thompson_counters(
                conn,
                parent_graph_id=parent_graph_id,
                child_raw_composite=child_composite,
            )
            _maybe_supersede_parent(
                conn,
                new_graph_id=graph_id,
                new_raw_composite=child_composite,
                parent_graph_id=parent_graph_id,
            )

    # v1.5 AutoScientists-import-2: record a FAILED mutant into the
    # dead-end registry — GATED by `LIQUID_DEAD_END_REGISTRY`. With the
    # flag OFF this whole block is skipped (no query, no write) → the
    # recorder is byte-identical to a build without the registry. With
    # the flag ON we write iff the row is BOTH a mutant (signature
    # computed) AND a failure (composite below the parent's composite,
    # or below the MIN_PARENT_COMPOSITE floor). A child that BEAT its
    # parent is not a dead-end — its lineage should stay re-proposable.
    if _dead_end_signature is not None and parent_graph_id is not None:
        from liquid_org.feedback.dead_end_registry import (
            dead_end_registry_enabled,
        )

        if dead_end_registry_enabled():
            _maybe_record_dead_end(
                engine,
                signature=_dead_end_signature,
                extra_metadata=extra_metadata,
                raw_axes=raw_axes,
                child_composite=child_composite,
                parent_graph_id=parent_graph_id,
                task_class=task_class,
                now=ts,
            )

    # v0.2: mirror the recorded outcome to the graph's artifacts dir so the
    # matcher can include it when ranking past graphs in future runs.
    write_outcome_artifact(graph_id, raw_outcome=raw_outcome_blob, normalized=normalized)

    # v0.6-A / v0.7: refresh the FTS5 trace_excerpt + patch_diff columns
    # now that the outcome artifact (and any patch.diff) is on disk. Cheap
    # and idempotent; re-grades overwrite both prior fields. Best-effort —
    # no transaction guarantee with the in-DB writes above. patch_diff
    # comes straight from `load_patch_diff` (which already filters the
    # "# no diff extracted:" placeholder); the same file is the source of
    # truth that the v0.6.2 `build_parent_trace_for_reuse` reads, so a
    # graph whose patch is absent on disk gets `""` in both consumers.
    trace = build_trace_excerpt(graph_id)
    patch_diff = load_patch_diff(graph_id)
    update_graph_post_grading(engine, graph_id, trace or "", patch_diff or "")

    return normalized
