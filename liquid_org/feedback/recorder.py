"""Outcome recorder — the only write path into the feedback half of the loop.

Reads a `GraderResult` for a graph, normalizes against prior raw outcomes in
the same task_class, and writes back:

  1. `org_graphs.raw_outcome` — the raw axis scores + the task_class label.
  2. `org_graphs.outcome_metrics_normalized` — z-scored axes + a composite.
  3. `talents.performance_history` — one append per member, scoped by task_class.

Contract 04 invariants observed:
  - Atomic write: either everything in a single transaction lands, or nothing.
  - performance_history is append-only — we never rewrite existing entries.
  - task_class lives in `raw_outcome` JSON, not as a column. v0.1 has one
    task_class ('code_refactor'); future task classes will be filtered in
    Python rather than via an indexed column. If task_class count grows
    past ~10, revisit and add a column.

Composite-score formula (v0.1, frozen for `pre_registration.md`):
  composite = mean(ruff, pytest, ast)
  where:
    ruff   = 1.0 if all lint checks passed else 0.0
    pytest = 1.0 if all tests passed else 0.0
    ast    = fraction of validated functions whose signature was preserved;
             1.0 when no AST validation was performed (vacuously pass)
"""

from __future__ import annotations

from collections.abc import Iterable
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any

import sqlalchemy as sa
from sqlalchemy.engine import Engine

from liquid_org.feedback.normalize import normalize_axes
from liquid_org.orgs.schema import org_graphs, org_nodes
from liquid_org.talents.schema import talents

if TYPE_CHECKING:
    from liquid_org.eval.grader import GraderResult


AXES = ("ruff", "pytest", "ast", "composite")


def _ast_score(validation: dict[str, dict[str, dict[str, Any]]]) -> float:
    """Fraction of validated functions whose signature was preserved.

    Empty validation (no before/after snapshots) returns 1.0 — vacuously pass,
    no evidence either way. Once patch-application lands, real validation
    populates this with meaningful signal.
    """
    flat = [
        report
        for file_reports in validation.values()
        for report in file_reports.values()
    ]
    if not flat:
        return 1.0
    passed = sum(
        1
        for r in flat
        if r.get("function_preserved") and r.get("signature_match")
    )
    return passed / len(flat)


def grader_result_to_axes(result: "GraderResult") -> dict[str, float]:
    """Convert a GraderResult into the per-axis raw scores the recorder stores."""
    ruff = 1.0 if result.ruff_ok else 0.0
    pytest_ = 1.0 if result.pytest_ok else 0.0
    ast_ = _ast_score(result.ast_validation)
    composite = (ruff + pytest_ + ast_) / 3.0
    return {"ruff": ruff, "pytest": pytest_, "ast": ast_, "composite": composite}


def _fetch_prior_axes(
    engine: Engine,
    task_class: str,
    *,
    exclude_graph_id: str | None,
) -> dict[str, list[float]]:
    """Collect prior per-axis raw scores from all graphs in this task_class."""
    priors: dict[str, list[float]] = {axis: [] for axis in AXES}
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
        if not outcome or outcome.get("task_class") != task_class:
            continue
        axes = outcome.get("axes") or {}
        for axis in AXES:
            value = axes.get(axis)
            if isinstance(value, (int, float)):
                priors[axis].append(float(value))
    return priors


def _append_history_entry(
    history: Iterable[dict] | None, entry: dict
) -> list[dict]:
    base = list(history or [])
    base.append(entry)
    return base


def record_outcome_for_graph(
    graph_id: str,
    grader_result: "GraderResult",
    *,
    task_class: str,
    engine: Engine,
    now: datetime | None = None,
    change_applied: bool = True,
    no_op_reason: str | None = None,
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
    """
    ts = (now or datetime.now(timezone.utc)).isoformat()

    raw_axes = grader_result_to_axes(grader_result)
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
    }
    if not change_applied and no_op_reason:
        raw_outcome_blob["no_op_reason"] = no_op_reason

    with engine.begin() as conn:
        # Confirm the graph exists. Atomic guard against typos.
        existing = conn.execute(
            sa.select(org_graphs.c.id).where(org_graphs.c.id == graph_id)
        ).one_or_none()
        if existing is None:
            raise ValueError(f"no org_graphs row with id {graph_id!r}")

        # 1. Update org_graphs.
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

    return normalized
