"""v1.3-m1 — Candidate buffer for reflector + inventor outputs.

The v1.1-m3 reflector returns `TopologySuggestion` objects and the
v1.1-m4 inventor returns `TalentProposal` objects. Both are pure
function output: the moment the caller stops holding the return
value, the suggestion is gone. Prior system-design analysis exposed this
as the architectural gap blocking any continuous self-evolution.

This module is the destination. Suggestions get persisted (SQLite
via the existing `liquid_org.store.db` engine) into one of two
tables (`candidate_topology_suggestions`,
`candidate_talent_proposals` — see `candidate_buffer_schema.py`).
The v1.3-m4 promoter reads from here, runs each candidate through
the v0.9 judge gate, and either promotes (writes to live
SEED_TALENTS / org_graphs) or rejects.

# Why explicit `put_topology_suggestion` + `put_talent_proposal` vs
  one generic `put`

The two suggestion classes have different fields the buffer
indexes for cohort queries (source_graph_id vs
proximate_talent_id + proposed_talent_id_hint). A generic `put`
would either lose the indexes or smuggle them in a JSON blob the
DB can't see — both bad for the promoter's hot-path query.

# Conservative-fail discipline

Per v0.9 + v1.0 M2.1 precedent: any input that would corrupt the
buffer (no_change suggestion, invalid status, missing required
provenance) is REFUSED at write time, not silently kept. The
caller treats the refusal as "this suggestion was uninformative;
move on" — no exception is raised because that would block the
foreground loop on a transient quality issue.

The READ side (`list_pending_*`, `mark_*`) raises on corruption
because by then the data is already in the buffer and a silent
swallow would hide a bug rather than a quality issue.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

import sqlalchemy as sa
from sqlalchemy.engine import Engine

from liquid_org.composition.reflector import TopologySuggestion
from liquid_org.feedback.candidate_buffer_schema import (
    STATUS_EXPIRED,
    STATUS_PENDING,
    STATUS_PROMOTED,
    STATUS_REJECTED,
    STATUS_REVIEW_PENDING,
    candidate_talent_proposals,
    candidate_topology_suggestions,
    is_valid_status,
)
from liquid_org.talents.inventor import TalentProposal


@dataclass(frozen=True, kw_only=True)
class BufferedTopologySuggestion:
    """One row of `candidate_topology_suggestions` as a dataclass.

    `payload` is the serialized TopologySuggestion (to_dict output).
    Callers reconstitute it via `TopologySuggestion(**payload)` if
    they need the typed form; the buffer doesn't do that
    automatically because the dataclass shape can evolve under
    `prompt_version` and the buffer must outlive any single version.
    """

    id: int
    run_id: str | None
    source: str
    source_graph_id: str | None
    kind: str
    status: str
    confidence: float | None
    prompt_version: str
    model_id: str
    payload: dict
    rationale: str | None
    promotion_evidence: dict | None
    created_at: datetime
    last_inspected_at: datetime


@dataclass(frozen=True, kw_only=True)
class BufferedTalentProposal:
    """One row of `candidate_talent_proposals` as a dataclass."""

    id: int
    run_id: str | None
    source: str
    proximate_talent_id: str | None
    proposed_talent_id_hint: str | None
    kind: str
    status: str
    confidence: float | None
    prompt_version: str
    model_id: str
    payload: dict
    rationale: str | None
    promotion_evidence: dict | None
    created_at: datetime
    last_inspected_at: datetime


# ---------------------------------------------------------------------------
# Write side
# ---------------------------------------------------------------------------


def put_topology_suggestion(
    engine: Engine,
    suggestion: TopologySuggestion,
    *,
    run_id: str | None = None,
    source: str = "reflector",
    source_graph_id: str | None = None,
) -> int | None:
    """Persist a `TopologySuggestion` to the buffer.

    Returns the new row's `id` on success, or None when the
    suggestion is refused. Refusal cases (conservative-fail):
      - `suggestion.kind == "no_change"` — uninformative, drops on
        the floor; an actionable suggestion was the whole point.
      - `suggestion.confidence` outside [0, 1] — buffer corruption
        (the reflector clamps to [0, 1] but a future caller bypass
        could write out-of-range values).

    The caller does not need to wrap this in try/except — refusal
    is an in-band None signal, not an exception.
    """
    if suggestion.kind == "no_change":
        return None
    if not (0.0 <= suggestion.confidence <= 1.0):
        return None
    payload = suggestion.to_dict()
    with engine.begin() as conn:
        result = conn.execute(
            candidate_topology_suggestions.insert().values(
                run_id=run_id,
                source=source,
                source_graph_id=source_graph_id,
                kind=suggestion.kind,
                status=STATUS_PENDING,
                confidence=suggestion.confidence,
                prompt_version=suggestion.prompt_version,
                model_id=suggestion.model_id,
                payload=payload,
                rationale=suggestion.rationale,
            )
        )
        return int(result.inserted_primary_key[0])


def put_talent_proposal(
    engine: Engine,
    proposal: TalentProposal,
    *,
    run_id: str | None = None,
    source: str = "inventor",
    proximate_talent_id: str | None = None,
    failure_excerpts: tuple[str, ...] | None = None,
) -> int | None:
    """Persist a `TalentProposal` to the buffer.

    Returns the new row's `id` on success, or None when refused.
    Refusal cases:
      - `proposal.kind == "no_change"` — same reasoning as topology.
      - `proposal.confidence` outside [0, 1].
      - `proposal.id_hint` is None (the inventor must propose a
        named talent; an anonymous proposal can't be promoted).

    `failure_excerpts` (v1.3-m6.3.1, Goodhart Sev-1): the cluster's
    failure snippets, stored INTO the payload so the promoter's
    judge gate can see the failures that motivated the proposal.
    Previously the gate read `payload["failure_excerpts"]` which
    `TalentProposal.to_dict()` never emits → it always judged blind
    with "(none provided)".
    """
    if proposal.kind == "no_change":
        return None
    if not (0.0 <= proposal.confidence <= 1.0):
        return None
    if proposal.id_hint is None:
        return None
    payload = proposal.to_dict()
    if failure_excerpts:
        payload["failure_excerpts"] = list(failure_excerpts)
    with engine.begin() as conn:
        result = conn.execute(
            candidate_talent_proposals.insert().values(
                run_id=run_id,
                source=source,
                proximate_talent_id=proximate_talent_id,
                proposed_talent_id_hint=proposal.id_hint,
                kind=proposal.kind,
                status=STATUS_PENDING,
                confidence=proposal.confidence,
                prompt_version=proposal.prompt_version,
                model_id=proposal.model_id,
                payload=payload,
                rationale=proposal.rationale,
            )
        )
        return int(result.inserted_primary_key[0])


# ---------------------------------------------------------------------------
# Read side
# ---------------------------------------------------------------------------


def _row_to_buffered_topology(row: Any) -> BufferedTopologySuggestion:
    return BufferedTopologySuggestion(
        id=row.id,
        run_id=row.run_id,
        source=row.source,
        source_graph_id=row.source_graph_id,
        kind=row.kind,
        status=row.status,
        confidence=row.confidence,
        prompt_version=row.prompt_version,
        model_id=row.model_id,
        payload=row.payload,
        rationale=row.rationale,
        promotion_evidence=row.promotion_evidence,
        created_at=row.created_at,
        last_inspected_at=row.last_inspected_at,
    )


def _row_to_buffered_talent(row: Any) -> BufferedTalentProposal:
    return BufferedTalentProposal(
        id=row.id,
        run_id=row.run_id,
        source=row.source,
        proximate_talent_id=row.proximate_talent_id,
        proposed_talent_id_hint=row.proposed_talent_id_hint,
        kind=row.kind,
        status=row.status,
        confidence=row.confidence,
        prompt_version=row.prompt_version,
        model_id=row.model_id,
        payload=row.payload,
        rationale=row.rationale,
        promotion_evidence=row.promotion_evidence,
        created_at=row.created_at,
        last_inspected_at=row.last_inspected_at,
    )


def list_pending_topology_suggestions(
    engine: Engine, *, limit: int = 50
) -> list[BufferedTopologySuggestion]:
    """Return up to `limit` pending TopologySuggestion rows, oldest
    first (FIFO promotion order). The (status, created_at)
    compound index makes this an O(limit) walk."""
    with engine.connect() as conn:
        rows = conn.execute(
            sa.select(candidate_topology_suggestions)
            .where(candidate_topology_suggestions.c.status == STATUS_PENDING)
            .order_by(candidate_topology_suggestions.c.created_at.asc())
            .limit(limit)
        ).all()
    return [_row_to_buffered_topology(r) for r in rows]


def list_pending_talent_proposals(
    engine: Engine, *, limit: int = 50
) -> list[BufferedTalentProposal]:
    with engine.connect() as conn:
        rows = conn.execute(
            sa.select(candidate_talent_proposals)
            .where(candidate_talent_proposals.c.status == STATUS_PENDING)
            .order_by(candidate_talent_proposals.c.created_at.asc())
            .limit(limit)
        ).all()
    return [_row_to_buffered_talent(r) for r in rows]


def list_review_pending_topology_suggestions(
    engine: Engine, *, limit: int = 50
) -> list[BufferedTopologySuggestion]:
    """v1.3-m6.3: candidates that passed the auto-gate and are
    waiting for an explicit human approve/reject."""
    with engine.connect() as conn:
        rows = conn.execute(
            sa.select(candidate_topology_suggestions)
            .where(
                candidate_topology_suggestions.c.status
                == STATUS_REVIEW_PENDING
            )
            .order_by(candidate_topology_suggestions.c.created_at.asc())
            .limit(limit)
        ).all()
    return [_row_to_buffered_topology(r) for r in rows]


def list_review_pending_talent_proposals(
    engine: Engine, *, limit: int = 50
) -> list[BufferedTalentProposal]:
    """v1.3-m6.3: candidates that passed the auto-gate and are
    waiting for an explicit human approve/reject."""
    with engine.connect() as conn:
        rows = conn.execute(
            sa.select(candidate_talent_proposals)
            .where(
                candidate_talent_proposals.c.status == STATUS_REVIEW_PENDING
            )
            .order_by(candidate_talent_proposals.c.created_at.asc())
            .limit(limit)
        ).all()
    return [_row_to_buffered_talent(r) for r in rows]


def count_by_status_topology(engine: Engine) -> dict[str, int]:
    with engine.connect() as conn:
        rows = conn.execute(
            sa.select(
                candidate_topology_suggestions.c.status,
                sa.func.count().label("n"),
            ).group_by(candidate_topology_suggestions.c.status)
        ).all()
    return {row.status: int(row.n) for row in rows}


def count_by_status_talent(engine: Engine) -> dict[str, int]:
    with engine.connect() as conn:
        rows = conn.execute(
            sa.select(
                candidate_talent_proposals.c.status,
                sa.func.count().label("n"),
            ).group_by(candidate_talent_proposals.c.status)
        ).all()
    return {row.status: int(row.n) for row in rows}


# ---------------------------------------------------------------------------
# Status transitions
# ---------------------------------------------------------------------------


def _mark_status(
    engine: Engine,
    table: sa.Table,
    *,
    row_id: int,
    new_status: str,
    promotion_evidence: dict | None = None,
    expected_statuses: tuple[str, ...] | None = None,
) -> bool:
    """Shared lifecycle-transition helper. Returns True iff a row
    was updated (False if the id doesn't exist OR the new status is
    invalid). Caller-facing functions wrap this with named
    arguments for readability + so the public API stays narrow.

    `expected_statuses` (v1.3-m6.3.1, compounding Sev-1): when set,
    the UPDATE only fires if the row's CURRENT status is in the set.
    This makes the transition a compare-and-set: a concurrent writer
    that already moved the row out of the expected state causes this
    call to touch 0 rows and return False, instead of blindly
    overwriting a finalized status (the approve-races-reject hazard
    where a live talent ended up with a `rejected` provenance row).
    """
    if not is_valid_status(new_status):
        return False
    now = datetime.now(UTC).replace(tzinfo=None)
    values: dict = {"status": new_status, "last_inspected_at": now}
    if promotion_evidence is not None:
        values["promotion_evidence"] = promotion_evidence
    stmt = table.update().where(table.c.id == row_id)
    if expected_statuses is not None:
        stmt = stmt.where(table.c.status.in_(list(expected_statuses)))
    stmt = stmt.values(**values)
    with engine.begin() as conn:
        result = conn.execute(stmt)
        return result.rowcount > 0


def mark_topology_promoted(
    engine: Engine, row_id: int, *, evidence: dict,
    expected_statuses: tuple[str, ...] | None = None,
) -> bool:
    return _mark_status(
        engine,
        candidate_topology_suggestions,
        row_id=row_id,
        new_status=STATUS_PROMOTED,
        promotion_evidence=evidence,
        expected_statuses=expected_statuses,
    )


def mark_topology_rejected(
    engine: Engine, row_id: int, *, evidence: dict,
    expected_statuses: tuple[str, ...] | None = None,
) -> bool:
    return _mark_status(
        engine,
        candidate_topology_suggestions,
        row_id=row_id,
        new_status=STATUS_REJECTED,
        promotion_evidence=evidence,
        expected_statuses=expected_statuses,
    )


def mark_topology_expired(
    engine: Engine, row_id: int,
    expected_statuses: tuple[str, ...] | None = None,
) -> bool:
    return _mark_status(
        engine,
        candidate_topology_suggestions,
        row_id=row_id,
        new_status=STATUS_EXPIRED,
        expected_statuses=expected_statuses,
    )


def mark_talent_promoted(
    engine: Engine, row_id: int, *, evidence: dict,
    expected_statuses: tuple[str, ...] | None = None,
) -> bool:
    return _mark_status(
        engine,
        candidate_talent_proposals,
        row_id=row_id,
        new_status=STATUS_PROMOTED,
        promotion_evidence=evidence,
        expected_statuses=expected_statuses,
    )


def mark_talent_rejected(
    engine: Engine, row_id: int, *, evidence: dict,
    expected_statuses: tuple[str, ...] | None = None,
) -> bool:
    return _mark_status(
        engine,
        candidate_talent_proposals,
        row_id=row_id,
        new_status=STATUS_REJECTED,
        promotion_evidence=evidence,
        expected_statuses=expected_statuses,
    )


def mark_talent_expired(
    engine: Engine, row_id: int,
    expected_statuses: tuple[str, ...] | None = None,
) -> bool:
    return _mark_status(
        engine,
        candidate_talent_proposals,
        row_id=row_id,
        new_status=STATUS_EXPIRED,
        expected_statuses=expected_statuses,
    )


def mark_topology_review_pending(
    engine: Engine, row_id: int, *, evidence: dict
) -> bool:
    """v1.3-m6.3: gate-passed candidate is awaiting human approve/reject.
    Preserves gate evidence in `promotion_evidence` so the reviewer
    sees what the auto-gate thought."""
    return _mark_status(
        engine,
        candidate_topology_suggestions,
        row_id=row_id,
        new_status=STATUS_REVIEW_PENDING,
        promotion_evidence=evidence,
    )


def mark_talent_review_pending(
    engine: Engine, row_id: int, *, evidence: dict
) -> bool:
    """v1.3-m6.3: see `mark_topology_review_pending`."""
    return _mark_status(
        engine,
        candidate_talent_proposals,
        row_id=row_id,
        new_status=STATUS_REVIEW_PENDING,
        promotion_evidence=evidence,
    )


__all__ = [
    "BufferedTalentProposal",
    "BufferedTopologySuggestion",
    "count_by_status_talent",
    "count_by_status_topology",
    "list_pending_talent_proposals",
    "list_pending_topology_suggestions",
    "list_review_pending_talent_proposals",
    "list_review_pending_topology_suggestions",
    "mark_talent_expired",
    "mark_talent_promoted",
    "mark_talent_rejected",
    "mark_talent_review_pending",
    "mark_topology_expired",
    "mark_topology_promoted",
    "mark_topology_rejected",
    "mark_topology_review_pending",
    "put_talent_proposal",
    "put_topology_suggestion",
]
