"""v1.3-m1 — Tests for candidate_buffer + its schema."""

from __future__ import annotations

import pytest

from liquid_org.composition.reflector import TopologySuggestion
from liquid_org.feedback.candidate_buffer import (
    BufferedTalentProposal,
    BufferedTopologySuggestion,
    count_by_status_talent,
    count_by_status_topology,
    list_pending_talent_proposals,
    list_pending_topology_suggestions,
    list_review_pending_talent_proposals,
    list_review_pending_topology_suggestions,
    mark_talent_promoted,
    mark_talent_rejected,
    mark_talent_review_pending,
    mark_topology_expired,
    mark_topology_promoted,
    mark_topology_rejected,
    mark_topology_review_pending,
    put_talent_proposal,
    put_topology_suggestion,
)
from liquid_org.feedback.candidate_buffer_schema import (
    STATUS_EXPIRED,
    STATUS_PENDING,
    STATUS_PROMOTED,
    STATUS_REJECTED,
    STATUS_REVIEW_PENDING,
    is_valid_status,
)
from liquid_org.store.db import create_all, make_engine
from liquid_org.talents.inventor import TalentProposal


@pytest.fixture
def engine():
    e = make_engine("sqlite:///:memory:")
    create_all(e)
    return e


def _good_suggestion() -> TopologySuggestion:
    return TopologySuggestion(
        kind="add_edge",
        src="proposer",
        dst="reader",
        pattern="feedback",
        rationale="proposer kept asking reader for context mid-stream",
        confidence=0.8,
    )


def _good_proposal() -> TalentProposal:
    return TalentProposal(
        kind="propose",
        id_hint="t-async-debugger",
        persona_prompt=(
            "You debug Python async-IO failures. Given a traceback "
            "plus the failing coroutine source, identify the most "
            "likely root cause (gather/wait_for misuse, task leak, "
            "cancellation bug). Output JSON: "
            "{root_cause, evidence, suggested_fix}."
        ),
        tools=("read_file", "run_pytest"),
        model_preference="claude-opus-4-7",
        tags=("v1.1-invented", "debugger"),
        rationale="cluster of asyncio.gather failures with no existing match",
        confidence=0.75,
    )


# ---------------------------------------------------------------------------
# Schema helpers
# ---------------------------------------------------------------------------


def test_is_valid_status_accepts_only_known_statuses():
    for s in (
        STATUS_PENDING,
        STATUS_REVIEW_PENDING,
        STATUS_PROMOTED,
        STATUS_REJECTED,
        STATUS_EXPIRED,
    ):
        assert is_valid_status(s)
    for s in ("PENDING", "approved", "", "delete"):
        assert not is_valid_status(s)


def test_tables_created_by_create_all(engine):
    """create_all + the schema module's table registration must
    co-create both candidate tables. Without this nothing else in
    the suite works."""
    from sqlalchemy import inspect

    names = set(inspect(engine).get_table_names())
    assert "candidate_topology_suggestions" in names
    assert "candidate_talent_proposals" in names


# ---------------------------------------------------------------------------
# put_topology_suggestion
# ---------------------------------------------------------------------------


def test_put_topology_suggestion_persists_and_returns_id(engine):
    row_id = put_topology_suggestion(
        engine,
        _good_suggestion(),
        run_id="run-abc",
        source_graph_id="graph-xyz",
    )
    assert isinstance(row_id, int)
    assert row_id > 0


def test_put_topology_suggestion_refuses_no_change(engine):
    """no_change suggestions are uninformative — the whole point
    was an actionable edit. Drop on the floor (return None) instead
    of polluting the buffer."""
    no_change = TopologySuggestion(
        kind="no_change",
        src=None,
        dst=None,
        pattern=None,
        rationale="nothing notable",
        confidence=0.0,
    )
    assert put_topology_suggestion(engine, no_change) is None
    assert count_by_status_topology(engine).get(STATUS_PENDING, 0) == 0


def test_put_topology_suggestion_refuses_out_of_range_confidence(engine):
    bad = TopologySuggestion(
        kind="add_edge",
        src="a",
        dst="b",
        pattern="handoff",
        rationale="...",
        confidence=1.5,  # out of [0, 1]
    )
    assert put_topology_suggestion(engine, bad) is None
    bad2 = TopologySuggestion(
        kind="add_edge",
        src="a",
        dst="b",
        pattern="handoff",
        rationale="...",
        confidence=-0.1,
    )
    assert put_topology_suggestion(engine, bad2) is None


def test_put_topology_suggestion_records_provenance(engine):
    """prompt_version + model_id + payload (full to_dict) must be
    persisted — that's the v1.0 M2.1 provenance contract the
    promoter relies on."""
    s = _good_suggestion()
    row_id = put_topology_suggestion(engine, s)
    assert row_id is not None
    pending = list_pending_topology_suggestions(engine)
    assert len(pending) == 1
    row = pending[0]
    assert row.prompt_version == s.prompt_version
    assert row.model_id == s.model_id
    assert row.payload["kind"] == "add_edge"
    assert row.payload["src"] == "proposer"


# ---------------------------------------------------------------------------
# put_talent_proposal
# ---------------------------------------------------------------------------


def test_put_talent_proposal_persists_and_returns_id(engine):
    row_id = put_talent_proposal(
        engine,
        _good_proposal(),
        run_id="run-1",
        proximate_talent_id="t-test-runner",
    )
    assert isinstance(row_id, int)


def test_put_talent_proposal_refuses_no_change(engine):
    no_change = TalentProposal(
        kind="no_change",
        id_hint=None,
        persona_prompt=None,
        tools=None,
        model_preference=None,
        tags=None,
        rationale="no gap identified",
        confidence=0.0,
    )
    assert put_talent_proposal(engine, no_change) is None


def test_put_talent_proposal_refuses_anonymous_proposal(engine):
    """A proposal with id_hint=None can't be promoted — there's
    nothing to name it as in SEED_TALENTS — so refuse at buffer
    time rather than discover the failure at promotion."""
    p = TalentProposal(
        kind="propose",
        id_hint=None,
        persona_prompt="long enough prompt body to pass the 80-char drift guard yes really" * 2,
        tools=("read_file",),
        model_preference="claude-opus-4-7",
        tags=("v1.1-invented",),
        rationale="rationale",
        confidence=0.5,
    )
    assert put_talent_proposal(engine, p) is None


def test_put_talent_proposal_refuses_out_of_range_confidence(engine):
    p = _good_proposal()
    bad = TalentProposal(
        kind="propose",
        id_hint=p.id_hint,
        persona_prompt=p.persona_prompt,
        tools=p.tools,
        model_preference=p.model_preference,
        tags=p.tags,
        rationale=p.rationale,
        confidence=1.5,
    )
    assert put_talent_proposal(engine, bad) is None


# ---------------------------------------------------------------------------
# Read side
# ---------------------------------------------------------------------------


def test_list_pending_returns_oldest_first(engine):
    """FIFO ordering — the promoter walks oldest pending first so
    suggestions don't pile up indefinitely. Verifies the
    (status, created_at) index is being used correctly."""
    import time

    for i in range(3):
        s = TopologySuggestion(
            kind="add_edge",
            src=f"src{i}",
            dst=f"dst{i}",
            pattern="handoff",
            rationale=f"reason {i}",
            confidence=0.5,
        )
        put_topology_suggestion(engine, s)
        time.sleep(0.01)  # ensure distinct created_at
    rows = list_pending_topology_suggestions(engine, limit=10)
    assert len(rows) == 3
    # Oldest first → src indexes ascending
    assert [r.payload["src"] for r in rows] == ["src0", "src1", "src2"]


def test_list_pending_respects_limit(engine):
    for i in range(5):
        put_topology_suggestion(
            engine,
            TopologySuggestion(
                kind="add_edge",
                src=f"s{i}",
                dst=f"d{i}",
                pattern="handoff",
                rationale="...",
                confidence=0.5,
            ),
        )
    rows = list_pending_topology_suggestions(engine, limit=2)
    assert len(rows) == 2


def test_list_pending_excludes_non_pending_statuses(engine):
    row_id = put_topology_suggestion(engine, _good_suggestion())
    # Move it out of pending
    mark_topology_promoted(engine, row_id, evidence={"score": 1.0})
    assert list_pending_topology_suggestions(engine) == []
    counts = count_by_status_topology(engine)
    assert counts.get(STATUS_PROMOTED) == 1
    assert counts.get(STATUS_PENDING, 0) == 0


def test_count_by_status_groups_correctly(engine):
    ids = [
        put_topology_suggestion(engine, _good_suggestion()) for _ in range(3)
    ]
    mark_topology_promoted(engine, ids[0], evidence={})
    mark_topology_rejected(engine, ids[1], evidence={})
    # ids[2] stays pending
    counts = count_by_status_topology(engine)
    assert counts.get(STATUS_PENDING) == 1
    assert counts.get(STATUS_PROMOTED) == 1
    assert counts.get(STATUS_REJECTED) == 1


# ---------------------------------------------------------------------------
# Status transitions
# ---------------------------------------------------------------------------


def test_mark_topology_promoted_writes_evidence(engine):
    row_id = put_topology_suggestion(engine, _good_suggestion())
    evidence = {"judge_p": 0.04, "n_tasks": 12}
    assert mark_topology_promoted(engine, row_id, evidence=evidence) is True
    rows = list_pending_topology_suggestions(engine)
    assert rows == []  # no longer pending
    # Re-fetch directly
    from sqlalchemy import select

    from liquid_org.feedback.candidate_buffer_schema import (
        candidate_topology_suggestions,
    )

    with engine.connect() as conn:
        row = conn.execute(
            select(candidate_topology_suggestions).where(
                candidate_topology_suggestions.c.id == row_id
            )
        ).one()
    assert row.status == STATUS_PROMOTED
    assert row.promotion_evidence == evidence


def test_mark_topology_rejected_and_expired(engine):
    row_id1 = put_topology_suggestion(engine, _good_suggestion())
    row_id2 = put_topology_suggestion(engine, _good_suggestion())
    assert mark_topology_rejected(
        engine, row_id1, evidence={"reason": "underperforms"}
    )
    assert mark_topology_expired(engine, row_id2)
    counts = count_by_status_topology(engine)
    assert counts.get(STATUS_REJECTED) == 1
    assert counts.get(STATUS_EXPIRED) == 1


def test_mark_returns_false_for_unknown_id(engine):
    assert (
        mark_topology_promoted(engine, 999_999, evidence={}) is False
    )


def test_mark_talent_promoted_and_rejected(engine):
    row_id1 = put_talent_proposal(engine, _good_proposal())
    row_id2 = put_talent_proposal(engine, _good_proposal())
    assert mark_talent_promoted(engine, row_id1, evidence={"score": 0.9})
    assert mark_talent_rejected(
        engine, row_id2, evidence={"reason": "duplicate of t-test-runner"}
    )
    counts = count_by_status_talent(engine)
    assert counts.get(STATUS_PROMOTED) == 1
    assert counts.get(STATUS_REJECTED) == 1
    assert list_pending_talent_proposals(engine) == []


# ---------------------------------------------------------------------------
# v1.3-m6.3 — review_pending transitions
# ---------------------------------------------------------------------------


def test_mark_topology_review_pending_moves_off_pending_list(engine):
    row_id = put_topology_suggestion(engine, _good_suggestion())
    assert mark_topology_review_pending(
        engine, row_id, evidence={"gate": "structural_ok"}
    )
    # No longer pending.
    assert list_pending_topology_suggestions(engine) == []
    # But surfaces in the new review-pending list.
    review = list_review_pending_topology_suggestions(engine)
    assert len(review) == 1
    assert review[0].id == row_id
    assert review[0].promotion_evidence == {"gate": "structural_ok"}
    counts = count_by_status_topology(engine)
    assert counts.get(STATUS_REVIEW_PENDING) == 1
    assert STATUS_PENDING not in counts


def test_mark_talent_review_pending_moves_off_pending_list(engine):
    row_id = put_talent_proposal(engine, _good_proposal())
    assert mark_talent_review_pending(
        engine, row_id, evidence={"judge_decision": True, "judge_score": 0.85}
    )
    assert list_pending_talent_proposals(engine) == []
    review = list_review_pending_talent_proposals(engine)
    assert len(review) == 1
    assert review[0].id == row_id
    assert review[0].promotion_evidence == {
        "judge_decision": True, "judge_score": 0.85,
    }


def test_review_pending_to_promoted_or_rejected(engine):
    # Lifecycle smoke: review_pending → promoted (human approve) AND
    # review_pending → rejected (human reject) are both legal.
    approve_id = put_talent_proposal(engine, _good_proposal())
    reject_id = put_talent_proposal(engine, _good_proposal())
    mark_talent_review_pending(engine, approve_id, evidence={"gate": "ok"})
    mark_talent_review_pending(engine, reject_id, evidence={"gate": "ok"})
    assert mark_talent_promoted(
        engine, approve_id, evidence={"approver": "human", "decision": True}
    )
    assert mark_talent_rejected(
        engine, reject_id, evidence={"approver": "human", "decision": False}
    )
    counts = count_by_status_talent(engine)
    assert counts.get(STATUS_PROMOTED) == 1
    assert counts.get(STATUS_REJECTED) == 1
    assert counts.get(STATUS_REVIEW_PENDING) is None


def test_review_pending_list_respects_limit_and_fifo(engine):
    # 3 review_pending rows; limit=2 returns oldest 2.
    ids = [
        put_talent_proposal(engine, _good_proposal()) for _ in range(3)
    ]
    for rid in ids:
        mark_talent_review_pending(engine, rid, evidence={"gate": "ok"})
    out = list_review_pending_talent_proposals(engine, limit=2)
    assert [r.id for r in out] == ids[:2]


def test_buffered_dataclasses_are_frozen():
    """frozen+kw_only precedent matches the rest of v1.1+ types
    (PickerDecision, ClassificationResult, MutationResult,
    TopologySuggestion, TalentProposal)."""
    with pytest.raises((AttributeError, TypeError)):
        b = BufferedTopologySuggestion(
            id=1,
            run_id=None,
            source="reflector",
            source_graph_id=None,
            kind="add_edge",
            status=STATUS_PENDING,
            confidence=0.5,
            prompt_version="v1",
            model_id="x",
            payload={},
            rationale=None,
            promotion_evidence=None,
            created_at=__import__("datetime").datetime.now(__import__("datetime").UTC),
            last_inspected_at=__import__("datetime").datetime.now(__import__("datetime").UTC),
        )
        b.kind = "remove_edge"  # type: ignore[misc]
    with pytest.raises((AttributeError, TypeError)):
        b2 = BufferedTalentProposal(
            id=1,
            run_id=None,
            source="inventor",
            proximate_talent_id=None,
            proposed_talent_id_hint="t-x",
            kind="propose",
            status=STATUS_PENDING,
            confidence=0.5,
            prompt_version="v1",
            model_id="x",
            payload={},
            rationale=None,
            promotion_evidence=None,
            created_at=__import__("datetime").datetime.now(__import__("datetime").UTC),
            last_inspected_at=__import__("datetime").datetime.now(__import__("datetime").UTC),
        )
        b2.kind = "no_change"  # type: ignore[misc]
