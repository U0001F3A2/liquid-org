"""v1.3-m4 — Tests for promoter (judge-gated atomic swap).

Uses fake JudgeVerdict via a stub LLMCaller injected into judge_diff.
Tests cover:
  - Lifecycle pre-pass runs (or is skippable)
  - Snapshot taken before any write (or skippable in test fixtures)
  - Topology structural gate: pass/fail surface
  - Talent judge gate: pass → atomic insert; fail → mark_rejected
  - Talent id collision against live talents table → rejected with
    insert_succeeded=False evidence
  - Atomic insert handles bad payloads gracefully (no partial inserts)
  - PromotionRun counts methods return correct totals
  - dry_run path: lifecycle runs, no writes, no snapshot
  - skip_snapshot path: lifecycle runs, promotion proceeds, no snapshot
  - Snapshot failure → abort with reason, no writes attempted
  - Provenance: promotion_evidence dict has all required fields
"""

from __future__ import annotations

from pathlib import Path

import pytest
import sqlalchemy as sa

from liquid_org.composition.reflector import TopologySuggestion
from liquid_org.feedback.candidate_buffer import (
    count_by_status_talent,
    count_by_status_topology,
    put_talent_proposal,
    put_topology_suggestion,
)
from liquid_org.feedback.candidate_buffer_schema import (
    STATUS_PENDING,
    STATUS_PROMOTED,
    STATUS_REJECTED,
    STATUS_REVIEW_PENDING,
)
from liquid_org.feedback.promoter import (
    PromotionResult,
    PromotionRun,
    approve_review_pending_talent,
    approve_review_pending_topology,
    reject_review_pending_talent,
    reject_review_pending_topology,
    run_promotion_pass,
)
from liquid_org.store.db import create_all, make_engine
from liquid_org.talents.schema import talents
from liquid_org.talents.inventor import TalentProposal


@pytest.fixture
def engine(tmp_path: Path):
    db_path = tmp_path / "test.db"
    e = make_engine(f"sqlite:///{db_path}")
    create_all(e)
    return e, db_path


def _topology_suggestion(src: str = "a", dst: str = "b") -> TopologySuggestion:
    return TopologySuggestion(
        kind="add_edge",
        src=src,
        dst=dst,
        pattern="handoff",
        rationale="useful feedback edge observed in trace",
        confidence=0.8,
    )


def _talent_proposal(id_hint: str = "t-new-talent") -> TalentProposal:
    return TalentProposal(
        kind="propose",
        id_hint=id_hint,
        persona_prompt=(
            "You are a specialist analyst. Given a structured input, "
            "produce a JSON report with key findings + a confidence "
            "score. You do NOT make recommendations beyond the data. "
            "This persona is intended to fill a gap in the current "
            "talent roster identified by failure clustering."
        ),
        tools=("read_file",),
        model_preference="claude-opus-4-7",
        tags=("v1.1-invented", "specialist"),
        rationale="cluster of failures on structured-input parsing",
        confidence=0.85,
    )


def _stub_judge_yes():
    """Judge that always accepts. Used to verify the promotion path
    works end-to-end when the gate passes."""

    def caller(prompt: str, **kwargs):
        return (
            '{"decision": true, "confidence": 0.9, '
            '"reason": "stub judge always accepts"}'
        )

    caller.model = "stub-yes"
    return caller


def _stub_judge_no():
    """Judge that always rejects."""

    def caller(prompt: str, **kwargs):
        return (
            '{"decision": false, "confidence": 0.9, '
            '"reason": "stub judge always rejects"}'
        )

    caller.model = "stub-no"
    return caller


# ---------------------------------------------------------------------------
# Topology structural gate
# ---------------------------------------------------------------------------


def test_topology_gate_passes_on_valid_suggestion(engine):
    e, db_path = engine
    put_topology_suggestion(e, _topology_suggestion())
    run = run_promotion_pass(
        e, db_path=db_path, skip_snapshot=True, judge_client=_stub_judge_yes()
    )
    assert run.aborted is False
    assert run.n_topology_promoted() == 1
    assert run.n_topology_rejected() == 0
    counts = count_by_status_topology(e)
    assert counts.get(STATUS_PROMOTED) == 1


def test_topology_gate_rejects_invalid_pattern(engine):
    """Reflector should never produce an invalid pattern (parser
    drift-guards against it) but the promoter's structural gate
    catches it as defense in depth."""
    e, db_path = engine
    # Sneak in an invalid pattern by going around put_topology_suggestion's
    # validation: directly insert with raw SQL.
    from liquid_org.feedback.candidate_buffer_schema import (
        candidate_topology_suggestions,
    )

    with e.begin() as conn:
        conn.execute(
            candidate_topology_suggestions.insert().values(
                source="reflector",
                kind="add_edge",
                confidence=0.5,
                prompt_version="v1",
                model_id="x",
                payload={
                    "kind": "add_edge",
                    "src": "a",
                    "dst": "b",
                    "pattern": "completely_invalid_pattern",
                },
                rationale="...",
            )
        )
    run = run_promotion_pass(
        e, db_path=db_path, skip_snapshot=True, judge_client=_stub_judge_yes()
    )
    assert run.n_topology_promoted() == 0
    assert run.n_topology_rejected() == 1
    counts = count_by_status_topology(e)
    assert counts.get(STATUS_REJECTED) == 1


# ---------------------------------------------------------------------------
# Talent judge gate
# ---------------------------------------------------------------------------


def test_talent_gate_passes_inserts_into_live_talents(engine):
    e, db_path = engine
    put_talent_proposal(e, _talent_proposal())
    run = run_promotion_pass(
        e, db_path=db_path, skip_snapshot=True, judge_client=_stub_judge_yes()
    )
    assert run.n_talent_promoted() == 1
    # Verify the talent actually landed in the live table
    with e.connect() as conn:
        row = conn.execute(
            sa.select(talents).where(talents.c.id == "t-new-talent")
        ).one_or_none()
    assert row is not None
    assert row.persona_prompt.startswith("You are a specialist analyst.")
    assert row.model_preference == "claude-opus-4-7"
    counts = count_by_status_talent(e)
    assert counts.get(STATUS_PROMOTED) == 1


def test_talent_gate_rejects_marks_rejected_no_insert(engine):
    e, db_path = engine
    put_talent_proposal(e, _talent_proposal())
    run = run_promotion_pass(
        e, db_path=db_path, skip_snapshot=True, judge_client=_stub_judge_no()
    )
    assert run.n_talent_promoted() == 0
    assert run.n_talent_rejected() == 1
    # Live table unchanged
    with e.connect() as conn:
        row = conn.execute(
            sa.select(talents).where(talents.c.id == "t-new-talent")
        ).one_or_none()
    assert row is None
    counts = count_by_status_talent(e)
    assert counts.get(STATUS_REJECTED) == 1


def test_talent_id_collision_against_live_talents_rejected(engine):
    """If a TalentProposal's id_hint collides with an already-live
    talent, the insert fails on IntegrityError and the promoter
    marks the candidate as rejected with insert_succeeded=False."""
    e, db_path = engine
    # Seed the live talents table with a row that will collide
    with e.begin() as conn:
        conn.execute(
            talents.insert().values(
                id="t-new-talent",
                persona_prompt="existing persona",
                tools=[],
                model_preference="claude-opus-4-7",
                performance_history=[],
                tags=["seed"],
                archived=False,
            )
        )
    put_talent_proposal(e, _talent_proposal(id_hint="t-new-talent"))
    run = run_promotion_pass(
        e, db_path=db_path, skip_snapshot=True, judge_client=_stub_judge_yes()
    )
    assert run.n_talent_promoted() == 0
    assert run.n_talent_rejected() == 1
    result = run.talent_results[0]
    assert result.evidence.get("insert_succeeded") is False
    assert "collision" in result.evidence.get("insert_reason", "")


# ---------------------------------------------------------------------------
# Snapshot behavior
# ---------------------------------------------------------------------------


def test_snapshot_taken_when_not_skipped(engine, tmp_path):
    e, db_path = engine
    snapshot_dir = tmp_path / "snaps"
    put_topology_suggestion(e, _topology_suggestion())
    run = run_promotion_pass(
        e,
        db_path=db_path,
        snapshot_dir=snapshot_dir,
        judge_client=_stub_judge_yes(),
    )
    assert run.snapshot is not None
    assert run.snapshot.archive_path.exists()


def test_snapshot_failure_aborts_pass_no_writes(engine, tmp_path):
    """If the snapshot can't be taken (e.g. invalid db_path), the
    promoter MUST abort without writing — the snapshot is the
    rollback safety net."""
    e, _ = engine
    bad_path = tmp_path / "nonexistent.db"
    put_topology_suggestion(e, _topology_suggestion())
    put_talent_proposal(e, _talent_proposal())
    run = run_promotion_pass(
        e,
        db_path=bad_path,  # doesn't exist → snapshot raises
        snapshot_dir=tmp_path / "snaps",
        judge_client=_stub_judge_yes(),
    )
    assert run.aborted is True
    assert "snapshot failed" in run.abort_reason
    # No promotion attempts → buffer still pending
    counts_t = count_by_status_topology(e)
    counts_l = count_by_status_talent(e)
    assert counts_t.get(STATUS_PENDING) == 1
    assert counts_l.get(STATUS_PENDING) == 1


def test_skip_snapshot_for_test_fixtures(engine):
    e, db_path = engine
    put_topology_suggestion(e, _topology_suggestion())
    run = run_promotion_pass(
        e, db_path=db_path, skip_snapshot=True, judge_client=_stub_judge_yes()
    )
    assert run.snapshot is None
    assert run.aborted is False
    assert run.n_topology_promoted() == 1


# ---------------------------------------------------------------------------
# Dry-run + skip_lifecycle
# ---------------------------------------------------------------------------


def test_dry_run_no_writes_no_snapshot(engine):
    e, db_path = engine
    put_topology_suggestion(e, _topology_suggestion())
    put_talent_proposal(e, _talent_proposal())
    run = run_promotion_pass(
        e,
        db_path=db_path,
        dry_run=True,
        judge_client=_stub_judge_yes(),
    )
    assert run.snapshot is None
    assert run.aborted is False
    assert run.abort_reason == "dry_run"
    assert run.topology_results == ()
    assert run.talent_results == ()
    # Lifecycle ran (it's idempotent + cheap)
    assert run.lifecycle_summary is not None
    # Buffer untouched
    counts = count_by_status_topology(e)
    assert counts.get(STATUS_PENDING) == 1


def test_skip_lifecycle_does_not_call_apply_all(engine):
    e, db_path = engine
    put_topology_suggestion(e, _topology_suggestion())
    run = run_promotion_pass(
        e,
        db_path=db_path,
        skip_snapshot=True,
        skip_lifecycle=True,
        judge_client=_stub_judge_yes(),
    )
    assert run.lifecycle_summary is None
    # Promotion still proceeds
    assert run.n_topology_promoted() == 1


# ---------------------------------------------------------------------------
# Provenance
# ---------------------------------------------------------------------------


def test_promotion_evidence_has_required_fields_for_talent(engine):
    e, db_path = engine
    put_talent_proposal(e, _talent_proposal())
    run = run_promotion_pass(
        e, db_path=db_path, skip_snapshot=True, judge_client=_stub_judge_yes()
    )
    result = run.talent_results[0]
    ev = result.evidence
    # Provenance keys mirror v1.0 M2.1 / v1.2-m2
    for k in (
        "gate",
        "gate_verdict_decision",
        "gate_verdict_confidence",
        "gate_verdict_reason",
        "gate_prompt_version",
        "promoter_run_id",
        "snapshot_id",  # None here since skip_snapshot=True
        "gate_wall_time_s",
        "insert_attempted",
        "insert_succeeded",
        "insert_reason",
    ):
        assert k in ev, f"missing key {k!r} in evidence"


def test_promotion_run_counts_aggregate_correctly(engine):
    e, db_path = engine
    put_talent_proposal(e, _talent_proposal(id_hint="t-a"))
    put_talent_proposal(e, _talent_proposal(id_hint="t-b"))
    put_topology_suggestion(e, _topology_suggestion(src="x", dst="y"))
    run = run_promotion_pass(
        e, db_path=db_path, skip_snapshot=True, judge_client=_stub_judge_yes()
    )
    assert run.n_talent_promoted() == 2
    assert run.n_topology_promoted() == 1


def test_promotion_result_dataclass_is_frozen():
    r = PromotionResult(
        candidate_id=1,
        candidate_kind="topology",
        decision=True,
        reason="ok",
        evidence={},
        wall_time_s=0.0,
    )
    with pytest.raises((AttributeError, TypeError)):
        r.decision = False  # type: ignore[misc]


def test_promotion_run_dataclass_is_frozen():
    from datetime import UTC, datetime

    now = datetime.now(UTC).replace(tzinfo=None)
    r = PromotionRun(
        promoter_run_id="abc",
        started_at=now,
        ended_at=now,
        lifecycle_summary=None,
        snapshot=None,
    )
    with pytest.raises((AttributeError, TypeError)):
        r.aborted = True  # type: ignore[misc]


# ---------------------------------------------------------------------------
# v1.3-m6.3 — human_review_required path
# ---------------------------------------------------------------------------


def test_topology_gate_pass_defers_to_review_when_human_required(engine):
    e, db_path = engine
    put_topology_suggestion(e, _topology_suggestion())
    run = run_promotion_pass(
        e, db_path=db_path, skip_snapshot=True,
        judge_client=_stub_judge_yes(),
        human_review_required=True,
    )
    assert run.aborted is False
    # decision-True count is 0 because nothing was merged into live state.
    assert run.n_topology_promoted() == 0
    assert run.n_topology_rejected() == 0
    assert run.n_topology_deferred() == 1
    counts = count_by_status_topology(e)
    assert counts.get(STATUS_REVIEW_PENDING) == 1
    assert counts.get(STATUS_PROMOTED) is None


def test_topology_gate_fail_still_rejects_under_human_required(engine):
    # Failed gates SHOULD still go to rejected directly — no point
    # asking a human to re-review what the structural gate refused.
    e, db_path = engine
    from liquid_org.feedback.candidate_buffer_schema import (
        candidate_topology_suggestions,
    )
    with e.begin() as conn:
        conn.execute(
            candidate_topology_suggestions.insert().values(
                source="reflector", kind="add_edge", confidence=0.5,
                prompt_version="v1", model_id="x",
                payload={
                    "kind": "add_edge", "src": "a", "dst": "b",
                    "pattern": "completely_invalid_pattern",
                },
            )
        )
    run = run_promotion_pass(
        e, db_path=db_path, skip_snapshot=True,
        judge_client=_stub_judge_yes(),
        human_review_required=True,
    )
    assert run.n_topology_promoted() == 0
    assert run.n_topology_rejected() == 1
    assert run.n_topology_deferred() == 0


def test_talent_gate_pass_defers_to_review_when_human_required(engine):
    e, db_path = engine
    put_talent_proposal(e, _talent_proposal("t-deferred-1"))
    run = run_promotion_pass(
        e, db_path=db_path, skip_snapshot=True,
        judge_client=_stub_judge_yes(),
        human_review_required=True,
    )
    # No live insert happened.
    with e.connect() as conn:
        live = conn.execute(
            sa.select(talents).where(talents.c.id == "t-deferred-1")
        ).first()
    assert live is None, (
        "human_review_required=True should NOT insert into live talents"
    )
    assert run.n_talent_promoted() == 0
    assert run.n_talent_rejected() == 0
    assert run.n_talent_deferred() == 1
    counts = count_by_status_talent(e)
    assert counts.get(STATUS_REVIEW_PENDING) == 1


def test_talent_gate_fail_still_rejects_under_human_required(engine):
    e, db_path = engine
    put_talent_proposal(e, _talent_proposal("t-doomed"))
    run = run_promotion_pass(
        e, db_path=db_path, skip_snapshot=True,
        judge_client=_stub_judge_no(),
        human_review_required=True,
    )
    assert run.n_talent_promoted() == 0
    assert run.n_talent_rejected() == 1
    assert run.n_talent_deferred() == 0


def test_approve_review_pending_talent_inserts_into_live(engine):
    e, db_path = engine
    put_talent_proposal(e, _talent_proposal("t-approve-1"))
    run = run_promotion_pass(
        e, db_path=db_path, skip_snapshot=True,
        judge_client=_stub_judge_yes(),
        human_review_required=True,
    )
    deferred = [r for r in run.talent_results if r.deferred_to_review]
    assert len(deferred) == 1
    row_id = deferred[0].candidate_id

    result = approve_review_pending_talent(e, row_id, approver="alice")
    assert result.decision is True
    assert "atomic insert succeeded" in result.reason

    # Live talent now exists.
    with e.connect() as conn:
        live = conn.execute(
            sa.select(talents).where(talents.c.id == "t-approve-1")
        ).first()
    assert live is not None
    counts = count_by_status_talent(e)
    assert counts.get(STATUS_PROMOTED) == 1
    assert counts.get(STATUS_REVIEW_PENDING) is None


def test_approve_with_db_path_takes_snapshot(engine, tmp_path):
    # v1.3-m6.3.1 (rollback Sev-1): approve must snapshot before the
    # live insert when db_path is provided, and record the snapshot
    # id in the evidence.
    e, db_path = engine
    put_talent_proposal(e, _talent_proposal("t-snap-approve"))
    run = run_promotion_pass(
        e, db_path=db_path, skip_snapshot=True,
        judge_client=_stub_judge_yes(), human_review_required=True,
    )
    row_id = next(
        r.candidate_id for r in run.talent_results if r.deferred_to_review
    )
    snap_dir = tmp_path / "snaps"
    result = approve_review_pending_talent(
        e, row_id, db_path=db_path, snapshot_dir=snap_dir,
    )
    assert result.decision is True
    assert "pre_approve_snapshot_id" in result.evidence
    # A snapshot artifact was actually written.
    assert snap_dir.exists()
    assert any(snap_dir.iterdir())


def test_approve_refuses_non_review_pending_row(engine):
    e, db_path = engine
    row_id = put_talent_proposal(e, _talent_proposal("t-still-pending"))
    # Row is in STATUS_PENDING — approve should refuse cleanly.
    result = approve_review_pending_talent(e, row_id)
    assert result.decision is False
    assert "review_pending" in result.reason


def test_reject_review_pending_talent_marks_rejected_no_insert(engine):
    e, db_path = engine
    put_talent_proposal(e, _talent_proposal("t-reject-1"))
    run = run_promotion_pass(
        e, db_path=db_path, skip_snapshot=True,
        judge_client=_stub_judge_yes(),
        human_review_required=True,
    )
    row_id = next(
        r.candidate_id for r in run.talent_results if r.deferred_to_review
    )

    result = reject_review_pending_talent(
        e, row_id, approver="bob", reason="domain expertise lacking",
    )
    assert result.decision is False
    assert "human rejected" in result.reason
    assert result.evidence["human_review_reason"] == "domain expertise lacking"
    counts = count_by_status_talent(e)
    assert counts.get(STATUS_REJECTED) == 1
    # And no live talent was inserted.
    with e.connect() as conn:
        live = conn.execute(
            sa.select(talents).where(talents.c.id == "t-reject-1")
        ).first()
    assert live is None


def test_approve_review_pending_topology_marks_promoted(engine):
    e, db_path = engine
    put_topology_suggestion(e, _topology_suggestion())
    run = run_promotion_pass(
        e, db_path=db_path, skip_snapshot=True,
        judge_client=_stub_judge_yes(),
        human_review_required=True,
    )
    row_id = next(
        r.candidate_id for r in run.topology_results if r.deferred_to_review
    )
    result = approve_review_pending_topology(e, row_id, approver="alice")
    assert result.decision is True
    counts = count_by_status_topology(e)
    assert counts.get(STATUS_PROMOTED) == 1


def test_reject_review_pending_topology_marks_rejected(engine):
    e, db_path = engine
    put_topology_suggestion(e, _topology_suggestion())
    run = run_promotion_pass(
        e, db_path=db_path, skip_snapshot=True,
        judge_client=_stub_judge_yes(),
        human_review_required=True,
    )
    row_id = next(
        r.candidate_id for r in run.topology_results if r.deferred_to_review
    )
    result = reject_review_pending_topology(e, row_id)
    assert result.decision is False
    counts = count_by_status_topology(e)
    assert counts.get(STATUS_REJECTED) == 1


def test_approve_refuses_unknown_row_id(engine):
    e, _ = engine
    result = approve_review_pending_talent(e, 999_999)
    assert result.decision is False
    assert "not found" in result.reason


# ---------------------------------------------------------------------------
# v1.3-m6.3.1 — provenance robustness + gate honesty
# ---------------------------------------------------------------------------


def test_inventor_sourced_promotion_force_adds_invented_tag(engine):
    # anti-overfit Sev-1 #5: an inventor proposal tagged only "seed"
    # (no "v1.1-invented") must STILL get the invented tag at the
    # promotion boundary, so the recursion filter can see it.
    e, db_path = engine
    # Build a proposal tagged only with "seed" (valid provenance per
    # the inventor, but invisible to the recursion filter).
    seed_only = TalentProposal(
        kind="propose", id_hint="t-seed-tagged",
        persona_prompt=(
            "A specialist persona proposed by the inventor but tagged "
            "only with the generic seed provenance, exercising the "
            "force-add path at the promotion boundary."
        ),
        tools=("read_file",), model_preference="claude-opus-4-7",
        tags=("seed",), rationale="cluster failure", confidence=0.8,
    )
    put_talent_proposal(e, seed_only, source="inventor")
    run = run_promotion_pass(
        e, db_path=db_path, skip_snapshot=True,
        judge_client=_stub_judge_yes(),
    )
    assert run.n_talent_promoted() == 1
    with e.connect() as conn:
        live = conn.execute(
            sa.select(talents).where(talents.c.id == "t-seed-tagged")
        ).first()
    assert live is not None
    assert "v1.1-invented" in live.tags


def test_failure_excerpts_reach_buffered_payload(engine):
    # Goodhart Sev-1: the cluster's failure excerpts must land in the
    # buffered payload so the gate isn't blind. Exercise the buffer
    # write path directly.
    e, _ = engine
    from liquid_org.feedback.candidate_buffer import (
        list_pending_talent_proposals,
    )
    put_talent_proposal(
        e, _talent_proposal("t-with-excerpts"),
        failure_excerpts=("graph g1 composite=0.10", "graph g2 composite=0.20"),
    )
    rows = list_pending_talent_proposals(e)
    assert len(rows) == 1
    assert rows[0].payload.get("failure_excerpts") == [
        "graph g1 composite=0.10", "graph g2 composite=0.20",
    ]


# ---------------------------------------------------------------------------
# v1.3-m6.3.1 — compare-and-set guard (TOCTOU)
# ---------------------------------------------------------------------------


def test_autoevolve_on_forces_human_review(engine, monkeypatch):
    # v1.3-m6.3.1 (anti-overfit Sev-1 #3): with the autoevolve flag
    # set, run_promotion_pass must refuse the auto-promote path even
    # when human_review_required=False is passed — otherwise a hot
    # self-evolution loop could auto-merge its own outputs.
    monkeypatch.setenv("LIQUID_V1_3_M6_2_AUTOEVOLVE_ENABLED", "1")
    e, db_path = engine
    put_talent_proposal(e, _talent_proposal("t-autoevolve-forced"))
    run = run_promotion_pass(
        e, db_path=db_path, skip_snapshot=True,
        judge_client=_stub_judge_yes(),
        human_review_required=False,  # explicitly off — should be overridden
    )
    # Forced to defer: no live insert.
    with e.connect() as conn:
        live = conn.execute(
            sa.select(talents).where(talents.c.id == "t-autoevolve-forced")
        ).first()
    assert live is None
    assert run.n_talent_deferred() == 1
    assert run.n_talent_promoted() == 0


def test_autoevolve_off_preserves_auto_promote(engine, monkeypatch):
    # Sanity: with the flag unset, the default auto-promote path still
    # works (back-compat).
    monkeypatch.delenv("LIQUID_V1_3_M6_2_AUTOEVOLVE_ENABLED", raising=False)
    e, db_path = engine
    put_talent_proposal(e, _talent_proposal("t-autoevolve-off"))
    run = run_promotion_pass(
        e, db_path=db_path, skip_snapshot=True,
        judge_client=_stub_judge_yes(),
        human_review_required=False,
    )
    assert run.n_talent_promoted() == 1
    assert run.n_talent_deferred() == 0


def test_atomic_insert_aborts_when_row_already_finalized(engine):
    # Simulates the approve-races-reject hazard: the candidate's
    # status was check-passed in the caller's connection, but a
    # concurrent writer finalized it (here: pre-marked rejected)
    # before the atomic insert's guarded UPDATE runs. The insert
    # must abort and NOT create an orphaned live talent.
    from liquid_org.feedback.candidate_buffer import (
        BufferedTalentProposal,
        mark_talent_rejected,
    )
    from liquid_org.feedback.candidate_buffer_schema import (
        candidate_talent_proposals,
    )
    from liquid_org.feedback.promoter import (
        _atomic_insert_talent_and_mark_promoted,
    )

    e, _ = engine
    row_id = put_talent_proposal(e, _talent_proposal("t-toctou"))
    # Concurrent reject already finalized the row.
    mark_talent_rejected(e, row_id, evidence={"who": "racing-reject"})

    with e.connect() as conn:
        row = conn.execute(
            sa.select(candidate_talent_proposals).where(
                candidate_talent_proposals.c.id == row_id
            )
        ).first()
    cand = BufferedTalentProposal(
        id=row.id, run_id=row.run_id, source=row.source,
        proximate_talent_id=row.proximate_talent_id,
        proposed_talent_id_hint=row.proposed_talent_id_hint,
        kind=row.kind, status=row.status, confidence=row.confidence,
        prompt_version=row.prompt_version, model_id=row.model_id,
        payload=row.payload, rationale=row.rationale,
        promotion_evidence=row.promotion_evidence,
        created_at=row.created_at, last_inspected_at=row.last_inspected_at,
    )
    inserted, reason, _ = _atomic_insert_talent_and_mark_promoted(
        e, cand, evidence_after_gate={"gate": "stale"}
    )
    assert inserted is False
    assert "already finalized" in reason
    # No orphaned live talent.
    with e.connect() as conn:
        live = conn.execute(
            sa.select(talents).where(talents.c.id == "t-toctou")
        ).first()
    assert live is None


def test_reject_loses_race_to_approve_reports_concurrent_change(engine):
    # Defer, then promote out-of-band (simulating approve winning),
    # then attempt reject — the compare-and-set guard means reject
    # touches 0 rows and reports the lost race instead of overwriting
    # the promoted provenance.
    from liquid_org.feedback.candidate_buffer import mark_talent_promoted

    e, db_path = engine
    put_talent_proposal(e, _talent_proposal("t-race"))
    run = run_promotion_pass(
        e, db_path=db_path, skip_snapshot=True,
        judge_client=_stub_judge_yes(), human_review_required=True,
    )
    row_id = next(
        r.candidate_id for r in run.talent_results if r.deferred_to_review
    )
    # Approve wins (out-of-band promote).
    mark_talent_promoted(e, row_id, evidence={"who": "racing-approve"})
    # Reject loses — whether it's caught by the early status check or
    # the compare-and-set guard, the invariant is the same: the
    # promoted provenance is NOT overwritten with a reject.
    result = reject_review_pending_talent(e, row_id)
    assert result.decision is False
    counts = count_by_status_talent(e)
    assert counts.get(STATUS_PROMOTED) == 1
    assert counts.get(STATUS_REJECTED) is None
