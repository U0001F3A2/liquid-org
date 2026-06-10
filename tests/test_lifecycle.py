"""v1.3-m3 — Tests for the deterministic lifecycle pre-pass."""

from __future__ import annotations

from datetime import datetime, timedelta

import pytest
import sqlalchemy as sa

from liquid_org.cli.lifecycle import main as cli_main
from liquid_org.composition.reflector import TopologySuggestion
from liquid_org.feedback.candidate_buffer import (
    put_talent_proposal,
    put_topology_suggestion,
)
from liquid_org.feedback.candidate_buffer_schema import (
    STATUS_EXPIRED,
    STATUS_PENDING,
    STATUS_PROMOTED,
    STATUS_REJECTED,
    STATUS_REVIEW_PENDING,
    candidate_talent_proposals,
    candidate_topology_suggestions,
)
from liquid_org.orgs.schema import org_graphs
from liquid_org.state.lifecycle import (
    ARCHIVE_AFTER_DAYS,
    CANDIDATE_EXPIRE_AFTER_DAYS,
    LIFECYCLE_ARCHIVED_MARKER,
    REVIEW_PENDING_EXPIRE_AFTER_DAYS,
    STALE_AFTER_DAYS,
    STALE_TAG,
    LifecycleSummary,
    apply_all_transitions,
    apply_candidate_expiry,
    apply_org_graph_transitions,
    apply_talent_transitions,
    demote_graph,
)
from liquid_org.store.db import create_all, make_engine
from liquid_org.talents.inventor import TalentProposal
from liquid_org.talents.schema import talents


# ---------------------------------------------------------------------------
# Fixtures + helpers
# ---------------------------------------------------------------------------


@pytest.fixture
def engine():
    e = make_engine("sqlite:///:memory:")
    create_all(e)
    return e


# Anchor `now` so threshold math is unambiguous in tests. All
# fixture-generated rows back-date their updated_at relative to
# this value.
NOW = datetime(2026, 5, 27, 12, 0, 0)


def _insert_talent(
    engine,
    *,
    talent_id: str,
    updated_at: datetime,
    tags: list[str] | None = None,
    archived: bool = False,
) -> None:
    """Insert a talent row with a SPECIFIC updated_at so the
    lifecycle thresholds are deterministic. SQLAlchemy's `onupdate`
    fires only on UPDATEs, so the insert respects our value."""
    with engine.begin() as conn:
        conn.execute(
            talents.insert().values(
                id=talent_id,
                persona_prompt="test prompt body, long enough.",
                tools=[],
                model_preference="claude-opus-4-7",
                performance_history=[],
                tags=tags if tags is not None else [],
                archived=archived,
                created_at=updated_at,
                updated_at=updated_at,
            )
        )


def _insert_org_graph(
    engine,
    *,
    graph_id: str,
    created_at: datetime,
    superseded_by: str | None = None,
    signature: dict | None = None,
    signature_prompt_version: str | None = None,
) -> None:
    sig = signature or {
        "embedding": "",
        "tool_requirements": [],
        "decision_depth": "multi-step",
        "output_modality": "code-patch",
    }
    with engine.begin() as conn:
        conn.execute(
            org_graphs.insert().values(
                id=graph_id,
                task_signature_v2=sig,
                runtime_config={"runtime": "langgraph", "topology": "linear"},
                created_at=created_at,
                updated_at=created_at,
                superseded_by=superseded_by,
                signature_prompt_version=signature_prompt_version,
            )
        )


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


def _backdate_last_inspected(engine, table, *, row_id: int, when: datetime) -> None:
    """Buffer writes always stamp `last_inspected_at = now()`; tests
    need to age a row directly so the expiry threshold trips."""
    with engine.begin() as conn:
        conn.execute(
            table.update()
            .where(table.c.id == row_id)
            .values(last_inspected_at=when, created_at=when)
        )


# ---------------------------------------------------------------------------
# apply_talent_transitions
# ---------------------------------------------------------------------------


def test_talent_recently_updated_is_unchanged(engine):
    _insert_talent(
        engine,
        talent_id="t-fresh",
        updated_at=NOW - timedelta(days=1),
    )
    counts = apply_talent_transitions(engine, now=NOW)
    assert counts == {"became_stale": 0, "became_archived": 0, "no_change": 1}


def test_talent_past_stale_threshold_gets_stale_tag(engine):
    _insert_talent(
        engine,
        talent_id="t-stale",
        updated_at=NOW - timedelta(days=STALE_AFTER_DAYS + 1),
    )
    counts = apply_talent_transitions(engine, now=NOW)
    assert counts["became_stale"] == 1
    assert counts["became_archived"] == 0

    with engine.connect() as conn:
        row = conn.execute(
            sa.select(talents.c.tags, talents.c.archived).where(
                talents.c.id == "t-stale"
            )
        ).one()
    assert STALE_TAG in row.tags
    assert row.archived is False or row.archived == 0


def test_talent_past_archive_threshold_gets_archived(engine):
    _insert_talent(
        engine,
        talent_id="t-archive",
        updated_at=NOW - timedelta(days=ARCHIVE_AFTER_DAYS + 1),
    )
    counts = apply_talent_transitions(engine, now=NOW)
    assert counts["became_archived"] == 1
    assert counts["became_stale"] == 0

    with engine.connect() as conn:
        row = conn.execute(
            sa.select(talents.c.tags, talents.c.archived).where(
                talents.c.id == "t-archive"
            )
        ).one()
    assert row.archived is True or row.archived == 1
    # Archived rows also carry the stale tag for cohort queries.
    assert STALE_TAG in row.tags


def test_pinned_talent_is_skipped(engine):
    _insert_talent(
        engine,
        talent_id="t-pinned",
        updated_at=NOW - timedelta(days=ARCHIVE_AFTER_DAYS + 10),
        tags=["pinned", "manual"],
    )
    counts = apply_talent_transitions(engine, now=NOW)
    assert counts["became_archived"] == 0
    assert counts["became_stale"] == 0
    assert counts["no_change"] == 1

    with engine.connect() as conn:
        row = conn.execute(
            sa.select(talents.c.tags, talents.c.archived).where(
                talents.c.id == "t-pinned"
            )
        ).one()
    # No mutation: still "pinned, manual", still not archived.
    assert STALE_TAG not in row.tags
    assert row.archived is False or row.archived == 0


def test_protected_talent_is_skipped(engine):
    _insert_talent(
        engine,
        talent_id="t-protected",
        updated_at=NOW - timedelta(days=ARCHIVE_AFTER_DAYS + 10),
        tags=["protected"],
    )
    counts = apply_talent_transitions(engine, now=NOW)
    assert counts["no_change"] == 1


def test_already_archived_talent_is_not_re_inspected(engine):
    _insert_talent(
        engine,
        talent_id="t-old-archive",
        updated_at=NOW - timedelta(days=ARCHIVE_AFTER_DAYS + 100),
        archived=True,
    )
    counts = apply_talent_transitions(engine, now=NOW)
    # archived=True rows are filtered out of the candidate set
    # entirely; nothing to report.
    assert counts == {"became_stale": 0, "became_archived": 0, "no_change": 0}


def test_already_stale_talent_does_not_double_tag(engine):
    """A second pass over an already-stale talent must not duplicate
    the stale tag — that would be a silent corruption signal in
    cohort queries."""
    _insert_talent(
        engine,
        talent_id="t-stale-twice",
        updated_at=NOW - timedelta(days=STALE_AFTER_DAYS + 1),
        tags=["seed", STALE_TAG],
    )
    counts = apply_talent_transitions(engine, now=NOW)
    assert counts["became_stale"] == 0
    assert counts["no_change"] == 1

    with engine.connect() as conn:
        row = conn.execute(
            sa.select(talents.c.tags).where(talents.c.id == "t-stale-twice")
        ).one()
    assert row.tags.count(STALE_TAG) == 1


def test_talent_dry_run_does_not_mutate(engine):
    _insert_talent(
        engine,
        talent_id="t-dryrun",
        updated_at=NOW - timedelta(days=ARCHIVE_AFTER_DAYS + 1),
    )
    counts = apply_talent_transitions(engine, now=NOW, dry_run=True)
    assert counts["became_archived"] == 1

    with engine.connect() as conn:
        row = conn.execute(
            sa.select(talents.c.tags, talents.c.archived).where(
                talents.c.id == "t-dryrun"
            )
        ).one()
    assert row.archived is False or row.archived == 0
    assert STALE_TAG not in row.tags


# ---------------------------------------------------------------------------
# apply_org_graph_transitions
# ---------------------------------------------------------------------------


def test_org_graph_recent_is_unchanged(engine):
    _insert_org_graph(
        engine,
        graph_id="g-fresh-a",
        created_at=NOW - timedelta(days=1),
    )
    _insert_org_graph(
        engine,
        graph_id="g-fresh-b",
        created_at=NOW - timedelta(days=1),
    )
    counts = apply_org_graph_transitions(engine, now=NOW)
    assert counts["became_archived"] == 0


def test_org_graph_old_non_superseded_gets_lifecycle_archived(engine):
    # Two old graphs sharing the same signature, so neither is the
    # "only active candidate" — both should be archive-eligible.
    sig = {
        "embedding": "x",
        "tool_requirements": [],
        "decision_depth": "multi-step",
        "output_modality": "code-patch",
    }
    _insert_org_graph(
        engine,
        graph_id="g-old-1",
        created_at=NOW - timedelta(days=ARCHIVE_AFTER_DAYS + 1),
        signature=sig,
    )
    _insert_org_graph(
        engine,
        graph_id="g-old-2",
        created_at=NOW - timedelta(days=ARCHIVE_AFTER_DAYS + 1),
        signature=sig,
    )
    counts = apply_org_graph_transitions(engine, now=NOW)
    # The "only active candidate" guard means we never archive the
    # LAST row — 2 candidates means exactly 1 archive.
    assert counts["became_archived"] == 1
    assert counts["refused_last_active"] == 1

    with engine.connect() as conn:
        rows = conn.execute(
            sa.select(org_graphs.c.id, org_graphs.c.superseded_by).where(
                org_graphs.c.id != LIFECYCLE_ARCHIVED_MARKER
            )
        ).all()
    by_id = {r.id: r.superseded_by for r in rows}
    archived = [gid for gid, sb in by_id.items() if sb == LIFECYCLE_ARCHIVED_MARKER]
    assert len(archived) == 1


def test_org_graph_already_superseded_is_not_touched(engine):
    # FK ordering — child must exist before parent can reference it.
    _insert_org_graph(
        engine,
        graph_id="g-child",
        created_at=NOW - timedelta(days=1),
    )
    _insert_org_graph(
        engine,
        graph_id="g-parent",
        created_at=NOW - timedelta(days=ARCHIVE_AFTER_DAYS + 1),
        superseded_by="g-child",
    )
    counts = apply_org_graph_transitions(engine, now=NOW)
    assert counts["became_archived"] == 0

    with engine.connect() as conn:
        row = conn.execute(
            sa.select(org_graphs.c.superseded_by).where(
                org_graphs.c.id == "g-parent"
            )
        ).one()
    # Original `superseded_by` value preserved — not overwritten by
    # the lifecycle marker.
    assert row.superseded_by == "g-child"


def test_org_graph_only_active_candidate_is_refused(engine):
    """A row that's the sole active candidate at its signature must
    NOT be archived — that would leave the matcher with no fallback."""
    sig = {
        "embedding": "lonely",
        "tool_requirements": [],
        "decision_depth": "multi-step",
        "output_modality": "code-patch",
    }
    _insert_org_graph(
        engine,
        graph_id="g-lonely",
        created_at=NOW - timedelta(days=ARCHIVE_AFTER_DAYS + 1),
        signature=sig,
    )
    counts = apply_org_graph_transitions(engine, now=NOW)
    assert counts["became_archived"] == 0
    assert counts["refused_last_active"] == 1

    with engine.connect() as conn:
        row = conn.execute(
            sa.select(org_graphs.c.superseded_by).where(
                org_graphs.c.id == "g-lonely"
            )
        ).one()
    assert row.superseded_by is None


def test_org_graph_dry_run_does_not_mutate(engine):
    sig = {
        "embedding": "dry",
        "tool_requirements": [],
        "decision_depth": "multi-step",
        "output_modality": "code-patch",
    }
    _insert_org_graph(
        engine,
        graph_id="g-dry-1",
        created_at=NOW - timedelta(days=ARCHIVE_AFTER_DAYS + 1),
        signature=sig,
    )
    _insert_org_graph(
        engine,
        graph_id="g-dry-2",
        created_at=NOW - timedelta(days=ARCHIVE_AFTER_DAYS + 1),
        signature=sig,
    )
    counts = apply_org_graph_transitions(engine, now=NOW, dry_run=True)
    assert counts["became_archived"] == 1

    with engine.connect() as conn:
        rows = conn.execute(sa.select(org_graphs.c.superseded_by)).all()
    assert all(r.superseded_by is None for r in rows)


def test_org_graph_post_edit_cohort_not_archived_against_legacy_siblings(engine):
    """v1.5 DRIFT-2: the active-counts grouping key must split rows
    by `signature_prompt_version`. Otherwise a single post-edit row
    sharing `task_signature_v2` with two legacy rows would be treated
    as "the same signature, 3 active copies, safe to archive any one"
    — when actually the post-edit row is the lone candidate of its
    cohort and archiving it leaves the matcher empty for the running
    prompt version.

    Scenario:
      - 1 row stamped with the running version (post-edit cohort).
      - 2 rows stamped with the legacy sentinel (pre-edit cohort).
      All 3 share the same `task_signature_v2` and are old enough to
      archive.

    Expected: the post-edit row is REFUSED (last active in its
    cohort) and at most 1 legacy row is archived (the second legacy
    row is refused as its cohort's last active).
    """
    sig = {
        "embedding": "shared",
        "tool_requirements": [],
        "decision_depth": "multi-step",
        "output_modality": "code-patch",
    }
    _insert_org_graph(
        engine,
        graph_id="g-current-only",
        created_at=NOW - timedelta(days=ARCHIVE_AFTER_DAYS + 1),
        signature=sig,
        signature_prompt_version="current-vXYZ",
    )
    _insert_org_graph(
        engine,
        graph_id="g-legacy-1",
        created_at=NOW - timedelta(days=ARCHIVE_AFTER_DAYS + 1),
        signature=sig,
        signature_prompt_version="legacy-pre-v1.5",
    )
    _insert_org_graph(
        engine,
        graph_id="g-legacy-2",
        created_at=NOW - timedelta(days=ARCHIVE_AFTER_DAYS + 1),
        signature=sig,
        signature_prompt_version="legacy-pre-v1.5",
    )

    counts = apply_org_graph_transitions(engine, now=NOW)

    # The post-edit row is its cohort's only active — refused.
    # In the legacy cohort, 2 rows exist; one is archive-eligible and
    # the other is refused as the cohort's last active.
    assert counts["became_archived"] == 1, (
        f"only one legacy row should archive; got {counts}"
    )
    assert counts["refused_last_active"] == 2, (
        f"post-edit cohort row + legacy cohort last-active should each "
        f"refuse; got {counts}"
    )

    with engine.connect() as conn:
        rows = conn.execute(
            sa.select(
                org_graphs.c.id, org_graphs.c.superseded_by
            ).where(org_graphs.c.id != LIFECYCLE_ARCHIVED_MARKER)
        ).all()
    by_id = {r.id: r.superseded_by for r in rows}

    # The post-edit row must NOT be archived — pre-DRIFT-2 it would
    # have been counted as "one of 3 copies of this signature" and
    # been a valid archive target.
    assert by_id["g-current-only"] is None, (
        "post-edit cohort row got archived against pre-edit siblings"
    )

    # Exactly one legacy row got archived.
    legacy_archived = sum(
        1
        for gid in ("g-legacy-1", "g-legacy-2")
        if by_id[gid] == LIFECYCLE_ARCHIVED_MARKER
    )
    assert legacy_archived == 1


# ---------------------------------------------------------------------------
# apply_candidate_expiry
# ---------------------------------------------------------------------------


def test_candidate_recently_inspected_stays_pending(engine):
    row_id = put_topology_suggestion(engine, _good_suggestion())
    assert row_id is not None
    counts = apply_candidate_expiry(engine, now=NOW)
    assert counts["topology_expired"] == 0

    with engine.connect() as conn:
        row = conn.execute(
            sa.select(candidate_topology_suggestions.c.status).where(
                candidate_topology_suggestions.c.id == row_id
            )
        ).one()
    assert row.status == STATUS_PENDING


def test_candidate_topology_older_than_expiry_is_expired(engine):
    row_id = put_topology_suggestion(engine, _good_suggestion())
    assert row_id is not None
    _backdate_last_inspected(
        engine,
        candidate_topology_suggestions,
        row_id=row_id,
        when=NOW - timedelta(days=CANDIDATE_EXPIRE_AFTER_DAYS + 1),
    )
    counts = apply_candidate_expiry(engine, now=NOW)
    assert counts["topology_expired"] == 1

    with engine.connect() as conn:
        row = conn.execute(
            sa.select(candidate_topology_suggestions.c.status).where(
                candidate_topology_suggestions.c.id == row_id
            )
        ).one()
    assert row.status == STATUS_EXPIRED


def test_candidate_talent_older_than_expiry_is_expired(engine):
    row_id = put_talent_proposal(engine, _good_proposal())
    assert row_id is not None
    _backdate_last_inspected(
        engine,
        candidate_talent_proposals,
        row_id=row_id,
        when=NOW - timedelta(days=CANDIDATE_EXPIRE_AFTER_DAYS + 1),
    )
    counts = apply_candidate_expiry(engine, now=NOW)
    assert counts["talent_expired"] == 1

    with engine.connect() as conn:
        row = conn.execute(
            sa.select(candidate_talent_proposals.c.status).where(
                candidate_talent_proposals.c.id == row_id
            )
        ).one()
    assert row.status == STATUS_EXPIRED


def test_already_promoted_candidate_is_not_touched(engine):
    row_id = put_topology_suggestion(engine, _good_suggestion())
    assert row_id is not None
    # Backdate AND manually flip to promoted — simulating a
    # candidate that was promoted long ago and shouldn't be
    # re-touched by the expiry pre-pass.
    with engine.begin() as conn:
        conn.execute(
            candidate_topology_suggestions.update()
            .where(candidate_topology_suggestions.c.id == row_id)
            .values(
                status=STATUS_PROMOTED,
                last_inspected_at=NOW - timedelta(days=CANDIDATE_EXPIRE_AFTER_DAYS + 5),
            )
        )
    counts = apply_candidate_expiry(engine, now=NOW)
    assert counts["topology_expired"] == 0

    with engine.connect() as conn:
        row = conn.execute(
            sa.select(candidate_topology_suggestions.c.status).where(
                candidate_topology_suggestions.c.id == row_id
            )
        ).one()
    assert row.status == STATUS_PROMOTED


def test_already_rejected_candidate_is_not_touched(engine):
    row_id = put_talent_proposal(engine, _good_proposal())
    assert row_id is not None
    with engine.begin() as conn:
        conn.execute(
            candidate_talent_proposals.update()
            .where(candidate_talent_proposals.c.id == row_id)
            .values(
                status=STATUS_REJECTED,
                last_inspected_at=NOW - timedelta(days=CANDIDATE_EXPIRE_AFTER_DAYS + 5),
            )
        )
    counts = apply_candidate_expiry(engine, now=NOW)
    assert counts["talent_expired"] == 0


def test_already_expired_candidate_is_not_touched(engine):
    row_id = put_topology_suggestion(engine, _good_suggestion())
    assert row_id is not None
    with engine.begin() as conn:
        conn.execute(
            candidate_topology_suggestions.update()
            .where(candidate_topology_suggestions.c.id == row_id)
            .values(
                status=STATUS_EXPIRED,
                last_inspected_at=NOW - timedelta(days=CANDIDATE_EXPIRE_AFTER_DAYS + 5),
            )
        )
    counts = apply_candidate_expiry(engine, now=NOW)
    assert counts["topology_expired"] == 0


def test_candidate_dry_run_does_not_mutate(engine):
    row_id = put_topology_suggestion(engine, _good_suggestion())
    assert row_id is not None
    _backdate_last_inspected(
        engine,
        candidate_topology_suggestions,
        row_id=row_id,
        when=NOW - timedelta(days=CANDIDATE_EXPIRE_AFTER_DAYS + 1),
    )
    counts = apply_candidate_expiry(engine, now=NOW, dry_run=True)
    assert counts["topology_expired"] == 1

    with engine.connect() as conn:
        row = conn.execute(
            sa.select(candidate_topology_suggestions.c.status).where(
                candidate_topology_suggestions.c.id == row_id
            )
        ).one()
    assert row.status == STATUS_PENDING


# ---------------------------------------------------------------------------
# v1.3-m6.3.1 — review_pending expiry (Sev-1: was never expired)
# ---------------------------------------------------------------------------


def _put_review_pending_talent(engine, *, created_when: datetime) -> int:
    row_id = put_talent_proposal(engine, _good_proposal())
    with engine.begin() as conn:
        conn.execute(
            candidate_talent_proposals.update()
            .where(candidate_talent_proposals.c.id == row_id)
            .values(
                status=STATUS_REVIEW_PENDING,
                # Deliberately bump last_inspected_at to "now" (as the
                # real defer transition does) to prove the review TTL
                # ages by created_at, NOT last_inspected_at.
                last_inspected_at=NOW,
                created_at=created_when,
            )
        )
    return row_id


def test_review_pending_within_ttl_is_not_expired(engine):
    rid = _put_review_pending_talent(
        engine, created_when=NOW - timedelta(days=10),
    )
    counts = apply_candidate_expiry(engine, now=NOW)
    assert counts["review_pending_expired"] == 0
    with engine.connect() as conn:
        status = conn.execute(
            sa.select(candidate_talent_proposals.c.status).where(
                candidate_talent_proposals.c.id == rid
            )
        ).scalar_one()
    assert status == STATUS_REVIEW_PENDING


def test_review_pending_past_ttl_is_expired(engine):
    rid = _put_review_pending_talent(
        engine,
        created_when=NOW - timedelta(
            days=REVIEW_PENDING_EXPIRE_AFTER_DAYS + 1
        ),
    )
    counts = apply_candidate_expiry(engine, now=NOW)
    assert counts["review_pending_expired"] == 1
    with engine.connect() as conn:
        status = conn.execute(
            sa.select(candidate_talent_proposals.c.status).where(
                candidate_talent_proposals.c.id == rid
            )
        ).scalar_one()
    assert status == STATUS_EXPIRED


def test_review_pending_uses_longer_ttl_than_pending(engine):
    # A review_pending row aged just past the SHORT (pending) TTL but
    # within the LONG (review) TTL must NOT expire — proving the two
    # cohorts use different thresholds.
    rid = _put_review_pending_talent(
        engine,
        created_when=NOW - timedelta(days=CANDIDATE_EXPIRE_AFTER_DAYS + 1),
    )
    counts = apply_candidate_expiry(engine, now=NOW)
    assert counts["review_pending_expired"] == 0
    with engine.connect() as conn:
        status = conn.execute(
            sa.select(candidate_talent_proposals.c.status).where(
                candidate_talent_proposals.c.id == rid
            )
        ).scalar_one()
    assert status == STATUS_REVIEW_PENDING


# ---------------------------------------------------------------------------
# apply_all_transitions
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# v1.5 cycle 6 — demote_graph (Theme D)
# ---------------------------------------------------------------------------


def _insert_live_graph(engine, gid, composite=1.0):
    with engine.begin() as conn:
        conn.execute(
            org_graphs.insert().values(
                id=gid,
                task_signature_v2={"decision_depth": "one-shot"},
                runtime_config={"runtime": "langgraph", "topology": "linear"},
                outcome_metrics_normalized={"composite": composite},
                superseded_by=None,
            )
        )


def test_demote_graph_excludes_live_graph_from_reuse(engine):
    _insert_live_graph(engine, "g-bad-mutant")
    assert demote_graph(engine, "g-bad-mutant", reason="bad mutant") is True
    with engine.connect() as conn:
        row = conn.execute(
            sa.select(
                org_graphs.c.superseded_by, org_graphs.c.revise_reason
            ).where(org_graphs.c.id == "g-bad-mutant")
        ).one()
    # Pointed at the lifecycle tombstone -> excluded by the matcher's
    # `superseded_by IS NULL` filter.
    from liquid_org.state.lifecycle import LIFECYCLE_ARCHIVED_MARKER
    assert row.superseded_by == LIFECYCLE_ARCHIVED_MARKER
    assert row.revise_reason == "bad mutant"


def test_demote_graph_unknown_id_returns_false(engine):
    assert demote_graph(engine, "g-does-not-exist") is False


def test_demote_graph_already_superseded_is_noop(engine):
    # demote twice: the second call finds no LIVE row -> False (safe).
    _insert_live_graph(engine, "g-x")
    assert demote_graph(engine, "g-x") is True
    assert demote_graph(engine, "g-x") is False


def test_apply_all_returns_lifecycle_summary(engine):
    summary = apply_all_transitions(engine, now=NOW)
    assert isinstance(summary, LifecycleSummary)
    assert all(n >= 0 for n in summary.counts.values())
    assert summary.total_inspected >= 0
    assert summary.wall_time_s >= 0.0


def test_apply_all_is_idempotent(engine):
    """The killer property: a second pass with no new aging produces
    zero new transitions. Without this, a daily cron would churn
    the same rows."""
    _insert_talent(
        engine,
        talent_id="t-1",
        updated_at=NOW - timedelta(days=STALE_AFTER_DAYS + 1),
    )
    sig = {
        "embedding": "i",
        "tool_requirements": [],
        "decision_depth": "multi-step",
        "output_modality": "code-patch",
    }
    _insert_org_graph(
        engine,
        graph_id="g-i1",
        created_at=NOW - timedelta(days=ARCHIVE_AFTER_DAYS + 1),
        signature=sig,
    )
    _insert_org_graph(
        engine,
        graph_id="g-i2",
        created_at=NOW - timedelta(days=ARCHIVE_AFTER_DAYS + 1),
        signature=sig,
    )
    cand_id = put_topology_suggestion(engine, _good_suggestion())
    assert cand_id is not None
    _backdate_last_inspected(
        engine,
        candidate_topology_suggestions,
        row_id=cand_id,
        when=NOW - timedelta(days=CANDIDATE_EXPIRE_AFTER_DAYS + 1),
    )

    first = apply_all_transitions(engine, now=NOW)
    # Sanity: SOMETHING happened on the first pass.
    assert (
        first.counts.get(("talents", "became_stale"), 0)
        + first.counts.get(("org_graphs", "became_archived"), 0)
        + first.counts.get(("candidates", "topology_expired"), 0)
        > 0
    )

    second = apply_all_transitions(engine, now=NOW)
    # No transitions on the second pass — every state is settled.
    assert second.counts.get(("talents", "became_stale"), 0) == 0
    assert second.counts.get(("talents", "became_archived"), 0) == 0
    assert second.counts.get(("org_graphs", "became_archived"), 0) == 0
    assert second.counts.get(("candidates", "topology_expired"), 0) == 0
    assert second.counts.get(("candidates", "talent_expired"), 0) == 0


def test_apply_all_combined_counts_match_per_entity_calls(engine):
    _insert_talent(
        engine,
        talent_id="t-combo",
        updated_at=NOW - timedelta(days=STALE_AFTER_DAYS + 1),
    )
    summary = apply_all_transitions(engine, now=NOW)
    # The talent's stale transition shows up exactly once in the
    # combined dict.
    assert summary.counts.get(("talents", "became_stale"), 0) == 1


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def test_cli_apply_runs_against_fresh_db(tmp_path, capsys):
    db_path = tmp_path / "lifecycle-cli.db"
    url = f"sqlite:///{db_path}"
    rc = cli_main(["apply", "--db", url])
    assert rc == 0
    out = capsys.readouterr().out
    assert "Lifecycle pre-pass" in out
    assert "total_inspected" in out


def test_cli_dry_run_does_not_mutate_db(tmp_path, capsys):
    """CLI dry-run is the operator-facing contract: walking the
    queries must not change row counts in ANY table."""
    db_path = tmp_path / "lifecycle-dryrun.db"
    url = f"sqlite:///{db_path}"

    # Seed with an archive-eligible talent so dry-run has something
    # to report on.
    engine = make_engine(url)
    create_all(engine)
    _insert_talent(
        engine,
        talent_id="t-cli-dry",
        updated_at=NOW - timedelta(days=ARCHIVE_AFTER_DAYS + 1),
    )

    with engine.connect() as conn:
        before_archived = conn.execute(
            sa.select(sa.func.count()).where(talents.c.archived.is_(True))
        ).scalar()

    rc = cli_main(["apply", "--db", url, "--dry-run"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "dry-run" in out

    # New connection so we read post-CLI state (and so the
    # CLI-internal engine's pool doesn't shadow ours).
    engine2 = make_engine(url)
    with engine2.connect() as conn:
        after_archived = conn.execute(
            sa.select(sa.func.count()).where(talents.c.archived.is_(True))
        ).scalar()
        after_tags = conn.execute(
            sa.select(talents.c.tags).where(talents.c.id == "t-cli-dry")
        ).one()
    assert after_archived == before_archived
    assert STALE_TAG not in after_tags.tags
