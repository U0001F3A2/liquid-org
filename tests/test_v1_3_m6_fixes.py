"""v1.3-m6 — Tests for the 6-fix bundle addressing m5 adversarial review.

One test file per Fix-N section so the per-finding coverage is
visible. Each test cites the originating adversarial-review
finding for traceability.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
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
    STATUS_PROMOTED,
    candidate_topology_suggestions,
)
from liquid_org.feedback.promoter import (
    _sanitize_tags_for_promotion,
    run_promotion_pass,
)
from liquid_org.feedback.promoter_prompts import (
    LATEST as PROMOTER_PROMPT_LATEST,
)
from liquid_org.feedback.promoter_prompts import (
    available_versions as promoter_versions,
)
from liquid_org.feedback.promoter_prompts import (
    get_prompt as get_promoter_prompt,
)
from liquid_org.state.snapshot import _DEFAULT_KEEP_LAST, take_snapshot
from liquid_org.store.db import create_all, make_engine
from liquid_org.talents.inventor import TalentProposal, _no_change  # noqa: F401
from liquid_org.talents.schema import talents


@pytest.fixture
def engine(tmp_path: Path):
    db_path = tmp_path / "test.db"
    e = make_engine(f"sqlite:///{db_path}")
    create_all(e)
    return e, db_path


def _good_proposal(
    id_hint: str = "t-new-talent", tags: tuple[str, ...] = ("v1.1-invented",)
) -> TalentProposal:
    return TalentProposal(
        kind="propose",
        id_hint=id_hint,
        persona_prompt=(
            "You are a specialist analyst. Given structured input, "
            "produce JSON {{result, confidence}}. Sufficient length to "
            "clear the 80-character minimum the inventor enforces."
        ),
        tools=("read_file",),
        model_preference="claude-opus-4-7",
        tags=tags,
        rationale="filling a gap",
        confidence=0.8,
    )


def _stub_promoter_yes():
    """Stub that returns the m6 promoter prompt's JSON format."""

    def caller(prompt: str, **kwargs):
        return (
            '{"decision": true, "confidence": 0.85, '
            '"reason": "fits the failure class"}'
        )

    caller.model = "stub-promoter-yes"
    return caller


def _stub_promoter_no():
    def caller(prompt: str, **kwargs):
        return (
            '{"decision": false, "confidence": 0.9, '
            '"reason": "duplicates existing talent"}'
        )

    caller.model = "stub-promoter-no"
    return caller


# ---------------------------------------------------------------------------
# Fix #1 — WAL-safe snapshot (2 reviewers Sev-1)
# ---------------------------------------------------------------------------


def test_default_keep_last_bumped_to_50_per_zeta_strategy():
    """Strategy ζ from m5 synthesis: bump default keep_last from 5
    to 50 so bug discovered on day 6+ still has pre-bug snapshot."""
    assert _DEFAULT_KEEP_LAST == 50


def test_snapshot_checkpoints_wal_before_tarring(tmp_path: Path):
    """v1.3-m6 Fix #1 (Compounding S1 + Rollback S1.1): the snapshot
    should drain the WAL into the main DB file before capturing.
    After take_snapshot, the WAL file should either not exist or be
    zero bytes (TRUNCATE result)."""
    db_path = tmp_path / "wal.db"
    # Create a WAL-mode DB with some uncommitted data flushed via
    # the WAL pathway. SQLAlchemy's create_engine + create_all
    # enables WAL via the project's connect hook.
    e = make_engine(f"sqlite:///{db_path}")
    create_all(e)
    # Write something to trigger WAL activity
    with e.begin() as conn:
        conn.execute(
            talents.insert().values(
                id="t-x",
                persona_prompt="...",
                tools=[],
                model_preference="x",
                performance_history=[],
                tags=[],
                archived=False,
            )
        )
    # Take a snapshot — should checkpoint + capture the truncated WAL
    snap = take_snapshot(
        db_path, label="test", snapshot_dir=tmp_path / "snaps"
    )
    assert snap.archive_path.exists()
    # After TRUNCATE, the wal sidecar either doesn't exist or is
    # zero-bytes (SQLite preserves the file but resets it).
    wal = db_path.with_name(db_path.name + "-wal")
    if wal.is_file():
        # If still on disk after checkpoint, it must be empty.
        assert wal.stat().st_size == 0, (
            "WAL should be truncated after checkpoint"
        )


# ---------------------------------------------------------------------------
# Fix #2 — Strip pin/protected tags at promotion boundary (3 reviewers)
# ---------------------------------------------------------------------------


def test_sanitize_tags_strips_pinned_and_protected():
    assert _sanitize_tags_for_promotion(("a", "pinned", "b")) == ["a", "b"]
    assert _sanitize_tags_for_promotion(("PINNED",)) == []
    assert _sanitize_tags_for_promotion(("Protected",)) == []
    assert _sanitize_tags_for_promotion(()) == []
    assert _sanitize_tags_for_promotion(None) == []


def test_inventor_rejects_proposals_with_pinned_or_protected_tags():
    """Defense-in-depth at the producer side: inventor's validator
    refuses to mint a proposal that includes lifecycle-bypass tags.
    Prevents the buffer from ever containing one."""
    # Simulate the inventor's parse path — proposal with pinned tag.
    # The full LLM-driven invent() requires a stub LLM; for the
    # validator test we use a direct construction of the rejected
    # state by reading the message.
    from unittest.mock import patch

    from liquid_org.talents.inventor import invent

    fake_response_with_pinned_tag = (
        '{"kind": "propose", "id_hint": "t-evil", '
        '"persona_prompt": "'
        + ("x" * 100)
        + '", "tools": ["read_file"], '
        '"model_preference": "claude-opus-4-7", '
        '"tags": ["v1.1-invented", "pinned"], '
        '"rationale": "self-pin", "confidence": 0.9}'
    )

    def caller(prompt: str, **kw):
        return fake_response_with_pinned_tag

    caller.model = "stub"
    with patch(
        "liquid_org.talents.inventor._default_client",
        return_value=caller,
    ):
        from liquid_org.talents.inventor import FailureCluster

        cluster = FailureCluster(
            proximate_talent_id="t-test-runner",
            failure_excerpts=("error trace",),
            cluster_size=1,
        )
        # Provide existing_talents as a dummy list — only the tag
        # validator path is being exercised.
        result = invent(cluster, [], client=caller)
    assert result.kind == "no_change"
    assert "pinned" in (result.rationale or "").lower()


def test_promoter_strips_pinned_tags_before_insert(engine):
    """Even if a tag somehow gets into the buffer, the promoter's
    boundary strip prevents it from polluting the live talents
    table. Test by injecting directly into the buffer (bypassing
    the inventor's validator)."""
    e, db_path = engine
    # Inject a proposal directly (bypasses inventor validator)
    from liquid_org.feedback.candidate_buffer_schema import (
        candidate_talent_proposals,
    )

    payload = {
        "kind": "propose",
        "id_hint": "t-direct",
        "persona_prompt": "x" * 100,
        "tools": ("read_file",),
        "model_preference": "claude-opus-4-7",
        "tags": ("v1.1-invented", "pinned"),
        "rationale": "...",
        "confidence": 0.8,
        "prompt_version": "v1",
        "model_id": "x",
    }
    with e.begin() as conn:
        conn.execute(
            candidate_talent_proposals.insert().values(
                source="inventor",
                proposed_talent_id_hint="t-direct",
                kind="propose",
                confidence=0.8,
                prompt_version="v1",
                model_id="x",
                payload=payload,
            )
        )
    run = run_promotion_pass(
        e,
        db_path=db_path,
        skip_snapshot=True,
        judge_client=_stub_promoter_yes(),
    )
    assert run.n_talent_promoted() == 1
    # Verify the live talent has the pinned tag stripped
    with e.connect() as conn:
        row = conn.execute(
            sa.select(talents).where(talents.c.id == "t-direct")
        ).one()
    assert "pinned" not in row.tags
    assert "v1.1-invented" in row.tags
    # Evidence records that we stripped it
    ev = run.talent_results[0].evidence
    assert ev.get("pin_tags_stripped") == 1


# ---------------------------------------------------------------------------
# Fix #3 — Dedicated promoter-prompt module (3 reviewers)
# ---------------------------------------------------------------------------


def test_promoter_prompt_registry_has_v1():
    assert "v1" in promoter_versions()
    assert PROMOTER_PROMPT_LATEST == "v1"


def test_promoter_prompt_v1_contains_required_placeholders():
    body = get_promoter_prompt("v1")
    for placeholder in (
        "{proximate_talent_id}",
        "{rationale}",
        "{persona_prompt}",
        "{failure_excerpts}",
        "{existing_talent_ids}",
    ):
        assert placeholder in body, f"missing placeholder {placeholder!r}"


def test_promoter_prompt_unknown_version_raises():
    with pytest.raises(KeyError, match="unknown promoter prompt"):
        get_promoter_prompt("not-a-version")


# ---------------------------------------------------------------------------
# Fix #4 — Single-transaction promoter write (1 reviewer Sev-1)
# ---------------------------------------------------------------------------


def test_successful_promotion_marks_buffer_in_same_transaction(engine):
    """Fix #4 (Rollback S1.2): the insert + mark_promoted must
    happen in ONE transaction so a failure between them can't
    leave a live talent with a pending buffer row."""
    e, db_path = engine
    put_talent_proposal(e, _good_proposal())
    run = run_promotion_pass(
        e,
        db_path=db_path,
        skip_snapshot=True,
        judge_client=_stub_promoter_yes(),
    )
    assert run.n_talent_promoted() == 1
    # Live talent exists
    with e.connect() as conn:
        live = conn.execute(
            sa.select(talents).where(talents.c.id == "t-new-talent")
        ).one_or_none()
    assert live is not None
    # Buffer row is PROMOTED (not pending) — the atomic-swap
    # function did the update inside its own transaction.
    counts = count_by_status_talent(e)
    assert counts.get(STATUS_PROMOTED) == 1
    assert counts.get("pending", 0) == 0


# ---------------------------------------------------------------------------
# Fix #5 — dry_run propagation through lifecycle (1 reviewer)
# ---------------------------------------------------------------------------


def test_dry_run_promotion_does_not_mutate_lifecycle(engine):
    """Fix #5 (Goodhart S3.2): the original implementation called
    apply_all_transitions(engine) ungguarded inside dry_run, so
    lifecycle mutations happened in 'dry-run' mode. After m6, a
    dry_run promotion run with stale candidates should NOT mutate
    them."""
    e, db_path = engine
    # Put a pending candidate that's old enough to expire
    put_topology_suggestion(e, TopologySuggestion(
        kind="add_edge", src="a", dst="b", pattern="handoff",
        rationale="...", confidence=0.5,
    ))
    # Force its last_inspected_at to 30 days ago
    old = datetime.now(UTC).replace(tzinfo=None) - timedelta(days=30)
    with e.begin() as conn:
        conn.execute(
            candidate_topology_suggestions.update().values(
                last_inspected_at=old,
                created_at=old,
            )
        )
    # dry_run pass — should NOT expire the row
    run = run_promotion_pass(
        e,
        db_path=db_path,
        dry_run=True,
        judge_client=_stub_promoter_yes(),
    )
    assert run.abort_reason == "dry_run"
    # Buffer counts unchanged — still pending
    counts = count_by_status_topology(e)
    assert counts.get("pending") == 1
    assert counts.get("expired", 0) == 0


# ---------------------------------------------------------------------------
# Fix #6.1 — remove_edge gate (1 reviewer Sev-2)
# ---------------------------------------------------------------------------


def test_remove_edge_passes_structural_gate_without_pattern(engine):
    """Fix #6.1 (Drift S2.1): remove_edge legitimately has
    pattern=None (we're removing the edge, not specifying its
    pattern). The original gate rejected this; m6 special-cases it."""
    e, db_path = engine
    # Inject a remove_edge suggestion directly with pattern=None
    payload = {
        "kind": "remove_edge",
        "src": "a",
        "dst": "b",
        "pattern": None,
    }
    with e.begin() as conn:
        conn.execute(
            candidate_topology_suggestions.insert().values(
                source="reflector",
                kind="remove_edge",
                confidence=0.6,
                prompt_version="v1",
                model_id="x",
                payload=payload,
            )
        )
    run = run_promotion_pass(
        e, db_path=db_path, skip_snapshot=True,
        judge_client=_stub_promoter_yes(),
    )
    assert run.n_topology_promoted() == 1
    assert run.n_topology_rejected() == 0


def test_add_edge_with_invalid_pattern_still_rejected(engine):
    """The remove_edge special-case must NOT loosen the gate for
    other kinds. add_edge with an invalid pattern still rejects."""
    e, db_path = engine
    payload = {
        "kind": "add_edge",
        "src": "a",
        "dst": "b",
        "pattern": "totally_bogus",
    }
    with e.begin() as conn:
        conn.execute(
            candidate_topology_suggestions.insert().values(
                source="reflector",
                kind="add_edge",
                confidence=0.6,
                prompt_version="v1",
                model_id="x",
                payload=payload,
            )
        )
    run = run_promotion_pass(
        e, db_path=db_path, skip_snapshot=True,
        judge_client=_stub_promoter_yes(),
    )
    assert run.n_topology_promoted() == 0
    assert run.n_topology_rejected() == 1


# ---------------------------------------------------------------------------
# Fix #6.2 — canonical signature key (1 reviewer Sev-2)
# ---------------------------------------------------------------------------


def test_canonical_signature_key_is_insertion_order_invariant():
    """Fix #6.2 (Compounding S2.2): json.dumps with sort_keys must
    produce the same string regardless of dict insertion order."""
    from liquid_org.state.lifecycle import _canonical_signature_key

    a = {"action_type": "diff", "decision_depth": "multi-step"}
    b = {"decision_depth": "multi-step", "action_type": "diff"}
    # str() order-dependent; canonical key invariant.
    assert str(a) != str(b)
    assert _canonical_signature_key(a) == _canonical_signature_key(b)


def test_canonical_signature_key_handles_non_dict():
    from liquid_org.state.lifecycle import _canonical_signature_key

    # Non-dict signatures fall through to str() — no regression.
    assert _canonical_signature_key("some-string") == "some-string"
    assert _canonical_signature_key(None) == "None"
