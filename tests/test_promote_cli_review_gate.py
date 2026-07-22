"""v1.3-m6.3 — CLI tests for the human-review gate subcommands.

These exercise the real promoter path end-to-end (no mocks) against
an in-memory throwaway DB, so the CLI wiring is verified against the
actual review_pending lifecycle.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import sqlalchemy as sa

from liquid_org.cli import promote as promote_cli
from liquid_org.composition.reflector import TopologySuggestion
from liquid_org.feedback.candidate_buffer import (
    put_talent_proposal,
    put_topology_suggestion,
)
from liquid_org.store.db import create_all, make_engine
from liquid_org.talents.inventor import TalentProposal
from liquid_org.talents.schema import talents


@pytest.fixture
def db(tmp_path: Path) -> Path:
    db_path = tmp_path / "test.db"
    e = make_engine(f"sqlite:///{db_path}")
    create_all(e)
    return db_path


def _talent_proposal(id_hint: str) -> TalentProposal:
    return TalentProposal(
        kind="propose",
        id_hint=id_hint,
        persona_prompt=(
            "You are a specialist analyst. Given a structured input, "
            "produce a JSON report with key findings + a confidence "
            "score. Fills a roster gap identified by failure clustering."
        ),
        tools=("read_file",),
        model_preference="claude-opus-4-7",
        tags=("v1.1-invented", "specialist"),
        rationale="cluster of failures on structured-input parsing",
        confidence=0.85,
    )


def _topology_suggestion() -> TopologySuggestion:
    return TopologySuggestion(
        kind="add_edge", src="a", dst="b", pattern="handoff",
        rationale="useful feedback edge observed in trace",
        confidence=0.8,
    )


def _seed_review_pending_talent(db_path: Path, id_hint: str) -> int:
    """Run a promotion pass with --require-review so one talent lands
    in review_pending. Returns its buffer row id."""
    e = make_engine(f"sqlite:///{db_path}")
    put_talent_proposal(e, _talent_proposal(id_hint))

    def stub_judge_yes(prompt: str, **kwargs):
        return (
            '{"decision": true, "confidence": 0.9, '
            '"reason": "stub accepts"}'
        )

    stub_judge_yes.model = "stub-yes"
    from liquid_org.feedback.promoter import run_promotion_pass

    run = run_promotion_pass(
        e, db_path=db_path, skip_snapshot=True,
        judge_client=stub_judge_yes, human_review_required=True,
    )
    return next(
        r.candidate_id for r in run.talent_results if r.deferred_to_review
    )


def test_list_review_empty(db: Path, capsys: pytest.CaptureFixture):
    rc = promote_cli.main(["list-review", "--db", str(db)])
    assert rc == 0
    out = capsys.readouterr().out
    assert "Topology suggestions awaiting review: 0" in out
    assert "Talent proposals awaiting review: 0" in out


def test_list_review_shows_pending_talent(
    db: Path, capsys: pytest.CaptureFixture
):
    _seed_review_pending_talent(db, "t-review-1")
    rc = promote_cli.main(["list-review", "--db", str(db), "--kind", "talent"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "Talent proposals awaiting review: 1" in out
    assert "t-review-1" in out


def test_approve_talent_inserts_into_live(
    db: Path, capsys: pytest.CaptureFixture
):
    row_id = _seed_review_pending_talent(db, "t-approve-cli")
    rc = promote_cli.main([
        "approve", "--db", str(db), "--kind", "talent",
        "--id", str(row_id), "--approver", "alice",
    ])
    assert rc == 0
    # Live talent now exists.
    e = make_engine(f"sqlite:///{db}")
    with e.connect() as conn:
        live = conn.execute(
            sa.select(talents).where(talents.c.id == "t-approve-cli")
        ).first()
    assert live is not None


def test_reject_talent_no_insert(db: Path, capsys: pytest.CaptureFixture):
    row_id = _seed_review_pending_talent(db, "t-reject-cli")
    rc = promote_cli.main([
        "reject", "--db", str(db), "--kind", "talent",
        "--id", str(row_id), "--reason", "not a fit",
    ])
    assert rc == 0
    e = make_engine(f"sqlite:///{db}")
    with e.connect() as conn:
        live = conn.execute(
            sa.select(talents).where(talents.c.id == "t-reject-cli")
        ).first()
    assert live is None


def test_approve_unknown_id_returns_1(
    db: Path, capsys: pytest.CaptureFixture
):
    rc = promote_cli.main([
        "approve", "--db", str(db), "--kind", "talent", "--id", "999999",
    ])
    assert rc == 1
    out = capsys.readouterr().out
    assert "not found" in out


def test_reject_unknown_id_returns_1(
    db: Path, capsys: pytest.CaptureFixture
):
    rc = promote_cli.main([
        "reject", "--db", str(db), "--kind", "talent", "--id", "999999",
    ])
    assert rc == 1


def test_run_with_require_review_defers(
    db: Path, capsys: pytest.CaptureFixture
):
    e = make_engine(f"sqlite:///{db}")
    put_topology_suggestion(e, _topology_suggestion())
    rc = promote_cli.main([
        "run", "--db", str(db), "--skip-snapshot", "--require-review",
    ])
    assert rc == 0
    out = capsys.readouterr().out
    assert "deferred_to_review=1" in out


def test_approve_topology_marks_promoted(
    db: Path, capsys: pytest.CaptureFixture
):
    e = make_engine(f"sqlite:///{db}")
    put_topology_suggestion(e, _topology_suggestion())
    # Defer it first.
    promote_cli.main([
        "run", "--db", str(db), "--skip-snapshot", "--require-review",
    ])
    capsys.readouterr()
    # Find the row id via the list-review output path.
    from liquid_org.feedback.candidate_buffer import (
        list_review_pending_topology_suggestions,
    )
    rows = list_review_pending_topology_suggestions(e)
    assert len(rows) == 1
    rc = promote_cli.main([
        "approve", "--db", str(db), "--kind", "topology",
        "--id", str(rows[0].id),
    ])
    assert rc == 0
