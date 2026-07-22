"""v1.5 ROLLBACK-1 — self_mod_revert tool tests.

Exercises `scripts/tools/self_mod_revert.py`:

  - resolving a ledger record by graph_id (and sha / task_key),
  - running `git revert <post_merge_sha>` (subprocess stubbed),
  - flagging `org_graphs.reverted = True` for the resolved graph_id,
  - the `--dry-run` path mutating NOTHING.

Offline: git is monkeypatched; the DB is in-memory; the ledger is a tmp
file (the real `references/` is never touched).
"""

from __future__ import annotations

import json
from pathlib import Path

import sqlalchemy as sa

from liquid_org.orgs.schema import org_graphs
from liquid_org.store.db import create_all, make_engine
from scripts.tools import self_mod_revert as smr


def _engine():
    engine = make_engine("sqlite:///:memory:")
    create_all(engine)
    return engine


def _seed_graph(engine, graph_id: str, *, reverted=None) -> None:
    values = {
        "id": graph_id,
        "task_signature_v2": {
            "embedding": "x",
            "tool_requirements": [],
            "decision_depth": "one-shot",
            "output_modality": "code-patch",
        },
        "runtime_config": {"runtime": "langgraph", "topology": "linear"},
        "raw_outcome": {"task_class": "self_mod", "axes": {"composite": 1.0}},
    }
    if reverted is not None:
        values["reverted"] = reverted
    with engine.begin() as conn:
        conn.execute(org_graphs.insert().values(**values))


def _write_ledger(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record) + "\n")


def _ledger_record(**overrides) -> dict:
    rec = {
        "timestamp_iso": "2026-06-01T12:00:00+00:00",
        "graph_id": "g-merged",
        "task_key": "seed-flag",
        "pre_merge_sha": "preSHA000",
        "post_merge_sha": "postSHA111",
        "composite_raw": 0.87,
        "composite_z": 1.23,
        "judge_decision": True,
        "coverage": None,
        "mode": "bridge",
        "bridge_kind": "claude-code",
        "auto_merge": True,
    }
    rec.update(overrides)
    return rec


def _read_reverted(engine, graph_id: str):
    with engine.begin() as conn:
        return conn.execute(
            sa.select(org_graphs.c.reverted).where(org_graphs.c.id == graph_id)
        ).scalar_one()


# ---------------------------------------------------------------------------
# revert by graph_id: sets reverted=True AND git-reverts the post_merge_sha
# ---------------------------------------------------------------------------


def test_revert_by_graph_id_sets_reverted_and_git_reverts(tmp_path, monkeypatch):
    engine = _engine()
    _seed_graph(engine, "g-merged", reverted=False)
    ledger = tmp_path / "self_mod_ledger.jsonl"
    _write_ledger(ledger, _ledger_record())

    captured: dict = {}

    def fake_git_revert(post_merge_sha, *, repo_root):
        captured["sha"] = post_merge_sha
        captured["repo_root"] = repo_root
        return True, "[main 1234567] Revert ..."

    monkeypatch.setattr(smr, "_git_revert", fake_git_revert)

    rc = smr.revert_self_mod(
        "g-merged",
        engine=engine,
        repo_root=tmp_path,
        ledger_path=ledger,
        dry_run=False,
    )

    assert rc == 0
    # git revert invoked with the post_merge_sha from the ledger.
    assert captured["sha"] == "postSHA111"
    # DB row flagged reverted.
    assert _read_reverted(engine, "g-merged") is True


def test_revert_by_sha_prefix_resolves(tmp_path, monkeypatch):
    """A sha (or prefix) argument resolves the same record by
    post_merge_sha."""
    engine = _engine()
    _seed_graph(engine, "g-merged", reverted=False)
    ledger = tmp_path / "self_mod_ledger.jsonl"
    _write_ledger(ledger, _ledger_record())

    monkeypatch.setattr(
        smr, "_git_revert", lambda sha, *, repo_root: (True, "ok")
    )

    rc = smr.revert_self_mod(
        "postSHA",  # prefix of postSHA111
        engine=engine, repo_root=tmp_path, ledger_path=ledger,
    )
    assert rc == 0
    assert _read_reverted(engine, "g-merged") is True


# ---------------------------------------------------------------------------
# --dry-run mutates nothing
# ---------------------------------------------------------------------------


def test_revert_dry_run_does_not_mutate(tmp_path, monkeypatch):
    engine = _engine()
    _seed_graph(engine, "g-merged", reverted=False)
    ledger = tmp_path / "self_mod_ledger.jsonl"
    _write_ledger(ledger, _ledger_record())

    # If git revert is reached in dry-run, fail loudly.
    def boom(*a, **kw):
        raise AssertionError("dry-run must NOT invoke git revert")

    monkeypatch.setattr(smr, "_git_revert", boom)

    rc = smr.revert_self_mod(
        "g-merged",
        engine=engine,
        repo_root=tmp_path,
        ledger_path=ledger,
        dry_run=True,
    )

    assert rc == 0
    # DB untouched — still False, not True.
    assert _read_reverted(engine, "g-merged") is False


def test_revert_unknown_target_returns_error(tmp_path, monkeypatch):
    """No matching ledger record → non-zero exit, no git, no DB write."""
    engine = _engine()
    _seed_graph(engine, "g-merged", reverted=False)
    ledger = tmp_path / "self_mod_ledger.jsonl"
    _write_ledger(ledger, _ledger_record())

    monkeypatch.setattr(
        smr, "_git_revert",
        lambda *a, **kw: (_ for _ in ()).throw(AssertionError("should not revert")),
    )

    rc = smr.revert_self_mod(
        "does-not-exist",
        engine=engine, repo_root=tmp_path, ledger_path=ledger,
    )
    assert rc != 0
    assert _read_reverted(engine, "g-merged") is False
