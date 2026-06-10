"""v1.5 ROLLBACK-1 — self-mod audit ledger + evidence-panel tests.

Covers the rollback-grade audit trail added to
`liquid_org.orchestration.self_mod.run_self_mod_attempt`:

  - the auto-merge commit BODY gains an evidence panel (subject line
    stays byte-identical — asserted elsewhere by the judge-gate tests
    that still pass);
  - a JSONL ledger line is appended ONLY on the auto-merge SUCCESS path,
    carrying pre/post merge SHAs + grading evidence;
  - the human-review-gated path (auto_merge=False, no merge) appends
    NOTHING.

All git / subprocess / FS effects are stubbed so the tests run offline.
The ledger is pointed at a tmp dir via the `ledger_path=` kwarg so the
real `references/` is never touched.
"""

from __future__ import annotations

import json
from pathlib import Path

from liquid_org.orchestration import self_mod as sm


class FakeJudgeClient:
    def __init__(self, response: str) -> None:
        self.response = response
        self.call_count = 0

    def __call__(self, prompt: str, *, max_tokens: int = 2048, temperature=None) -> str:
        self.call_count += 1
        return self.response


def _task() -> sm.SelfModTask:
    return sm.SelfModTask(
        key="ledger-test",
        description="A toy refactor task.",
        target_files=("foo.py",),
        predicate=lambda _root: False,
        # Force the coverage gate to be skipped (foo.py isn't imported by
        # tests/), so the judge precondition + merge gate clear without a
        # real coverage subprocess.
        coverage_expected="uncovered",
    )


def _bare_diff() -> str:
    return "--- a/foo.py\n+++ b/foo.py\n@@ -1 +1 @@\n-old\n+new\n"


def _stub_pipeline(
    monkeypatch, *, diff: str, tests_passed: bool = True, real_commit: bool = False
):
    """Stub the self-mod pipeline up to (but not including) the merge +
    ledger logic under test. `real_commit=False` stubs the commit/amend
    helpers; set True to exercise the real `_amend_commit_evidence` argv
    (with `subprocess.run` itself stubbed by the caller)."""
    monkeypatch.setattr(
        sm, "compose_and_run",
        lambda *a, **kw: ("g-led123", {"artifacts": {sm.PROPOSER_TALENT_ID: diff}}, {}),
    )
    monkeypatch.setattr(sm, "extract_diff", lambda _o: diff)
    monkeypatch.setattr(sm, "apply_diff", lambda *a, **kw: (True, "ok"))
    monkeypatch.setattr(sm, "write_patch_artifact", lambda *a, **kw: None)
    monkeypatch.setattr(sm, "write_grader_artifact", lambda *a, **kw: None)
    monkeypatch.setattr(
        sm, "_make_worktree", lambda *a, **kw: (Path("/tmp/fake-wt"), "self-mod/test")
    )
    monkeypatch.setattr(sm, "_run_pytest_in", lambda *a, **kw: (tests_passed, "1 passed"))
    monkeypatch.setattr(sm, "record_outcome_for_graph", lambda *a, **kw: {"composite": 1.23})
    monkeypatch.setattr(
        sm, "grader_result_to_axes", lambda *a, **kw: {"composite": 0.87}
    )
    monkeypatch.setattr(sm, "_enrich_task_with_repo_context", lambda desc, snaps: desc)
    monkeypatch.setattr(sm, "load_topology_for_graph", lambda *a, **kw: None)
    # ruff invocation runs subprocess against /tmp/fake-wt; stub it.
    monkeypatch.setattr(
        sm.subprocess, "run",
        lambda *a, **kw: _FakeProc(0, "", ""),
        raising=True,
    )
    if not real_commit:
        monkeypatch.setattr(sm, "_commit_in_worktree", lambda *a, **kw: (True, "ok"))
        monkeypatch.setattr(sm, "_amend_commit_evidence", lambda *a, **kw: (True, "ok"))


class _FakeProc:
    def __init__(self, returncode: int, stdout: str, stderr: str) -> None:
        self.returncode = returncode
        self.stdout = stdout
        self.stderr = stderr


# ---------------------------------------------------------------------------
# 1. commit body evidence panel
# ---------------------------------------------------------------------------


def test_commit_body_contains_evidence_panel(tmp_path, monkeypatch):
    """The git commit (amend) that lands the self-mod on main must carry
    the evidence panel in its BODY. We capture every `git commit` argv
    via a subprocess stub and assert the panel keys are present."""
    captured_commit_messages: list[str] = []

    def fake_run(cmd, *a, **kw):
        # Capture the message arg of any `git commit ... -m <msg>`.
        if (
            isinstance(cmd, list)
            and "commit" in cmd
            and "-m" in cmd
        ):
            captured_commit_messages.append(cmd[cmd.index("-m") + 1])
        # The amend + initial commit + ruff + merge all go through here.
        return _FakeProc(0, "ok", "")

    _stub_pipeline(monkeypatch, diff=_bare_diff(), real_commit=True)
    # Override the blanket subprocess stub with the capturing one AND
    # stub the merge so the amend path is reached but no real git runs.
    monkeypatch.setattr(sm.subprocess, "run", fake_run, raising=True)
    monkeypatch.setattr(
        sm, "_auto_merge_to_main",
        lambda *a, **kw: (
            # mimic the in-place SHA mutation + return value
            kw.get("ledger_record", {}).update(
                {"pre_merge_sha": "aaa", "post_merge_sha": "bbb"}
            ) or (True, "bbb")
        ),
    )

    judge = FakeJudgeClient('{"decision": true, "confidence": 0.9, "reason": "real"}')
    result = sm.run_self_mod_attempt(
        _task(), engine=None, repo_root=tmp_path,
        auto_merge=True, judge_client=judge,
        now="2026-06-01T12:00:00+00:00", mode="stub",
        ledger_path=tmp_path / "ledger.jsonl",
    )

    assert result.merged is True
    # The amended commit message (last `git commit` argv) must carry the
    # panel. There may be two commits (initial + amend); search all.
    body = "\n".join(captured_commit_messages)
    assert "self-mod: ledger-test (graph=g-led123)" in body  # subject unchanged
    assert "composite_raw=" in body
    assert "composite_z=" in body
    assert "ruff_ok=" in body
    assert "pytest=" in body
    assert "ast=" in body
    assert "judge=" in body
    assert "coverage=" in body
    assert "auto_merge=True" in body
    assert "mode=" in body


# ---------------------------------------------------------------------------
# 2. ledger line written on auto-merge success
# ---------------------------------------------------------------------------


def test_ledger_jsonl_written_on_auto_merge(tmp_path, monkeypatch):
    """A stubbed auto-merge must append exactly one JSONL line carrying
    all required keys, with pre_merge_sha != post_merge_sha."""
    ledger = tmp_path / "references" / "self_mod_ledger.jsonl"

    _stub_pipeline(monkeypatch, diff=_bare_diff(), real_commit=False)

    # Real `_auto_merge_to_main` with git stubbed: emit distinct SHAs for
    # the two `rev-parse HEAD` calls (pre / post) and success everywhere.
    rev_parse_returns = iter(["preSHA000", "preSHA000", "postSHA111"])

    def fake_run(cmd, *a, **kw):
        if isinstance(cmd, list) and "rev-parse" in cmd:
            try:
                return _FakeProc(0, next(rev_parse_returns), "")
            except StopIteration:
                return _FakeProc(0, "postSHA111", "")
        # merge-base --is-ancestor / checkout / merge / worktree remove
        return _FakeProc(0, "ok", "")

    monkeypatch.setattr(sm.subprocess, "run", fake_run, raising=True)

    judge = FakeJudgeClient('{"decision": true, "confidence": 0.9, "reason": "real"}')
    result = sm.run_self_mod_attempt(
        _task(), engine=None, repo_root=tmp_path,
        auto_merge=True, judge_client=judge,
        now="2026-06-01T12:00:00+00:00", mode="bridge",
        bridge_kind="claude-code",
        ledger_path=ledger,
    )

    assert result.merged is True
    assert result.ledger_path == str(ledger)
    assert result.pre_merge_sha == "preSHA000"
    assert result.post_merge_sha == "postSHA111"
    assert result.mode == "bridge"
    assert result.bridge_kind == "claude-code"

    assert ledger.exists()
    lines = [ln for ln in ledger.read_text().splitlines() if ln.strip()]
    assert len(lines) == 1
    rec = json.loads(lines[0])
    for key in (
        "timestamp_iso", "graph_id", "task_key", "pre_merge_sha",
        "post_merge_sha", "composite_raw", "composite_z", "judge_decision",
        "coverage", "mode", "bridge_kind", "auto_merge",
    ):
        assert key in rec, f"ledger record missing key: {key}"
    assert rec["pre_merge_sha"] != rec["post_merge_sha"]
    assert rec["pre_merge_sha"] == "preSHA000"
    assert rec["post_merge_sha"] == "postSHA111"
    assert rec["auto_merge"] is True
    assert rec["timestamp_iso"] == "2026-06-01T12:00:00+00:00"
    assert rec["graph_id"] == "g-led123"
    assert rec["task_key"] == "ledger-test"
    assert rec["judge_decision"] is True


# ---------------------------------------------------------------------------
# 3. no ledger line on the human-review-gated path
# ---------------------------------------------------------------------------


def test_no_ledger_line_when_auto_merge_false(tmp_path, monkeypatch):
    """auto_merge=False means no merge happened — the ledger (the
    rollback record of a MERGE) must not gain a line."""
    ledger = tmp_path / "references" / "self_mod_ledger.jsonl"
    _stub_pipeline(monkeypatch, diff=_bare_diff(), real_commit=False)
    # If `_auto_merge_to_main` is reached at all, fail loudly.
    monkeypatch.setattr(
        sm, "_auto_merge_to_main",
        lambda *a, **kw: (_ for _ in ()).throw(
            AssertionError("auto_merge=False must not reach the merge step")
        ),
    )

    result = sm.run_self_mod_attempt(
        _task(), engine=None, repo_root=tmp_path,
        auto_merge=False,
        now="2026-06-01T12:00:00+00:00",
        ledger_path=ledger,
    )

    assert result.merged is False
    assert result.ledger_path is None
    assert result.pre_merge_sha is None
    assert result.post_merge_sha is None
    assert not ledger.exists()
