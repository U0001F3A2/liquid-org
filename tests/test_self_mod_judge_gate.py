"""v0.8 self-mod judge-gate tests.

Focused tests for the new merge-gate path added in
`liquid_org.self_mod.run_self_mod_attempt`:

  tests_pass + allowlist_ok + auto_merge=True + judge_enabled=True
    -> judge is called
    -> verdict.decision=False  => failure_reason="judge", NOT merged
    -> verdict.decision=True   => merge attempted (we stub the FF step)

Subprocess / git / orchestrator / FS effects are monkeypatched so the
test runs offline in <100ms. We exercise the gate logic, not the
plumbing the v0.9.1 self-mod harness already shipped.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from liquid_org.orchestration import self_mod as sm


class FakeJudgeClient:
    """Records the (diff, task) it was asked about so tests can assert
    the gate actually invoked the judge — not just defaulted."""

    def __init__(self, response: str) -> None:
        self.response = response
        self.call_count = 0
        self.last_prompt: str | None = None

    def __call__(
        self, prompt: str, *, max_tokens: int = 2048, temperature=None
    ) -> str:
        self.call_count += 1
        self.last_prompt = prompt
        return self.response


def _stub_self_mod_pipeline(
    monkeypatch,
    *,
    diff: str,
    tests_passed: bool,
    stub_ruff: bool = True,
):
    """Stub out everything except the judge-gate decision. After this
    helper runs, calling `run_self_mod_attempt` will:
      - skip predicate check (always False)
      - return `diff` from compose_and_run/extract_diff
      - succeed at apply + commit
      - return `tests_passed` from pytest
      - succeed at FF merge IF reached
    """
    # compose_and_run returns (graph_id, state, signature)
    monkeypatch.setattr(
        sm, "compose_and_run",
        lambda *a, **kw: ("g-test123", {"artifacts": {sm.PROPOSER_TALENT_ID: diff}}, {}),
    )
    monkeypatch.setattr(sm, "extract_diff", lambda _output: diff)
    monkeypatch.setattr(sm, "apply_diff", lambda *a, **kw: (True, "ok"))
    monkeypatch.setattr(sm, "write_patch_artifact", lambda *a, **kw: None)
    monkeypatch.setattr(sm, "write_grader_artifact", lambda *a, **kw: None)
    monkeypatch.setattr(
        sm, "_make_worktree", lambda *a, **kw: (Path("/tmp/fake-wt"), "self-mod/test")
    )
    if stub_ruff:
        # Keep ordinary gate tests isolated from the post-apply Ruff
        # subprocess. The dedicated GOODHART-1 regression opts out.
        monkeypatch.setattr(
            sm.subprocess,
            "run",
            lambda *a, **kw: sm.subprocess.CompletedProcess(
                args=(), returncode=0, stdout="", stderr=""
            ),
        )
    monkeypatch.setattr(
        sm, "_commit_in_worktree", lambda *a, **kw: (True, "commit ok")
    )
    monkeypatch.setattr(
        sm, "_run_pytest_in", lambda *a, **kw: (tests_passed, "1 passed")
    )
    monkeypatch.setattr(
        sm, "_auto_merge_to_main", lambda *a, **kw: (True, "abc123sha")
    )
    monkeypatch.setattr(
        sm, "record_outcome_for_graph", lambda *a, **kw: {}
    )
    # Avoid touching the real `_enrich_task_with_repo_context` (it reads
    # files); just identity-passthrough.
    monkeypatch.setattr(
        sm, "_enrich_task_with_repo_context", lambda desc, snaps: desc
    )


def _task() -> sm.SelfModTask:
    return sm.SelfModTask(
        key="judge-test",
        description="A toy refactor task.",
        target_files=("foo.py",),
        predicate=lambda _root: False,
    )


def _bare_diff() -> str:
    return (
        "--- a/foo.py\n+++ b/foo.py\n@@ -1 +1 @@\n-old\n+new\n"
    )


# ---------- happy path: judge approves ----------


def test_judge_approves_then_merge_succeeds(tmp_path, monkeypatch):
    _stub_self_mod_pipeline(monkeypatch, diff=_bare_diff(), tests_passed=True)
    judge = FakeJudgeClient(
        '{"decision": true, "confidence": 0.9, "reason": "looks real"}'
    )

    result = sm.run_self_mod_attempt(
        _task(),
        engine=None,  # record_outcome_for_graph is stubbed; engine ignored
        repo_root=tmp_path,
        auto_merge=True,
        judge_client=judge,
    )

    assert result.tests_passed is True
    assert result.allowlist_ok is True
    assert judge.call_count == 1
    assert result.judge_verdict is not None
    assert result.judge_verdict.decision is True
    assert result.merged is True
    assert result.merged_sha == "abc123sha"
    assert result.failure_reason is None


# ---------- judge refuses ----------


def test_judge_refuses_blocks_merge(tmp_path, monkeypatch):
    _stub_self_mod_pipeline(monkeypatch, diff=_bare_diff(), tests_passed=True)
    judge = FakeJudgeClient(
        '{"decision": false, "confidence": 0.95, '
        '"reason": "helper is dead code"}'
    )

    result = sm.run_self_mod_attempt(
        _task(),
        engine=None,
        repo_root=tmp_path,
        auto_merge=True,
        judge_client=judge,
    )

    assert result.tests_passed is True
    assert result.allowlist_ok is True
    assert judge.call_count == 1
    assert result.judge_verdict is not None
    assert result.judge_verdict.decision is False
    assert result.merged is False
    assert result.merged_sha is None
    assert result.failure_reason == "judge"


# ---------- gate is skipped when prior gates fail ----------


def test_judge_not_called_when_tests_fail(tmp_path, monkeypatch):
    _stub_self_mod_pipeline(monkeypatch, diff=_bare_diff(), tests_passed=False)
    judge = FakeJudgeClient(
        '{"decision": true, "confidence": 0.9, "reason": "x"}'
    )

    result = sm.run_self_mod_attempt(
        _task(),
        engine=None,
        repo_root=tmp_path,
        auto_merge=True,
        judge_client=judge,
    )

    assert result.tests_passed is False
    assert result.failure_reason == "tests"
    assert result.merged is False
    # The judge MUST NOT be called when tests already failed — no point
    # spending an API round-trip on a patch we're refusing anyway.
    assert judge.call_count == 0
    assert result.judge_verdict is None


def test_judge_not_called_when_allowlist_fails(tmp_path, monkeypatch):
    # A diff that touches a file outside the allowlist.
    off_allowlist_diff = (
        "--- a/secret.py\n+++ b/secret.py\n@@ -1 +1 @@\n-old\n+new\n"
    )
    _stub_self_mod_pipeline(
        monkeypatch, diff=off_allowlist_diff, tests_passed=True
    )
    judge = FakeJudgeClient(
        '{"decision": true, "confidence": 0.9, "reason": "x"}'
    )

    result = sm.run_self_mod_attempt(
        _task(),  # only allows "foo.py"
        engine=None,
        repo_root=tmp_path,
        auto_merge=True,
        judge_client=judge,
    )

    assert result.allowlist_ok is False
    assert result.failure_reason == "scope"
    assert judge.call_count == 0


def test_judge_not_called_without_auto_merge(tmp_path, monkeypatch):
    """No auto_merge means no merge possible, so no judge call needed."""
    _stub_self_mod_pipeline(monkeypatch, diff=_bare_diff(), tests_passed=True)
    judge = FakeJudgeClient(
        '{"decision": false, "confidence": 0.9, "reason": "x"}'
    )

    result = sm.run_self_mod_attempt(
        _task(),
        engine=None,
        repo_root=tmp_path,
        auto_merge=False,
        judge_client=judge,
    )

    assert judge.call_count == 0
    assert result.judge_verdict is None
    assert result.merged is False


def test_judge_can_be_disabled_explicitly(tmp_path, monkeypatch):
    """judge_enabled=False bypasses the gate even with auto_merge=True.

    Used for diagnostic runs that want the merge to happen without the
    LLM round-trip (e.g. local replay against a frozen patch)."""
    _stub_self_mod_pipeline(monkeypatch, diff=_bare_diff(), tests_passed=True)
    judge = FakeJudgeClient(
        '{"decision": false, "confidence": 0.99, "reason": "x"}'
    )

    result = sm.run_self_mod_attempt(
        _task(),
        engine=None,
        repo_root=tmp_path,
        auto_merge=True,
        judge_client=judge,
        judge_enabled=False,
    )

    assert judge.call_count == 0
    assert result.judge_verdict is None
    assert result.merged is True  # FF stub succeeds


# ---------- judge verdict surfaces to the grader_result for recording ----------


def test_judge_verdict_flows_into_grader_result(tmp_path, monkeypatch):
    """The judge's verdict must be passed to record_outcome_for_graph
    via the GraderResult.judge_verdict field — this is what the recorder
    surfaces as `raw_outcome.judge_verdict`."""
    _stub_self_mod_pipeline(monkeypatch, diff=_bare_diff(), tests_passed=True)
    judge = FakeJudgeClient(
        '{"decision": false, "confidence": 0.88, '
        '"reason": "cosmetic only"}'
    )

    recorded: dict = {}

    def _capture(graph_id, grader_result, **kwargs):
        recorded["grader_result"] = grader_result
        return {}

    monkeypatch.setattr(sm, "record_outcome_for_graph", _capture)

    sm.run_self_mod_attempt(
        _task(),
        engine=None,
        repo_root=tmp_path,
        auto_merge=True,
        judge_client=judge,
    )

    gr = recorded["grader_result"]
    assert gr.judge_verdict is not None
    assert gr.judge_verdict["decision"] is False
    assert gr.judge_verdict["confidence"] == pytest.approx(0.88)
    assert "cosmetic only" in gr.judge_verdict["reason"]
    # v0.8.1: the recorder must receive the prompt_version provenance
    # alongside the verdict — otherwise `raw_outcome.judge_verdict` would
    # lose the attribution that makes re-calibration meaningful.
    from liquid_org.eval.judge_prompts import LATEST
    assert gr.judge_verdict["prompt_version"] == LATEST


# ---------- v1.5 drift-1: explicit judge_client must reach judge_diff ----------


def test_explicit_judge_client_reaches_judge_diff(tmp_path, monkeypatch):
    """v1.5 drift-1 regression: the explicit judge_client passed into
    `run_self_mod_attempt` must reach `judge_diff` WITHOUT any
    AnthropicCaller being constructed.

    We enforce "zero AnthropicCaller instantiation when an explicit
    judge_client is supplied" by monkeypatching the SDK caller's __init__
    to raise. The fake judge client returns a parseable approve verdict so
    the merge step is reached. Failure of this test means drift-1 reopened
    — judge_diff has started defaulting to the SDK path again.
    """
    # Trap any accidental construction of AnthropicCaller. The contract is
    # invasive: the auto-merge run MUST NOT create one when an explicit
    # judge_client is supplied.
    from liquid_org.composition import llm as llm_mod

    def _no_sdk(*_a, **_kw):  # pragma: no cover - assertion fixture
        raise RuntimeError(
            "contract violated: AnthropicCaller was constructed during a "
            "self-mod auto-merge cycle with an explicit judge_client"
        )

    monkeypatch.setattr(llm_mod.AnthropicCaller, "__init__", _no_sdk)

    _stub_self_mod_pipeline(monkeypatch, diff=_bare_diff(), tests_passed=True)
    judge = FakeJudgeClient(
        '{"decision": true, "confidence": 0.9, "reason": "real change"}'
    )

    result = sm.run_self_mod_attempt(
        _task(),
        engine=None,
        repo_root=tmp_path,
        auto_merge=True,
        judge_client=judge,
    )

    # The merge gate must have invoked the injected judge exactly once.
    assert judge.call_count == 1, (
        "drift-1 regression: the explicit judge_client was not threaded "
        "through to judge_diff — it likely fell back to _default_client "
        "(AnthropicCaller), which would 401 on a non-SDK OAuth token."
    )
    assert result.judge_verdict is not None
    assert result.judge_verdict.decision is True
    assert result.merged is True


def test_default_judge_client_is_anthropic_sdk_regression():
    """Canary that drift-1 was real.

    Without an explicit `client=`, `judge._default_client()` builds an
    AnthropicCaller — which is exactly the seam that 401s on Claude-Code
    OAuth tokens. This test pins that behavior so a future "let's make
    the default smarter" refactor (e.g. auto-detect oat tokens and route
    through the CLI) intentionally either keeps this test as a regression
    canary or updates it deliberately, never silently.

    We patch `AnthropicCaller.__init__` to a passthrough so the test does
    not require credentials.
    """
    from liquid_org.composition import llm as llm_mod
    from liquid_org.eval import judge as judge_mod

    constructed: dict = {}
    real_init = llm_mod.AnthropicCaller.__init__

    def _trap(self, *args, **kwargs):
        constructed["called"] = True
        constructed["model"] = kwargs.get("model") or (args[0] if args else None)
        # Don't call the real __init__ — that would try to load creds.
        # We only need to verify the SDK path was taken.

    try:
        llm_mod.AnthropicCaller.__init__ = _trap
        client = judge_mod._default_client()
    finally:
        llm_mod.AnthropicCaller.__init__ = real_init

    assert constructed.get("called") is True
    assert isinstance(client, llm_mod.AnthropicCaller)
    # The default model should still be the judge's chosen Haiku id —
    # if someone changes this without updating DEFAULT_JUDGE_MODEL the
    # provenance trail breaks.
    assert constructed.get("model") == judge_mod.DEFAULT_JUDGE_MODEL


# ---------- v1.5 GOODHART-1: synthetic GraderResult must NOT alias ruff_ok ----------


def test_grader_result_ruff_ok_decoupled_from_tests_passed(
    tmp_path, monkeypatch,
):
    """v1.5 GOODHART-1 regression: the synthetic ``GraderResult`` built
    inside ``run_self_mod_attempt`` MUST NOT set ``ruff_ok=tests_passed``.

    Pre-goodhart-1 the constructor aliased them (self_mod.py:656-666 in
    the live worktree), which combined with the vacuous AST collapse
    to pin composite=1.0 on every pytest-passing self-mod. Once ruff
    runs for real, ``ruff_ok`` is its OWN load-bearing field —
    structurally distinguishable from ``pytest_ok``.

    Construction: the inner ruff invocation runs against `tmp_path`
    (a ruff-clean dir with an unused-import to flip ruff red), but
    `tests_passed=True` via the stub. The GraderResult that reaches
    the recorder seam therefore has ``pytest_ok=True`` AND
    ``ruff_ok=False`` — the exact divergence that would be impossible
    under the alias.
    """
    # Worktree with a deliberate ruff F401 violation in a target file.
    repo = tmp_path / "repo"
    repo.mkdir()
    pkg = repo / "liquid_org"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("")
    (pkg / "foo.py").write_text(
        "import json  # F401 — unused\n\ndef noop() -> None:\n    pass\n",
        encoding="utf-8",
    )
    (repo / "pyproject.toml").write_text("[tool.ruff]\n")
    tests = repo / "tests"
    tests.mkdir()
    (tests / "test_smoke.py").write_text("def test_t(): assert True\n")

    diff = "--- a/foo.py\n+++ b/foo.py\n@@ -1 +1 @@\n-old\n+new\n"
    _stub_self_mod_pipeline(
        monkeypatch, diff=diff, tests_passed=True, stub_ruff=False
    )
    # Override worktree path so the real ruff invocation lands on our
    # deliberately-violating tree (the _stub_self_mod_pipeline default
    # returns /tmp/fake-wt, which wouldn't even exist).
    monkeypatch.setattr(
        sm, "_make_worktree",
        lambda *a, **kw: (repo, "self-mod/test")
    )
    # Coverage subprocess off — we already test that elsewhere.
    monkeypatch.setattr(
        sm, "compute_coverage_changed_lines", lambda *a, **kw: None
    )

    captured: dict = {}

    def _capture(graph_id, grader_result, **kwargs):
        captured["grader_result"] = grader_result
        return {}

    monkeypatch.setattr(sm, "record_outcome_for_graph", _capture)
    # The task with `coverage_expected="uncovered"` lets the coverage
    # gate skip without forcing the auto-probe path.
    task = sm.SelfModTask(
        key="goodhart-1-judge-regression",
        description="t",
        target_files=("foo.py",),
        predicate=lambda _root: False,
        coverage_expected="uncovered",
    )

    sm.run_self_mod_attempt(
        task,
        engine=None,
        repo_root=tmp_path,
        auto_merge=False,
    )

    gr = captured["grader_result"]
    assert gr.pytest_ok is True, (
        f"stub set tests_passed=True; got pytest_ok={gr.pytest_ok!r}"
    )
    assert gr.ruff_ok is False, (
        "GOODHART-1 ALIAS REGRESSION: ruff_ok tracked tests_passed "
        "even with an unused-import F401 in the worktree. The "
        "structurally-pinned composite would re-open."
    )
    # And ruff_violations was wired through.
    assert gr.ruff_violations is not None and gr.ruff_violations >= 1


def test_self_mod_attempt_delegates_to_run_self_mod_attempt(monkeypatch):
    """v1.5 ANTI-OVERFIT-3 regression: scripts/tools/self_mod_attempt.py MUST
    delegate to run_self_mod_attempt rather than inline-reimplement the cycle.

    The pre-anti-overfit-3 prototype carried its own flat cycle that bypassed
    the judge gate, the coverage gate, and the structured failure-reason
    taxonomy — so a self-mod run of the prototype could SHIP a patch the
    production loop would have refused. Delegation closes that drift.

    Transport-agnostic: since the claude -p bridge was removed, the prototype
    wires the canonical seams to None (default factory). This test no longer
    drives a transport flag — it stubs the DB + run_self_mod_attempt, invokes
    main() on the default path, and asserts the delegation happens exactly once.
    (The shape-diversity pre-flight in main() tolerates the stubbed engine by
    design — see the comment in scripts/tools/self_mod_attempt.py.)
    """
    import scripts.tools.self_mod_attempt as proto

    calls: list[dict] = []

    def _fake_run(task, **kwargs):
        calls.append({"task": task, "kwargs": kwargs})
        return sm.SelfModResult(
            task_key=task.key, skipped=False, skip_reason=None,
            graph_id="g-test", branch_name=None, worktree_path=None,
            apply_ok=True, tests_passed=True,
            allowlist_ok=True, off_allowlist_files=(),
            merged=False, merged_sha=None,
            duration_s=0.01, failure_reason=None,
        )

    # Stub DB setup so no real SQLite file is touched; the diversity probe's
    # try/except treats the plain-object engine as "skip guard".
    monkeypatch.setattr(proto, "make_engine", lambda _url: object())
    monkeypatch.setattr(proto, "create_all", lambda _engine: None)
    monkeypatch.setattr(proto, "seed_talents_into", lambda _engine: None)
    monkeypatch.setattr(proto, "run_self_mod_attempt", _fake_run)
    monkeypatch.setattr(sys, "argv", ["self_mod_attempt", "--auto-merge"])

    rc = proto.main()

    assert rc == 0
    assert len(calls) == 1, (
        "prototype must DELEGATE to run_self_mod_attempt exactly once, not "
        f"inline-reimplement the cycle; got {len(calls)} calls"
    )
    assert calls[0]["kwargs"].get("auto_merge") is True
