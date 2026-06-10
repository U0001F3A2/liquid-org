"""ClaudeCodeCaller + SignatureCache tests — subprocess fully mocked, no CLI.

These cover the v1.5 live-model bridge: routing the LLMCaller seam through
the `claude -p` CLI (the only live-model path while the direct-API token is
401), plus the signature cache that compensates for the CLI's lack of a
`--temperature` flag.
"""

from __future__ import annotations

import json
import subprocess
from types import SimpleNamespace

import pytest

from liquid_org.composition.llm import ClaudeCodeCaller
from liquid_org.composition.signature import (
    SignatureCache,
    extract_signature,
)


def _wrapper(result: str, *, is_error: bool = False, model: str = "claude-opus-4-7") -> str:
    """Build a `claude -p --output-format json` stdout wrapper."""
    return json.dumps(
        {
            "type": "result",
            "is_error": is_error,
            "api_error_status": None,
            "result": result,
            "usage": {"input_tokens": 11, "output_tokens": 22},
            "modelUsage": {model: {"input_tokens": 11, "output_tokens": 22}},
        }
    )


class _FakeRun:
    """Captures the cmd + stdin, returns a prepared CompletedProcess."""

    def __init__(self, stdout: str, *, returncode: int = 0):
        self.stdout = stdout
        self.returncode = returncode
        self.seen_cmd: list[str] | None = None
        self.seen_input: str | None = None
        self.seen_cwd: str | None = None

    def __call__(self, cmd, *, input=None, capture_output=None, text=None, timeout=None, cwd=None):
        self.seen_cmd = cmd
        self.seen_input = input
        self.seen_cwd = cwd
        return SimpleNamespace(returncode=self.returncode, stdout=self.stdout, stderr="")


def test_call_returns_result_and_passes_prompt_via_stdin(monkeypatch):
    fake = _FakeRun(_wrapper("hello world"))
    monkeypatch.setattr(subprocess, "run", fake)

    caller = ClaudeCodeCaller(model="opus")
    out = caller("do the thing")

    assert out == "hello world"
    # Prompt goes over stdin (org prompts get long — argv is risky).
    assert fake.seen_input == "do the thing"
    # Single-shot + safe flags are present.
    assert fake.seen_cmd[:2] == ["claude", "-p"]
    assert "--tools" in fake.seen_cmd
    tools_val = fake.seen_cmd[fake.seen_cmd.index("--tools") + 1]
    assert tools_val == ""  # all tools disabled => no recursion
    assert fake.seen_cmd[fake.seen_cmd.index("--model") + 1] == "opus"
    assert "--output-format" in fake.seen_cmd
    assert "--no-session-persistence" in fake.seen_cmd
    assert "--strict-mcp-config" in fake.seen_cmd


def test_json_only_uses_json_system_prompt(monkeypatch):
    fake = _FakeRun(_wrapper("{}"))
    monkeypatch.setattr(subprocess, "run", fake)

    ClaudeCodeCaller(json_only=True)("x")
    sys_prompt = fake.seen_cmd[fake.seen_cmd.index("--system-prompt") + 1]
    assert "JSON" in sys_prompt and "fences" in sys_prompt


def test_default_mode_uses_text_system_prompt(monkeypatch):
    fake = _FakeRun(_wrapper("ok"))
    monkeypatch.setattr(subprocess, "run", fake)

    ClaudeCodeCaller()("x")
    sys_prompt = fake.seen_cmd[fake.seen_cmd.index("--system-prompt") + 1]
    assert "JSON" not in sys_prompt


def test_temperature_and_max_tokens_accepted_but_not_forwarded(monkeypatch):
    """The CLI exposes neither flag; the args must be accepted (Protocol
    compatibility) and silently dropped, never crash."""
    fake = _FakeRun(_wrapper("ok"))
    monkeypatch.setattr(subprocess, "run", fake)

    ClaudeCodeCaller()("x", max_tokens=512, temperature=0.0)
    assert "--temperature" not in fake.seen_cmd
    assert "--max-tokens" not in fake.seen_cmd


def test_records_usage_with_authoritative_model_id(monkeypatch):
    """record_usage must log the modelUsage key (e.g. claude-opus-4-7), not
    the CLI alias 'opus' — the model body text is an unreliable self-report."""
    fake = _FakeRun(_wrapper("ok", model="claude-opus-4-7"))
    monkeypatch.setattr(subprocess, "run", fake)

    seen: list[tuple] = []
    import liquid_org.runtime.safety as safety_mod

    monkeypatch.setattr(safety_mod, "record_usage", lambda m, i, o: seen.append((m, i, o)))

    ClaudeCodeCaller(model="opus")("x")
    assert seen == [("claude-opus-4-7", 11, 22)]


def test_is_error_raises(monkeypatch):
    fake = _FakeRun(_wrapper("boom", is_error=True))
    monkeypatch.setattr(subprocess, "run", fake)
    with pytest.raises(RuntimeError, match="CLI reported error"):
        ClaudeCodeCaller()("x")


def test_nonzero_exit_raises(monkeypatch):
    fake = _FakeRun("", returncode=1)
    monkeypatch.setattr(subprocess, "run", fake)
    with pytest.raises(RuntimeError, match="exited 1"):
        ClaudeCodeCaller()("x")


def test_unparseable_stdout_raises(monkeypatch):
    fake = _FakeRun("not json at all")
    monkeypatch.setattr(subprocess, "run", fake)
    with pytest.raises(RuntimeError, match="could not parse"):
        ClaudeCodeCaller()("x")


def test_timeout_raises(monkeypatch):
    def _raise(*a, **k):
        raise subprocess.TimeoutExpired(cmd="claude", timeout=1.0)

    monkeypatch.setattr(subprocess, "run", _raise)
    with pytest.raises(RuntimeError, match="timed out"):
        ClaudeCodeCaller(timeout_s=1.0)("x")


def test_model_property():
    assert ClaudeCodeCaller(model="opus").model == "opus"


# --- SignatureCache ---------------------------------------------------------

_SIG_JSON = (
    '{"embedding": "fix a bug", "tool_requirements": ["pytest"], '
    '"decision_depth": "multi-step", "output_modality": "diff+tests"}'
)


class _CountingCaller:
    """Counts calls; can return a DIFFERENT value each call to simulate the
    no-temperature drift the cache is meant to neutralize."""

    def __init__(self, responses: list[str]):
        self._responses = responses
        self.calls = 0

    def __call__(self, prompt, *, max_tokens=2048, temperature=None) -> str:
        r = self._responses[min(self.calls, len(self._responses) - 1)]
        self.calls += 1
        return r


def test_cache_roundtrip(tmp_path):
    cache = SignatureCache(cache_dir=tmp_path)
    caller = _CountingCaller([_SIG_JSON])
    sig = extract_signature("fix the bug", client=caller, cache=cache)
    assert sig["decision_depth"] == "multi-step"
    # Stored on disk.
    assert any(tmp_path.iterdir())


def test_cache_hit_skips_llm_and_pins_first_result(tmp_path):
    """The determinism mitigation: even if the model would drift on a second
    call, the cache pins the FIRST signature. Oracle is the first return
    value (a different path than the cache read), not the cache's own state.

    v1.5 ROLLBACK-2: the pinned-fields contract is now narrowed —
    decision_depth, output_modality, and tool_requirements pin across
    calls; embedding is intentionally NOT round-tripped (the persisted
    payload omits it to avoid leaking the raw task description). The
    fresh-call branch still returns the live embedding from the model;
    the cache-hit branch returns embedding=""."""
    drift = _CountingCaller(
        [
            _SIG_JSON,  # call 1
            _SIG_JSON.replace("multi-step", "debate"),  # would drift if called
        ]
    )
    cache = SignatureCache(cache_dir=tmp_path)

    first = extract_signature("same task", client=drift, cache=cache)
    second = extract_signature("same task", client=drift, cache=cache)

    assert drift.calls == 1  # second call served from cache, model NOT hit
    # Pinned fields round-trip exactly:
    assert second["decision_depth"] == first["decision_depth"] == "multi-step"
    assert second["output_modality"] == first["output_modality"]
    assert second["tool_requirements"] == first["tool_requirements"]
    # Embedding is deliberately NOT pinned (security): the on-disk payload
    # omits it, so the cache-hit value is the empty-string sentinel.
    assert second["embedding"] == ""


def test_no_cache_means_every_call_hits_model(tmp_path):
    """Sanity: with cache=None (default), behavior is unchanged — the model
    is hit every time. Guards the 972-test suite from accidental caching."""
    caller = _CountingCaller([_SIG_JSON, _SIG_JSON])
    extract_signature("t", client=caller)
    extract_signature("t", client=caller)
    assert caller.calls == 2


def test_cache_miss_on_missing_file(tmp_path):
    assert SignatureCache(cache_dir=tmp_path).get("never stored") is None


def test_cache_miss_on_malformed_file(tmp_path):
    cache = SignatureCache(cache_dir=tmp_path)
    # Write a corrupt entry at the exact key path, then read it back.
    cache.put("task", {"embedding": "x", "tool_requirements": [], "decision_depth": "one-shot", "output_modality": "report"})  # type: ignore[arg-type]
    path = cache._path("task")
    path.write_text("{ this is not valid json", encoding="utf-8")
    assert cache.get("task") is None  # corrupt -> miss, not crash


def test_prompt_version_in_key(tmp_path):
    """Editing the extraction prompt must invalidate cache entries. Proxy:
    the key path embeds the prompt-version fingerprint, so two different
    versions map to different files."""
    from liquid_org.composition import signature as sig_mod

    cache = SignatureCache(cache_dir=tmp_path)
    p1 = cache._path("task")
    monkeypatch_version = "deadbeefcafe"
    orig = sig_mod.SIGNATURE_PROMPT_VERSION
    try:
        sig_mod.SIGNATURE_PROMPT_VERSION = monkeypatch_version
        p2 = cache._path("task")
    finally:
        sig_mod.SIGNATURE_PROMPT_VERSION = orig
    assert p1 != p2


def test_caller_has_llmcaller_shape():
    """ClaudeCodeCaller must match the LLMCaller contract so it drops into any
    injection site (signature_client, matcher_client, llm_factory output)."""
    import inspect

    params = inspect.signature(ClaudeCodeCaller().__call__).parameters
    assert "prompt" in params
    assert params["max_tokens"].kind == inspect.Parameter.KEYWORD_ONLY
    assert params["temperature"].kind == inspect.Parameter.KEYWORD_ONLY


# --- claude_code_llm_factory ------------------------------------------------


def test_factory_returns_caller_with_configured_model():
    """The orchestrator helper turns 'opus' into a per-talent ClaudeCodeCaller
    factory. Per-talent variation is intentionally suppressed — the same model
    runs every slot (matches the prefer-Opus standing preference)."""
    from liquid_org.orchestrator import claude_code_llm_factory

    factory = claude_code_llm_factory("opus")
    # The talent dict's fields shouldn't matter — the helper ignores model_preference.
    fake_talent = {"id": "t-x", "model_preference": "claude-haiku-4-5-20251001"}
    caller = factory(fake_talent)
    assert isinstance(caller, ClaudeCodeCaller)
    assert caller.model == "opus"  # NOT the talent's preference


def test_factory_default_model_is_opus():
    """Default honors the standing preference even when called with no args."""
    from liquid_org.orchestrator import claude_code_llm_factory

    assert claude_code_llm_factory()({"id": "t-x", "model_preference": "x"}).model == "opus"


def test_factory_passes_alternative_model():
    """Caller can override the default (e.g. for ad-hoc Sonnet runs)."""
    from liquid_org.orchestrator import claude_code_llm_factory

    assert claude_code_llm_factory("sonnet")({"id": "t-x", "model_preference": "x"}).model == "sonnet"


# --- threading: orchestrator -> extract_signature ---------------------------


def _abort_after_capture(captured: dict):
    """Capture kwargs then raise — short-circuits the rest of compose_and_run
    so we don't need to stand up a full topology/talent pool just to test
    parameter threading."""

    def _stub(task_description, *, client=None, cache=None):
        captured["client"] = client
        captured["cache"] = cache
        raise RuntimeError("STOP after capture")

    return _stub


def test_compose_and_run_threads_signature_cache_to_extract(monkeypatch, tmp_path):
    """The v1.5 cache is the determinism mitigation; if compose_and_run
    doesn't pass it through, the live bridge silently loses it."""
    from liquid_org import orchestrator as orch_mod
    from liquid_org.composition.signature import SignatureCache
    from liquid_org.store.db import create_all, make_engine

    captured: dict = {}
    monkeypatch.setattr(orch_mod, "extract_signature", _abort_after_capture(captured))

    engine = make_engine("sqlite:///:memory:")
    create_all(engine)
    cache = SignatureCache(cache_dir=tmp_path)
    sentinel_client = object()

    with pytest.raises(RuntimeError, match="STOP after capture"):
        orch_mod.compose_and_run(
            "task",
            engine=engine,
            signature_client=sentinel_client,  # type: ignore[arg-type]
            signature_cache=cache,
        )
    assert captured["cache"] is cache
    assert captured["client"] is sentinel_client


def test_compose_and_run_default_cache_is_none(monkeypatch, tmp_path):
    """Zero-impact default: omitting signature_cache must propagate None
    (current behavior) — guards the 989-test suite from accidental caching."""
    from liquid_org import orchestrator as orch_mod
    from liquid_org.store.db import create_all, make_engine

    captured: dict = {}
    monkeypatch.setattr(orch_mod, "extract_signature", _abort_after_capture(captured))

    engine = make_engine("sqlite:///:memory:")
    create_all(engine)

    with pytest.raises(RuntimeError):
        orch_mod.compose_and_run("task", engine=engine)
    assert captured["cache"] is None


def test_compose_and_run_with_topology_threads_signature_cache(monkeypatch, tmp_path):
    """The mutant-topology variant has its own extract_signature call gate
    (only fires when signature=None). Threading must hold there too."""
    from liquid_org import orchestrator as orch_mod
    from liquid_org.composition.signature import SignatureCache
    from liquid_org.orgs.seeds import LINEAR
    from liquid_org.store.db import create_all, make_engine

    captured: dict = {}
    monkeypatch.setattr(orch_mod, "extract_signature", _abort_after_capture(captured))

    engine = make_engine("sqlite:///:memory:")
    create_all(engine)
    cache = SignatureCache(cache_dir=tmp_path)

    with pytest.raises(RuntimeError):
        orch_mod.compose_and_run_with_topology(
            "task", LINEAR, engine=engine, signature_cache=cache,
        )
    assert captured["cache"] is cache


# --- threading: run_self_mod_attempt -> compose_and_run ---------------------


def test_run_self_mod_attempt_threads_bridge_params(monkeypatch, tmp_path):
    """The productized self-mod entry must forward llm_factory + signature_client
    + signature_cache to compose_and_run. Without this, --use-claude-code in
    the prototype script (and any future caller) silently falls back to the
    default Anthropic SDK path → 401 in the bridge environment."""
    from liquid_org.composition.signature import SignatureCache
    from liquid_org.orchestration import self_mod as sm

    captured: dict = {}

    def _capture_and_stub(*args, **kwargs):
        captured.update(kwargs)
        return ("g-test", {"artifacts": {sm.PROPOSER_TALENT_ID: ""}}, {})

    monkeypatch.setattr(sm, "compose_and_run", _capture_and_stub)
    monkeypatch.setattr(sm, "extract_diff", lambda _o: None)  # no-diff branch -> early exit
    monkeypatch.setattr(sm, "record_outcome_for_graph", lambda *a, **k: {})
    monkeypatch.setattr(sm, "_enrich_task_with_repo_context", lambda d, s: d)

    fake_factory = object()
    fake_signature_client = object()
    fake_matcher_client = object()
    fake_cache = SignatureCache(cache_dir=tmp_path)

    task = sm.SelfModTask(
        key="wire-test",
        description="a tiny task",
        target_files=(),
        predicate=lambda _root: False,
        coverage_expected="uncovered",
    )
    sm.run_self_mod_attempt(
        task,
        engine=object(),  # type: ignore[arg-type]  # not used before early exit
        repo_root=tmp_path,
        llm_factory=fake_factory,  # type: ignore[arg-type]
        signature_client=fake_signature_client,  # type: ignore[arg-type]
        matcher_client=fake_matcher_client,  # type: ignore[arg-type]
        signature_cache=fake_cache,
    )

    assert captured.get("llm_factory") is fake_factory
    assert captured.get("signature_client") is fake_signature_client
    assert captured.get("matcher_client") is fake_matcher_client
    assert captured.get("signature_cache") is fake_cache


def test_run_self_mod_attempt_defaults_thread_none(monkeypatch, tmp_path):
    """Zero-impact default: omitting the bridge params propagates None so
    the existing self_evolve_loop / test suite keeps using default_llm_factory."""
    from liquid_org.orchestration import self_mod as sm

    captured: dict = {}
    monkeypatch.setattr(
        sm, "compose_and_run",
        lambda *a, **k: (captured.update(k), ("g-test", {"artifacts": {sm.PROPOSER_TALENT_ID: ""}}, {}))[1],
    )
    monkeypatch.setattr(sm, "extract_diff", lambda _o: None)
    monkeypatch.setattr(sm, "record_outcome_for_graph", lambda *a, **k: {})
    monkeypatch.setattr(sm, "_enrich_task_with_repo_context", lambda d, s: d)

    task = sm.SelfModTask(
        key="default-test",
        description="x",
        target_files=(),
        predicate=lambda _r: False,
        coverage_expected="uncovered",
    )
    sm.run_self_mod_attempt(task, engine=object(), repo_root=tmp_path)  # type: ignore[arg-type]
    assert captured.get("llm_factory") is None
    assert captured.get("signature_client") is None
    assert captured.get("matcher_client") is None
    assert captured.get("signature_cache") is None
