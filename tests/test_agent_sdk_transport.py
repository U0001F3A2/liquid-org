"""Tests for the agent-sdk transport (AgentSdkCaller + build_agent_sdk_seams +
the CLI `--transport agent-sdk` branch + auto resolution).

ALL MOCKED — ZERO live spend. The Claude Agent SDK is never actually invoked:
its `query` async generator is monkeypatched with a fake that yields fake
AssistantMessage/TextBlock objects, and the ImportError path is simulated by
hiding the module. These pin the contract:

  - AgentSdkCaller concatenates the AssistantMessage TextBlock text.
  - The ClaudeAgentOptions the caller builds carry the right allowed_tools +
    permission_mode for each tools mode ("none" / "readonly" / explicit list).
  - temperature is accepted and IGNORED (never reaches options).
  - missing claude_agent_sdk -> a clear install-hint RuntimeError.
  - build_agent_sdk_seams returns the 5 stable keys; the llm_factory wires a
    talent's persona_prompt into an AgentSdkCaller; signature/matcher/judge are
    tools="none".
  - the CLI `--transport agent-sdk` reaches build_agent_sdk_seams (implemented),
    and falls back to a clean install-hint + rc 1 when the optional dep is
    missing (no compose_and_run).
  - auto resolution: no ANTHROPIC_API_KEY -> agent-sdk; with key -> api.
"""

from __future__ import annotations

import sys
import types

import pytest

import liquid_org.cli.compose as cli
from liquid_org.composition.bridge import build_agent_sdk_seams
from liquid_org.composition.llm import AgentSdkCaller


# ---------------------------------------------------------------------------
# Fake Claude Agent SDK — minimal stand-ins for the real symbols.
# ---------------------------------------------------------------------------


class _FakeTextBlock:
    def __init__(self, text: str) -> None:
        self.text = text


class _FakeAssistantMessage:
    def __init__(self, content: list) -> None:
        self.content = content


class _FakeResultMessage:
    """Stand-in for claude_agent_sdk.ResultMessage — carries token usage."""

    def __init__(self, usage=None, model_usage=None) -> None:
        self.usage = usage
        self.model_usage = model_usage


class _FakeOptions:
    """Captures the kwargs the caller passed so tests can assert on them."""

    def __init__(self, **kwargs) -> None:
        self.kwargs = kwargs


def _make_fake_sdk(messages, *, options_sink=None):
    """Build a fake `claude_agent_sdk` module.

    `messages`: the sequence of message objects the fake `query` yields.
    `options_sink`: if a list, the ClaudeAgentOptions kwargs are appended for
    assertion.
    """
    mod = types.ModuleType("claude_agent_sdk")

    def _ClaudeAgentOptions(**kwargs):
        if options_sink is not None:
            options_sink.append(kwargs)
        return _FakeOptions(**kwargs)

    async def _query(*, prompt, options):  # noqa: ARG001 - signature match
        for m in messages:
            yield m

    mod.ClaudeAgentOptions = _ClaudeAgentOptions
    mod.query = _query
    mod.AssistantMessage = _FakeAssistantMessage
    mod.TextBlock = _FakeTextBlock
    mod.ResultMessage = _FakeResultMessage
    return mod


def _install_fake_sdk(monkeypatch, messages, *, options_sink=None):
    fake = _make_fake_sdk(messages, options_sink=options_sink)
    monkeypatch.setitem(sys.modules, "claude_agent_sdk", fake)
    return fake


# ---------------------------------------------------------------------------
# AgentSdkCaller: joins the TextBlock text
# ---------------------------------------------------------------------------


def test_caller_joins_assistant_textblocks(monkeypatch):
    msg = _FakeAssistantMessage([_FakeTextBlock("hello"), _FakeTextBlock(" world")])
    _install_fake_sdk(monkeypatch, [msg])

    caller = AgentSdkCaller(model="opus", tools="none")
    assert caller("anything") == "hello world"


def test_caller_ignores_non_assistant_and_non_text_blocks(monkeypatch):
    # A non-AssistantMessage (e.g. a system/result message) and a non-TextBlock
    # content item (e.g. a tool_use block) must be skipped, not concatenated.
    class _Other:
        pass

    class _ToolUseBlock:
        pass

    msgs = [
        _Other(),
        _FakeAssistantMessage([_ToolUseBlock(), _FakeTextBlock("kept")]),
    ]
    _install_fake_sdk(monkeypatch, msgs)

    caller = AgentSdkCaller(tools="none")
    assert caller("x") == "kept"


def test_caller_no_output_returns_empty_string(monkeypatch):
    # A tool-only turn (no text emitted) yields "" gracefully, not an error.
    _install_fake_sdk(monkeypatch, [])
    caller = AgentSdkCaller(tools="none")
    assert caller("x") == ""


# ---------------------------------------------------------------------------
# COST-AXIS: AgentSdkCaller feeds the usage tracker (the HIGH review finding —
# the production transport must not leave the cost axis silently $0).
# ---------------------------------------------------------------------------


def test_caller_records_usage_from_result_message(monkeypatch):
    from liquid_org.runtime import safety
    from liquid_org.runtime.safety import UsageTracker

    tracker = UsageTracker()
    monkeypatch.setattr(safety, "_GLOBAL_TRACKER", tracker)

    msgs = [
        _FakeAssistantMessage([_FakeTextBlock("done")]),
        _FakeResultMessage(
            usage={"input_tokens": 1200, "output_tokens": 340},
            model_usage={"claude-opus-4-7": {"inputTokens": 1200}},
        ),
    ]
    _install_fake_sdk(monkeypatch, msgs)

    out = AgentSdkCaller(model="opus", tools="none")("x")
    assert out == "done"

    in_tok, out_tok, usd = tracker.totals()
    assert (in_tok, out_tok) == (1200, 340), "agent-sdk run must record its tokens"
    # priced under the concrete model id from model_usage (not the 'opus' alias)
    assert usd > 0.0
    assert "claude-opus-4-7" in tracker.by_model


def test_caller_without_result_message_records_nothing(monkeypatch):
    # No ResultMessage in the stream (or an old SDK) → graceful no-op, the
    # call still returns text and nothing crashes.
    from liquid_org.runtime import safety
    from liquid_org.runtime.safety import UsageTracker

    tracker = UsageTracker()
    monkeypatch.setattr(safety, "_GLOBAL_TRACKER", tracker)
    _install_fake_sdk(monkeypatch, [_FakeAssistantMessage([_FakeTextBlock("hi")])])

    assert AgentSdkCaller(tools="none")("x") == "hi"
    assert tracker.totals() == (0, 0, 0.0)


# ---------------------------------------------------------------------------
# Options construction: allowed_tools + permission_mode per tools mode
# ---------------------------------------------------------------------------


def _capture_options(monkeypatch, *, tools, model="opus", system_prompt=None):
    sink: list[dict] = []
    msg = _FakeAssistantMessage([_FakeTextBlock("ok")])
    _install_fake_sdk(monkeypatch, [msg], options_sink=sink)
    caller = AgentSdkCaller(model=model, tools=tools, system_prompt=system_prompt)
    caller("prompt")
    assert len(sink) == 1, "exactly one ClaudeAgentOptions should be built"
    return sink[0]


def test_options_tools_none(monkeypatch):
    opts = _capture_options(monkeypatch, tools="none")
    assert opts["allowed_tools"] == []
    assert opts["permission_mode"] == "dontAsk"


def test_options_tools_readonly(monkeypatch):
    opts = _capture_options(monkeypatch, tools="readonly")
    assert opts["allowed_tools"] == ["Read", "Grep", "Glob"]
    # readonly must ENFORCE read-only: permission_mode "dontAsk" (NOT
    # "bypassPermissions", which a live smoke proved lets talents Write/Bash
    # into the real repo) + an explicit mutation/exec denylist.
    assert opts["permission_mode"] == "dontAsk"
    assert opts["disallowed_tools"] == [
        "Write", "Edit", "MultiEdit", "NotebookEdit", "Bash",
    ]


def test_options_tools_explicit_list_passes_through(monkeypatch):
    opts = _capture_options(monkeypatch, tools=["Read", "Write", "Bash"])
    assert opts["allowed_tools"] == ["Read", "Write", "Bash"]
    # An explicit (escalated) list is the caller's policy: dontAsk auto-approves
    # exactly that list and denies the rest — never bypassPermissions (which
    # would grant tools the caller did NOT list).
    assert opts["permission_mode"] == "dontAsk"


def test_options_carry_model_and_system_prompt(monkeypatch):
    opts = _capture_options(
        monkeypatch, tools="none", model="sonnet", system_prompt="be terse"
    )
    assert opts["model"] == "sonnet"
    assert opts["system_prompt"] == "be terse"


def test_invalid_tools_value_raises():
    with pytest.raises(ValueError, match="tools must be"):
        AgentSdkCaller(tools="bogus")


# ---------------------------------------------------------------------------
# temperature is accepted and IGNORED (never reaches options)
# ---------------------------------------------------------------------------


def test_temperature_is_ignored_and_not_in_options(monkeypatch):
    sink: list[dict] = []
    msg = _FakeAssistantMessage([_FakeTextBlock("ok")])
    _install_fake_sdk(monkeypatch, [msg], options_sink=sink)

    caller = AgentSdkCaller(tools="none")
    # Passing temperature=0 must NOT error.
    out = caller("p", temperature=0)
    assert out == "ok"
    # And temperature must never appear in the options the caller built.
    assert "temperature" not in sink[0]


# ---------------------------------------------------------------------------
# ImportError path: missing claude_agent_sdk -> clear install-hint RuntimeError
# ---------------------------------------------------------------------------


def test_import_error_raises_clear_install_hint(monkeypatch):
    # Simulate the optional dep being absent: make `import claude_agent_sdk`
    # raise ImportError regardless of whether it's installed.
    monkeypatch.setitem(sys.modules, "claude_agent_sdk", None)

    caller = AgentSdkCaller(tools="none")
    with pytest.raises(RuntimeError) as exc:
        caller("p")
    msg = str(exc.value)
    assert "claude-agent-sdk" in msg or "claude_agent_sdk" in msg
    assert "agent-sdk" in msg
    # The hint must point at the install command.
    assert "uv sync --extra agent-sdk" in msg or "pip install" in msg


# ---------------------------------------------------------------------------
# build_agent_sdk_seams: 5 keys + persona wiring + tools policy
# ---------------------------------------------------------------------------


_EXPECTED_KEYS = frozenset({
    "llm_factory",
    "signature_client",
    "matcher_client",
    "signature_cache",
    "judge_client",
})


def test_build_agent_sdk_seams_returns_5_keys():
    seams = build_agent_sdk_seams()
    assert set(seams.keys()) == _EXPECTED_KEYS
    assert isinstance(seams["signature_client"], AgentSdkCaller)
    assert isinstance(seams["matcher_client"], AgentSdkCaller)
    assert isinstance(seams["judge_client"], AgentSdkCaller)
    assert callable(seams["llm_factory"])
    # signature/matcher share an instance; judge is separate (apply-grade
    # boundary invariant).
    assert seams["matcher_client"] is seams["signature_client"]
    assert seams["judge_client"] is not seams["signature_client"]


def test_build_agent_sdk_seams_json_clients_are_tools_none():
    seams = build_agent_sdk_seams()
    # signature/matcher/judge want PURE JSON -> tools="none" -> empty allowed
    # tools + dontAsk permission mode.
    for key in ("signature_client", "matcher_client", "judge_client"):
        client = seams[key]
        assert client._allowed_tools == []
        assert client._permission_mode == "dontAsk"


def test_build_agent_sdk_seams_llm_factory_wires_persona():
    seams = build_agent_sdk_seams(tools="readonly")
    talent = {
        "id": "t1",
        "persona_prompt": "You are a careful refactorer.",
        "tools": ["read_file"],
        "model_preference": "claude-opus-4-7",
        "tags": [],
    }
    caller = seams["llm_factory"](talent)
    assert isinstance(caller, AgentSdkCaller)
    assert caller._system_prompt == "You are a careful refactorer."
    # The default tools policy for talents is readonly (inspect real context),
    # and readonly is ENFORCED: dontAsk + a mutation denylist, never
    # bypassPermissions (a live smoke proved bypass lets talents write to the
    # real repo).
    assert caller._allowed_tools == ["Read", "Grep", "Glob"]
    assert caller._permission_mode == "dontAsk"
    assert caller._disallowed_tools == [
        "Write", "Edit", "MultiEdit", "NotebookEdit", "Bash",
    ]


def test_build_agent_sdk_seams_model_flows_to_callers():
    seams = build_agent_sdk_seams(model="haiku")
    assert seams["signature_client"].model == "haiku"
    talent = {"persona_prompt": "p"}
    assert seams["llm_factory"](talent).model == "haiku"


def test_build_agent_sdk_seams_does_not_import_sdk_at_build_time(monkeypatch):
    # Building the seams must NOT require claude_agent_sdk (lazy-import-safe).
    monkeypatch.setitem(sys.modules, "claude_agent_sdk", None)
    seams = build_agent_sdk_seams()  # must not raise
    assert set(seams.keys()) == _EXPECTED_KEYS


# ---------------------------------------------------------------------------
# CLI: --transport agent-sdk reaches build_agent_sdk_seams (mocked compose)
# ---------------------------------------------------------------------------


def test_cli_agent_sdk_reaches_build_seams(monkeypatch, tmp_path):
    # Mock the seam factory (so no real SDK) AND compose_and_run (so no spend);
    # assert the agent-sdk branch CALLS build_agent_sdk_seams and runs.
    # Fake the optional dep PRESENT so the CLI's `import claude_agent_sdk`
    # availability gate passes — this test must run whether or not the extra is
    # actually installed (it is NOT in the default env).
    monkeypatch.setitem(
        sys.modules, "claude_agent_sdk", types.ModuleType("claude_agent_sdk")
    )
    called: dict = {}

    fake_seams = {
        "llm_factory": lambda t: None,
        "signature_client": object(),
        "matcher_client": object(),
        "signature_cache": object(),
        "judge_client": object(),
    }

    def _fake_build(model="opus", *, tools="readonly"):
        called["model"] = model
        return fake_seams

    # build_agent_sdk_seams is imported INSIDE the branch from
    # liquid_org.composition.bridge — patch it there so the lazy import sees it.
    import liquid_org.composition.bridge as bridge
    monkeypatch.setattr(bridge, "build_agent_sdk_seams", _fake_build)

    compose_calls: dict = {}

    def _fake_compose_and_run(task, *, engine, **kwargs):
        compose_calls["kwargs"] = kwargs
        return ("g-fake", {"messages": [{"content": "done"}]}, {"decision_depth": "x"})

    # compose_and_run is imported INSIDE _cmd_compose from the orchestrator —
    # patch it there so the lazy local import resolves to the fake.
    import liquid_org.orchestrator as orch
    monkeypatch.setattr(orch, "compose_and_run", _fake_compose_and_run)

    db_url = f"sqlite:///{tmp_path / 'c.db'}"
    rc = cli.main(
        ["compose", "do a thing", "--transport", "agent-sdk", "--db", db_url,
         "--model", "sonnet"]
    )
    assert rc == 0
    assert called.get("model") == "sonnet", "build_agent_sdk_seams not called"
    # The seams were threaded into compose_and_run.
    assert compose_calls["kwargs"]["signature_client"] is fake_seams["signature_client"]


def test_cli_agent_sdk_missing_dep_errors_cleanly(monkeypatch, tmp_path, capsys):
    # Simulate the optional dep GENUINELY ABSENT — the real scenario the CLI's
    # availability gate handles. Setting sys.modules["claude_agent_sdk"] = None
    # makes `import claude_agent_sdk` raise ImportError (Python treats a None
    # entry as "not found"), which is exactly the gate at the agent-sdk branch.
    # (We do NOT monkeypatch build_agent_sdk_seams to raise — that would pin
    # fiction: the seam builder is lazy-import-safe and never raises ImportError
    # itself, so the old test asserted a path the real scenario never hits.)
    monkeypatch.setitem(sys.modules, "claude_agent_sdk", None)
    # If compose_and_run is reached, the gate failed to fire — make that loud.
    import liquid_org.orchestrator as orch
    monkeypatch.setattr(
        orch, "compose_and_run",
        lambda *a, **k: (_ for _ in ()).throw(
            AssertionError("compose_and_run reached without the optional dep")
        ),
    )

    db_url = f"sqlite:///{tmp_path / 'c.db'}"
    rc = cli.main(["compose", "do a thing", "--transport", "agent-sdk", "--db", db_url])
    assert rc == 1
    err = capsys.readouterr().err
    assert "agent-sdk" in err
    assert "uv sync --extra agent-sdk" in err or "pip install" in err


# ---------------------------------------------------------------------------
# CLI: auto resolution — no key -> agent-sdk; with key -> api
# ---------------------------------------------------------------------------


def test_auto_resolves_to_agent_sdk_without_key(monkeypatch, tmp_path):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    # Fake the optional dep PRESENT so the agent-sdk availability gate passes;
    # this test asserts the AUTO->agent-sdk resolution, not dep presence, and
    # must pass whether or not the extra is installed (it is NOT by default).
    monkeypatch.setitem(
        sys.modules, "claude_agent_sdk", types.ModuleType("claude_agent_sdk")
    )

    resolved: dict = {}
    fake_seams = {
        "llm_factory": lambda t: None,
        "signature_client": object(),
        "matcher_client": object(),
        "signature_cache": object(),
        "judge_client": object(),
    }

    import liquid_org.composition.bridge as bridge

    def _fake_build(model="opus", *, tools="readonly"):
        resolved["hit"] = "agent-sdk"
        return fake_seams

    monkeypatch.setattr(bridge, "build_agent_sdk_seams", _fake_build)
    import liquid_org.orchestrator as orch
    monkeypatch.setattr(
        orch, "compose_and_run",
        lambda task, *, engine, **k: ("g-x", {"messages": []}, {}),
    )

    db_url = f"sqlite:///{tmp_path / 'c.db'}"
    rc = cli.main(["compose", "t", "--transport", "auto", "--db", db_url])
    assert rc == 0
    assert resolved.get("hit") == "agent-sdk"


def test_auto_resolves_to_api_with_key(monkeypatch, tmp_path):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-api-test")

    # With a key, auto -> api: no seam factory is called; compose_and_run runs
    # with the engine defaults (no llm_factory in kwargs).
    import liquid_org.composition.bridge as bridge

    def _agent_boom(*a, **k):
        raise AssertionError("auto with API key must pick api, not agent-sdk")

    monkeypatch.setattr(bridge, "build_agent_sdk_seams", _agent_boom)

    seen: dict = {}

    def _fake_compose_and_run(task, *, engine, **kwargs):
        seen["kwargs"] = kwargs
        return ("g-api", {"messages": []}, {})

    import liquid_org.orchestrator as orch
    monkeypatch.setattr(orch, "compose_and_run", _fake_compose_and_run)

    db_url = f"sqlite:///{tmp_path / 'c.db'}"
    rc = cli.main(["compose", "t", "--transport", "auto", "--db", db_url])
    assert rc == 0
    # api path threads NO seams (engine defaults to AnthropicCaller).
    assert "llm_factory" not in seen["kwargs"]
