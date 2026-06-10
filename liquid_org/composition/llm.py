"""Thin Anthropic client wrapper for composition-layer LLM calls.

We use Claude directly (not a separate embedding model) for matcher ranking
and signature extraction. This is plan decision: Claude-as-matcher, no new
embedding dependency. See `pre_registration.md` for the v0.1 commitment.

Credentials lookup order (when AnthropicCaller is constructed):
  1. Already-set env vars (`ANTHROPIC_API_KEY` or `ANTHROPIC_AUTH_TOKEN`).
  2. A `.env` file at the project root (auto-loaded once, lazily).

Tests inject a fake `LLMCaller` via the `client` argument and never reach
the credential check, so test runs don't need credentials.
"""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Protocol

# Default model for composition-layer LLM calls. Haiku is the right fit for
# ranking and extraction: strict JSON output, no deep reasoning needed, cheap.
DEFAULT_MATCHER_MODEL = "claude-haiku-4-5-20251001"


class LLMCaller(Protocol):
    """Callable contract — any object that takes (prompt, **kw) -> str.

    `temperature` is optional; when omitted, the implementation uses the
    underlying SDK's default. Set explicitly (e.g. 0.0) when a deterministic
    response is required — the matcher and signature extractor do this so
    the same task description always maps to the same TaskSignature, which
    is load-bearing for retrieval reproducibility.
    """

    def __call__(
        self, prompt: str, *, max_tokens: int = 2048, temperature: float | None = None
    ) -> str: ...


def _find_project_root(start: Path | None = None) -> Path | None:
    """Walk up from `start` (default: cwd) until we find pyproject.toml."""
    p = (start or Path.cwd()).resolve()
    while True:
        if (p / "pyproject.toml").exists():
            return p
        if p == p.parent:
            return None
        p = p.parent


def _maybe_unwrap_claude_code_blob(key: str, value: str) -> str:
    """Extract the OAuth access token from a Claude Code Keychain JSON blob.

    macOS Keychain entry 'Claude Code-credentials' stores a JSON object
    shaped like ``{"claudeAiOauth": {"accessToken": "sk-ant-oat...", ...}}``.
    Most users will paste the whole blob into ANTHROPIC_AUTH_TOKEN (it's the
    natural output of `security find-generic-password -w`). Unwrap it
    transparently so they don't need a separate extraction step.

    Non-JSON values pass through unchanged. Anything but
    ANTHROPIC_AUTH_TOKEN passes through unchanged.
    """
    if key != "ANTHROPIC_AUTH_TOKEN" or not value.startswith("{"):
        return value
    try:
        data = json.loads(value)
    except json.JSONDecodeError:
        return value
    inner = data.get("claudeAiOauth")
    if not isinstance(inner, dict):
        return value
    token = inner.get("accessToken")
    return token if isinstance(token, str) and token else value


def load_dotenv(path: Path | None = None) -> int:
    """Populate os.environ from a `.env` file. Existing env vars are NOT
    overwritten — shell exports take precedence over the file.

    Format: one `KEY=VALUE` per line. Lines starting with `#` are comments.
    Surrounding single or double quotes on the value are stripped. Blank
    lines are ignored. Values cannot span multiple lines.

    If `ANTHROPIC_AUTH_TOKEN` contains a Claude Code Keychain JSON blob,
    the access token is auto-extracted (see `_maybe_unwrap_claude_code_blob`).

    Returns the count of keys actually written to os.environ.
    """
    if path is None:
        root = _find_project_root()
        path = (root / ".env") if root else Path(".env")
    if not path.exists():
        return 0
    written = 0
    for raw in path.read_text().splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
            value = value[1:-1]
        if key and key not in os.environ:
            os.environ[key] = _maybe_unwrap_claude_code_blob(key, value)
            written += 1
    return written


_DOTENV_LOADED = False


def _load_dotenv_once() -> None:
    global _DOTENV_LOADED
    if _DOTENV_LOADED:
        return
    load_dotenv()
    _DOTENV_LOADED = True


class AnthropicCaller:
    """Default LLMCaller backed by the Anthropic Python SDK.

    Accepts either of:
      - ``ANTHROPIC_API_KEY`` — standard API key (``sk-ant-api...``).
      - ``ANTHROPIC_AUTH_TOKEN`` — OAuth bearer token (``sk-ant-oat...``),
        as issued by Claude Code login.

    On construction, auto-loads a `.env` file from the project root (once
    per process) so credentials don't need to be re-exported every session.
    The SDK reads both env vars natively; we only check up-front so failures
    surface here with a clear message rather than at the first request.
    """

    def __init__(self, model: str = DEFAULT_MATCHER_MODEL) -> None:
        from anthropic import Anthropic

        _load_dotenv_once()
        if not (
            os.environ.get("ANTHROPIC_API_KEY")
            or os.environ.get("ANTHROPIC_AUTH_TOKEN")
        ):
            raise RuntimeError(
                "No Anthropic credentials found. Set ANTHROPIC_API_KEY "
                "(sk-ant-api...) or ANTHROPIC_AUTH_TOKEN (sk-ant-oat...) "
                "in your environment, or write them to a `.env` file at "
                "the project root. Tests should inject a fake LLMCaller "
                "instead."
            )
        # SDK default is max_retries=2. Long dogfood runs hit transient
        # Cloudflare 522 / origin 529 errors; bumping to 5 with the SDK's
        # built-in exponential backoff (~2s, 4s, 8s, 16s, 32s) absorbs
        # ~120s of upstream flakiness without us touching trial code.
        self._client = Anthropic(max_retries=5)
        self._model = model

    @property
    def model(self) -> str:
        return self._model

    def __call__(
        self, prompt: str, *, max_tokens: int = 2048, temperature: float | None = None
    ) -> str:
        kwargs = {
            "model": self._model,
            "max_tokens": max_tokens,
            "messages": [{"role": "user", "content": prompt}],
        }
        if temperature is not None:
            kwargs["temperature"] = temperature
        resp = self._client.messages.create(**kwargs)
        # v0.9.2 (Cost reviewer P0 #2): record usage to the
        # process-global budget tracker so `--max-usd` cap works.
        # Local import keeps the dep contained — fakes constructed
        # in tests never hit this path.
        try:
            from liquid_org.runtime.safety import record_usage
            usage = getattr(resp, "usage", None)
            if usage is not None:
                record_usage(
                    self._model,
                    getattr(usage, "input_tokens", 0) or 0,
                    getattr(usage, "output_tokens", 0) or 0,
                )
        except Exception:  # noqa: BLE001
            # Never let cost-tracking failures break the actual API
            # call. Worst case: under-reported cost; the cap still
            # fires if other calls succeed in tracking.
            pass
        return resp.content[0].text


class ModelFallbackCaller:
    """Try a chain of models, falling back on rate-limit errors.

    Use when the deployment can't reliably reach a single preferred model
    (e.g. Claude.ai OAuth tokens that work for Haiku but 429 on Sonnet/Opus
    under tier-restricted quotas). Each `__call__` tries the chain in order
    and returns on the first success; if every model in the chain rate-limits,
    the LAST error is raised so the caller still sees a `RateLimitError`.

    Non-rate-limit exceptions are not caught — they propagate immediately
    on the first failing call (we don't want to mask 500s, auth errors,
    or context-too-long errors as fallback candidates).

    Tests can construct with a `caller_factory` to inject fakes.
    """

    def __init__(
        self,
        models: list[str],
        *,
        caller_factory=None,
    ) -> None:
        if not models:
            raise ValueError("ModelFallbackCaller requires at least one model")
        self._models = models
        self._factory = caller_factory or (lambda m: AnthropicCaller(model=m))
        self._callers: list | None = None
        # v0.3: session-level cache of models that 429'd. After a 429 we never
        # try them again on this instance — saves ~1-2s per skipped attempt.
        # The v0.2.1 N=5 dogfood measured this as a ~10s/trial latency tax.
        # Cache is per-instance; tests construct fresh callers each time.
        self._known_failing_models: set[str] = set()
        self.last_used_model: str | None = None

    def _ensure_callers(self) -> list:
        if self._callers is None:
            self._callers = [self._factory(m) for m in self._models]
        return self._callers

    def __call__(
        self, prompt: str, *, max_tokens: int = 2048, temperature: float | None = None
    ) -> str:
        from anthropic import RateLimitError

        callers = self._ensure_callers()
        last_err: Exception | None = None
        for model, caller in zip(self._models, callers, strict=False):
            if model in self._known_failing_models:
                continue  # session-cached 429 — skip without round-trip
            try:
                result = caller(prompt, max_tokens=max_tokens, temperature=temperature)
                self.last_used_model = model
                return result
            except RateLimitError as e:
                self._known_failing_models.add(model)
                last_err = e
                continue
        if last_err is None:
            raise RuntimeError(
                f"ModelFallbackCaller: all {len(self._models)} models cached as "
                f"failing; nothing to attempt."
            )
        raise last_err


# System prompts for the two ClaudeCodeCaller modes. Replacing the default
# (large, agentic) Claude Code system prompt keeps cost down and stops the
# coding-agent framing from leaking into composition-layer outputs.
_CC_JSON_SYSTEM_PROMPT = (
    "You are a JSON API. Output ONLY a single valid JSON object. "
    "No prose, no explanation, no markdown code fences."
)
_CC_TEXT_SYSTEM_PROMPT = (
    "You are an expert collaborator. Respond directly and concisely to the "
    "request. Produce your answer as text."
)


class ClaudeCodeCaller:
    """LLMCaller backed by the local ``claude`` CLI (``claude -p``).

    Why this exists: the project's direct-API credential is a Claude-Code-
    scoped OAuth token (``sk-ant-oat...``) that the Anthropic SDK rejects
    with 401. The ``claude`` CLI authenticates with that same token and
    reaches a live model, so routing the LLMCaller seam through ``claude -p``
    is the only live-model path in this environment.

    Contract caveats — the CLI is less expressive than the SDK:
      - ``temperature`` CANNOT be forwarded (no CLI flag). The temp=0
        reproducibility the signature/matcher rely on is instead provided by
        an app-level cache (see ``composition.signature``). The arg is
        accepted and ignored.
      - ``max_tokens`` CANNOT be forwarded either; the model self-limits. The
        arg is accepted and ignored.

    Single-shot + safe: ``--tools ""`` disables ALL tools, so each call is
    one completion — no nested agent, no shell, no recursion. Runs from a
    neutral cwd so the project's hooks / CLAUDE.md don't load into the call.
    """

    def __init__(
        self,
        model: str = "opus",
        *,
        json_only: bool = False,
        timeout_s: float = 180.0,
        system_prompt: str | None = None,
    ) -> None:
        self._model = model
        self._timeout_s = timeout_s
        if system_prompt is not None:
            self._system_prompt = system_prompt
        else:
            self._system_prompt = (
                _CC_JSON_SYSTEM_PROMPT if json_only else _CC_TEXT_SYSTEM_PROMPT
            )

    @property
    def model(self) -> str:
        return self._model

    def __call__(
        self, prompt: str, *, max_tokens: int = 2048, temperature: float | None = None
    ) -> str:
        # temperature/max_tokens intentionally ignored: the CLI exposes
        # neither. See class docstring.
        cmd = [
            "claude",
            "-p",
            "--model",
            self._model,
            "--tools",
            "",  # disable all tools => single-shot, no recursion
            "--output-format",
            "json",  # structured wrapper: result + usage + cost
            "--no-session-persistence",
            "--strict-mcp-config",  # ignore ambient MCP servers
            "--system-prompt",
            self._system_prompt,
        ]
        try:
            proc = subprocess.run(
                cmd,
                input=prompt,
                capture_output=True,
                text=True,
                timeout=self._timeout_s,
                cwd=tempfile.gettempdir(),  # neutral cwd: no project hooks/CLAUDE.md
            )
        except subprocess.TimeoutExpired as e:
            raise RuntimeError(
                f"ClaudeCodeCaller: `claude -p` timed out after {self._timeout_s}s"
            ) from e
        if proc.returncode != 0:
            detail = (proc.stderr or proc.stdout or "").strip()[:500]
            raise RuntimeError(
                f"ClaudeCodeCaller: `claude -p` exited {proc.returncode}: {detail}"
            )
        try:
            wrapper = json.loads(proc.stdout)
        except json.JSONDecodeError as e:
            raise RuntimeError(
                f"ClaudeCodeCaller: could not parse CLI JSON wrapper: "
                f"{proc.stdout[:500]!r}"
            ) from e
        if wrapper.get("is_error"):
            raise RuntimeError(
                f"ClaudeCodeCaller: CLI reported error "
                f"(api_error_status={wrapper.get('api_error_status')}): "
                f"{str(wrapper.get('result'))[:500]}"
            )
        self._record_usage(wrapper)
        result = wrapper.get("result")
        if not isinstance(result, str):
            raise RuntimeError(
                f"ClaudeCodeCaller: CLI wrapper missing string 'result'; got {result!r}"
            )
        return result

    def _record_usage(self, wrapper: dict[str, Any]) -> None:
        # Mirror AnthropicCaller: feed token counts to the process-global
        # budget tracker so the --max-usd cap still fires. The authoritative
        # model id is the modelUsage key (the CLI alias 'opus' resolves to
        # the concrete model there); fall back to self._model.
        try:
            from liquid_org.runtime.safety import record_usage

            usage = wrapper.get("usage") or {}
            model_usage = wrapper.get("modelUsage") or {}
            model_id = next(iter(model_usage), self._model)
            record_usage(
                model_id,
                int(usage.get("input_tokens", 0) or 0),
                int(usage.get("output_tokens", 0) or 0),
            )
        except Exception:  # noqa: BLE001
            # Never let cost-tracking failures break the actual call.
            pass


# Default readonly tool set for AgentSdkCaller. These let a talent INSPECT the
# real workspace (read files, grep, glob) without any write/exec escalation —
# the gap the agent-sdk transport closes vs the LLM-narrator-only callers.
_AGENT_SDK_READONLY_TOOLS = ["Read", "Grep", "Glob"]

# Mutation / execution tools that "readonly" must explicitly DENY. A live smoke
# proved the original readonly config (allowed_tools=READONLY +
# permission_mode="bypassPermissions") let talents Write/Bash into the real repo,
# because bypassPermissions auto-approves EVERY tool, ignoring allowed_tools.
# The enforced config — verified live (Read works, Write blocked, no prompts) —
# is permission_mode="dontAsk" + this explicit denylist.
_AGENT_SDK_MUTATION_TOOLS = ["Write", "Edit", "MultiEdit", "NotebookEdit", "Bash"]


class AgentSdkCaller:
    """LLMCaller backed by the Claude Agent SDK (``claude_agent_sdk``).

    The approved PRODUCTION transport that supersedes :class:`ClaudeCodeCaller`
    (the ``claude -p`` bridge). Like that bridge it authenticates via the local
    ``claude`` CLI's OAuth/login token — NO ``ANTHROPIC_API_KEY`` is needed (the
    SDK drives the ``claude`` CLI subprocess). Unlike the bridge it can run
    TOOL-USING talents: a talent may be granted Read/Grep/Glob (or, by explicit
    escalation, Write/Bash/etc.) so it inspects the real context instead of
    narrating blind.

    Contract caveats — same as ClaudeCodeCaller, the transport is less
    expressive than the raw Messages API:
      - ``temperature`` is NOT settable (server-fixed; the SDK exposes no
        temperature knob). The arg is accepted and IGNORED. The temp=0
        reproducibility the signature/matcher rely on is provided instead by
        the app-level cache (see ``composition.signature``).
      - ``max_tokens`` is likewise NOT forwarded; the model self-limits. The
        arg is accepted and ignored.

    Tool modes (the ``tools`` ctor arg). EVERY mode uses
    ``permission_mode="dontAsk"`` — it auto-approves exactly the allowlist
    (headless, no prompt) and DENIES everything else. We NEVER use
    ``bypassPermissions``: it ignores the allowlist and auto-approves ALL
    tools, the Sev-1 a live smoke caught (a "readonly" talent wrote files
    into the real repo; fixed in c0cbd68).
      - ``"readonly"`` (default): ``allowed_tools=["Read","Grep","Glob"]`` PLUS
        an explicit ``disallowed_tools`` mutation denylist (Write / Edit /
        MultiEdit / NotebookEdit / Bash) — talents inspect the workspace
        safely, no interactive prompt, and cannot write or execute.
      - ``"none"``: ``allowed_tools=[]`` — a clean single completion, no tools
        (what signature/matcher/judge want so their output stays pure JSON).
      - an explicit ``list[str]``: enforced verbatim as the allowlist (anything
        not listed is denied). Granting Write/Bash is an ESCALATION and must be
        requested via this explicit list — never the default.
    """

    def __init__(
        self,
        model: str = "opus",
        *,
        system_prompt: str | None = None,
        tools: str | list[str] = "readonly",
        timeout_s: float = 180.0,
    ) -> None:
        self._model = model
        self._timeout_s = timeout_s
        self._system_prompt = system_prompt
        # Resolve the tool policy once. We store the resolved allowed_tools +
        # permission_mode so the options the caller builds are inspectable in
        # tests and stable across calls.
        # permission_mode="dontAsk" is the enforcing mode (verified live): it
        # auto-approves tools in `allowed_tools` WITHOUT prompting (so it works
        # headless) and DENIES everything else. We never use "bypassPermissions"
        # — it ignores the allowlist and auto-approves all tools, which is the
        # bug a live smoke caught (talents wrote files into the real repo).
        self._disallowed_tools: list[str] = []
        if tools == "none":
            self._allowed_tools: list[str] = []
            self._permission_mode = "dontAsk"
        elif tools == "readonly":
            self._allowed_tools = list(_AGENT_SDK_READONLY_TOOLS)
            # Belt-and-suspenders: allowlist + dontAsk already deny mutation,
            # and the explicit denylist makes "readonly cannot write/exec" a
            # hard, auditable guarantee even if a future allowlist widens.
            self._disallowed_tools = list(_AGENT_SDK_MUTATION_TOOLS)
            self._permission_mode = "dontAsk"
        elif isinstance(tools, (list, tuple)):
            # Explicit tool list — escalation path (the caller may deliberately
            # include Write/Bash). dontAsk enforces EXACTLY this list (anything
            # not listed is denied); the caller's list is the policy.
            self._allowed_tools = list(tools)
            self._permission_mode = "dontAsk"
        else:
            raise ValueError(
                "AgentSdkCaller tools must be 'none', 'readonly', or a "
                f"list[str]; got {tools!r}"
            )

    @property
    def model(self) -> str:
        return self._model

    def __call__(
        self, prompt: str, *, max_tokens: int = 2048, temperature: float | None = None
    ) -> str:
        # temperature/max_tokens intentionally ignored: the Agent SDK exposes
        # neither (temperature is server-fixed). See class docstring.
        #
        # LAZY import: the framework must import + run WITHOUT claude_agent_sdk.
        # The dependency only materializes when the agent-sdk transport is
        # actually used.
        try:
            import claude_agent_sdk
        except ImportError as e:
            raise RuntimeError(
                "the agent-sdk transport needs `pip install claude-agent-sdk` "
                "(or uv sync --extra agent-sdk)"
            ) from e

        options = claude_agent_sdk.ClaudeAgentOptions(
            system_prompt=self._system_prompt,
            model=self._model,
            allowed_tools=self._allowed_tools,
            disallowed_tools=self._disallowed_tools,
            permission_mode=self._permission_mode,
        )

        async def _collect() -> str:
            parts: list[str] = []
            async for message in claude_agent_sdk.query(
                prompt=prompt, options=options
            ):
                # We only harvest AssistantMessage text blocks; tool-use /
                # result / system messages are part of the agent loop but not
                # the talent's textual answer.
                if isinstance(message, claude_agent_sdk.AssistantMessage):
                    for block in message.content:
                        if isinstance(block, claude_agent_sdk.TextBlock):
                            parts.append(block.text)
            return "".join(parts)

        text = self._run_async(_collect())
        # Graceful no-output: return an empty string rather than raising. A
        # tool-only turn (the model acted but emitted no prose) legitimately
        # yields no text; callers that require content validate downstream.
        return text

    @staticmethod
    def _run_async(coro: Any) -> str:
        """Run an async coroutine from this (normally sync) call site.

        The CLI drives the caller from a sync context, so ``asyncio.run`` is
        the right tool. But ``asyncio.run`` raises if a loop is ALREADY
        running on this thread — so guard it: if a loop is live, run the
        coroutine to completion on a fresh loop in a worker thread. This keeps
        the caller safe to invoke from inside an async host without assuming
        the sync-only contract.
        """
        import asyncio

        try:
            asyncio.get_running_loop()
        except RuntimeError:
            # No running loop on this thread — the common (sync) case.
            return asyncio.run(coro)

        # A loop is already running; offload to a thread with its own loop.
        import concurrent.futures

        def _runner() -> str:
            return asyncio.run(coro)

        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            return pool.submit(_runner).result()


def build_default_fallback_chain(preferred: str) -> list[str]:
    """Standard fallback chain: preferred -> Sonnet -> Haiku.

    Skips duplicates if the preferred model is already Sonnet or Haiku.
    Haiku at the tail is the always-available safety net for users on
    Claude.ai subscriptions where Sonnet/Opus aren't accessible.
    """
    sonnet = "claude-sonnet-4-6"
    haiku = "claude-haiku-4-5-20251001"
    chain = [preferred]
    if preferred != sonnet:
        chain.append(sonnet)
    if preferred != haiku:
        chain.append(haiku)
    return chain


def parse_json_response(text: str) -> dict[str, Any]:
    """Parse a JSON object from an LLM response. Tolerates ``` fences AND
    any trailing prose after the close fence.

    Observed v0.9-milestone-1 failure: a Haiku response of the shape
    ```json
    {...valid json...}
    ```
    Here is a brief explanation of my reasoning...
    ...broke the original "strip close fence only when text endswith ``` "
    logic. The trailing prose meant `endswith("```")` returned False, so
    the close fence was kept; `json.loads` then raised "Extra data" on
    the leading ```. Use `JSONDecoder.raw_decode` instead — it parses
    the first valid JSON value and reports the end position, so anything
    after is naturally ignored.
    """
    text = text.strip()
    # Strip the OPENING fence if present (with or without `json` lang tag).
    if text.startswith("```"):
        text = text.split("\n", 1)[1] if "\n" in text else text[3:]
    # Skip leading whitespace before the JSON body.
    text = text.lstrip()
    # raw_decode returns (obj, end_idx); ignore anything after end_idx.
    # That naturally handles a close fence + trailing prose.
    obj, _end = json.JSONDecoder().raw_decode(text)
    return obj
