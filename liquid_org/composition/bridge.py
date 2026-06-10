"""v1.5 ANTI-OVERFIT-1: canonical builder for the Claude-Code bridge seam set.

The five seams (llm_factory, signature_client, matcher_client, signature_cache,
judge_client) must be wired together everywhere the org runs against the live
``claude -p`` CLI — otherwise the FIRST call to a missing seam falls back to
``AnthropicCaller`` and 401s under a Claude-Code OAuth token.

History: this helper exists because the inline seam-construction block was
copy-pasted into ``scripts/tools/self_mod_attempt.py`` (v1.5 initial bridge)
and then again into ``scripts/self_evolve_loop.py`` (v1.5 drift-1 fix). The
duplication is exactly the failure mode anti-overfit-1 catches — every NEW
external-task CLI (dogfood_calibrated, run_multi_trial, real_repo_dogfood)
needs the same seam set, and inlining the construction 5× makes it inevitable
that one of them drifts (misses a seam, picks a different model alias, swaps
``json_only``). Centralizing here closes that drift surface.

Contract (stable; new entries may be added, never removed or renamed):

    build_claude_code_seams(model: str = "opus") -> dict

    {
        "llm_factory":      LLMFactory     (claude_code_llm_factory(model))
        "signature_client": LLMCaller      (ClaudeCodeCaller(json_only=True))
        "matcher_client":   LLMCaller      (== signature_client; same instance)
        "signature_cache":  SignatureCache (disk-backed, .cache/signatures/)
        "judge_client":     LLMCaller      (ClaudeCodeCaller(json_only=True))
    }

The dict shape (not a tuple) is intentional: callers thread only the seams
their runner accepts (e.g. toy-task paths skip judge_client). New seams can
be added without churning every call site.

Construction-fresh on every call — no module-level singletons. The seams
are cheap to build (no I/O until first use) and the per-call independence
makes it safe to share the dict shape across test fixtures with monkeypatch.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    # Avoid import cycles at module load time. The orchestrator module
    # imports from composition.signature, which has no reverse edge into
    # bridge — but keeping the runtime import lazy lets this module load
    # without dragging the orchestrator's transitive graph along.
    pass


def build_claude_code_seams(model: str = "opus") -> dict[str, Any]:
    """Build the v1.5 Claude-Code bridge seam set.

    Returns a dict with stable keys ``{"llm_factory", "signature_client",
    "matcher_client", "signature_cache", "judge_client"}``. Callers thread
    only the seams their runner accepts; the dict shape lets new seams ship
    without breaking call sites that ignore them.

    ``model``: model alias passed to ``claude_code_llm_factory``. The CLI
    accepts ``"opus"``/``"sonnet"``/``"haiku"`` aliases; full model IDs
    risk CLI-side rejection (the CLI exposes a different namespace than
    the SDK). Default ``"opus"`` matches the standing preference.

    All five seams are constructed FRESH on every call — no module-level
    caching. ``ClaudeCodeCaller`` has no per-call state, so the same
    instance backs signature + matcher (mirrors the
    self_mod_attempt.py pattern: ``matcher_client = signature_client``).
    The judge_client is a SEPARATE instance to keep the "no shared state
    across the apply-grade boundary" invariant intact even though
    ``ClaudeCodeCaller`` is currently stateless.
    """
    # Lazy imports: keep this module's load cheap and decoupled from the
    # orchestrator's heavyweight transitive graph. The factory function
    # lives in orchestrator.py for historical reasons (it's the canonical
    # LLMFactory builder there); the caller / cache live under composition.
    from liquid_org.composition.llm import ClaudeCodeCaller
    from liquid_org.composition.signature import SignatureCache
    from liquid_org.orchestrator import claude_code_llm_factory

    llm_factory = claude_code_llm_factory(model)
    # signature + matcher share a JSON-only backend — same instance is fine,
    # ClaudeCodeCaller has no per-call state. Mirrors the self_mod_attempt.py
    # and self_evolve_loop.py inline patterns this helper replaces.
    signature_client = ClaudeCodeCaller(json_only=True)
    matcher_client = signature_client
    # Disk-backed under .cache/signatures/ (project root). Neutralizes the
    # CLI's lack of a --temperature flag so identical tasks keep mapping to
    # the same signature across runs.
    signature_cache = SignatureCache()
    # judge_diff parses a single JSON object from the response; json_only
    # mirrors the signature/matcher contract and keeps the verdict
    # parseable. Separate instance from signature/matcher: the bridge
    # contract is "no shared state across the apply-grade boundary," and
    # while ClaudeCodeCaller is stateless today, the separation preserves
    # the invariant against future state additions.
    judge_client = ClaudeCodeCaller(json_only=True)

    return {
        "llm_factory": llm_factory,
        "signature_client": signature_client,
        "matcher_client": matcher_client,
        "signature_cache": signature_cache,
        "judge_client": judge_client,
    }


def build_agent_sdk_seams(
    model: str = "opus", *, tools: str | list[str] = "readonly"
) -> dict[str, Any]:
    """Build the agent-sdk bridge seam set (the PRODUCTION transport).

    Mirrors :func:`build_claude_code_seams` but backs every seam with
    :class:`AgentSdkCaller` (the Claude Agent SDK) instead of
    :class:`ClaudeCodeCaller` (the ``claude -p`` bridge). Same five stable
    keys ``{"llm_factory", "signature_client", "matcher_client",
    "signature_cache", "judge_client"}`` so it slots into ``compose_and_run``
    exactly where the claude-cli seams do.

    Unlike the CLI bridge, the agent-sdk transport supports TOOL-USING
    talents: the ``llm_factory`` wires each talent to an ``AgentSdkCaller``
    with that talent's ``persona_prompt`` and the ``tools`` policy (default
    ``"readonly"`` = Read/Grep/Glob — talents inspect the real context). The
    signature/matcher/judge clients want pure JSON, so they get
    ``tools="none"`` (a clean, tool-less completion).

    ``model``: model alias every talent runs on (default ``"opus"`` — the
    standing preference). Per-talent model routing is intentionally not
    supported here, mirroring ``claude_code_llm_factory``.

    LAZY-IMPORT SAFE: this module — and importing
    ``AgentSdkCaller`` itself — does NOT import ``claude_agent_sdk``. The
    dependency only materializes inside ``AgentSdkCaller.__call__`` when a
    seam is actually exercised, so building the seam set never requires the
    optional package.

    All five seams are constructed FRESH on every call (no module-level
    caching). ``AgentSdkCaller`` has no per-call state, so signature + matcher
    share one instance; judge is a SEPARATE instance to keep the "no shared
    state across the apply-grade boundary" invariant.
    """
    from liquid_org.composition.llm import AgentSdkCaller
    from liquid_org.composition.signature import SignatureCache

    # Each talent -> an AgentSdkCaller carrying that talent's persona as the
    # system prompt, with the requested tool policy. This is the seam that
    # closes the LLM-narrator-only gap: a readonly talent can Read/Grep/Glob.
    def llm_factory(talent: Any) -> AgentSdkCaller:
        return AgentSdkCaller(
            model=model,
            system_prompt=talent["persona_prompt"],
            tools=tools,
        )

    # signature + matcher want PURE JSON output — a clean tool-less completion.
    # Same instance (AgentSdkCaller is stateless); mirrors build_claude_code_seams.
    signature_client = AgentSdkCaller(model=model, tools="none")
    matcher_client = signature_client
    signature_cache = SignatureCache()
    # judge_diff parses a single JSON object; tools="none" keeps it parseable.
    # Separate instance from signature/matcher (apply-grade boundary invariant).
    judge_client = AgentSdkCaller(model=model, tools="none")

    return {
        "llm_factory": llm_factory,
        "signature_client": signature_client,
        "matcher_client": matcher_client,
        "signature_cache": signature_cache,
        "judge_client": judge_client,
    }
