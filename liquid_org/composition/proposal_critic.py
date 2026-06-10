"""AutoScientists import #3 — the PROPOSAL CRITIC.

A cheap LLM critic pass BETWEEN mutation emission (`propose_mutants`) and
compile (`compile_org`). It scores / vetoes a proposed mutation BEFORE
runtime compute is spent composing + running it, so an obvious-loser edit
is skipped instead of composed, run, graded, and rejected every cycle.

This reuses the `liquid_org.eval.judge` scaffolding — ONE temperature=0.0
LLM call through the SAME client seam, a tolerant JSON parser, and the
SAME OAuth-safe `set_bridge_mode` hook the judge uses — but it is a
DISTINCT evaluator with the OPPOSITE failure posture:

  JUDGE  (post-hoc diff gate)   → FAIL CLOSED. On any LLM/parse error the
      verdict is `decision=False`: a flaky judge must never leak a bad
      patch through the auto-merge gate.

  CRITIC (pre-hoc proposal gate) → FAIL OPEN. On any LLM/parse error the
      critique is a non-veto PASS-THROUGH (`decision="keep"`,
      `confidence=0.0`, `reason="critic_error: ..."`). This is the
      load-bearing anti-starvation property: a critic outage or a bad
      parse must NOT silently veto every proposal and starve the mutation
      search. The critic is an OPTIMIZATION (skip obvious losers), never
      a correctness gate — when it can't speak, the pipeline proceeds.

The critic prompt lives in `liquid_org.composition.critic_prompts` —
its OWN version namespace, NOT the judge's. `critique_proposal(...,
prompt_version=LATEST)` selects the body; the resulting
`ProposalCritique.prompt_version` stamps provenance onto every critique.

Bridge mode: the critic honors `judge.set_bridge_mode(...)` (the SAME
process-wide hook) so it is OAuth-safe — under the Claude-Code OAuth
bridge a `client=None` call routes to the registered factory instead of
constructing an `AnthropicCaller` that would 401. But, FAIL-OPEN: when
bridge mode is on with no factory, the critic returns a non-veto
pass-through (not a fail-closed veto like the judge).

Tests inject a fake `LLMCaller`; production calls go through the same
client seam the caller threads in (typically a `ClaudeCodeCaller` on the
bridge, or an `AnthropicCaller` off it).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from liquid_org.composition.critic_prompts import LATEST, get_critic_prompt
from liquid_org.eval.judge import get_bridge_mode

if TYPE_CHECKING:
    from liquid_org.composition.llm import LLMCaller


# Default critic model: same family / size as the judge (Haiku). The
# critic only needs strict JSON + a cheap a-priori call, never deep
# reasoning. Override per-call by passing `client=` to `critique_proposal`.
DEFAULT_CRITIC_MODEL = "claude-haiku-4-5-20251001"


@dataclass
class ProposalCritique:
    """One a-priori critique of a proposed mutation.

    `decision`: "keep" (compose it) or "veto" (skip it). The SOFT
        consumer (`proposal_filter` stage 2) treats "veto" as a logged
        ordering signal only; the HARD consumer drops it.
    `confidence`: the critic's self-reported confidence in [0.0, 1.0].
        0.0 on any error path (the pass-through critique).
    `predicted_effect`: signed guess of the mutation's effect on outcome
        quality, in [-1.0, 1.0]. Used by stage-2 SOFT mode as the
        ordering key (survivors sorted by predicted_effect desc). 0.0 on
        any error path — an error contributes no ordering signal.
    `reason`: short natural-language explanation, logged into the
        proposal disposition so an auditor can see why a proposal was
        vetoed / down-ranked. On error this is `"critic_error: ..."`.
    `prompt_version`: which `critic_prompts.vN` body produced this
        critique. Defaults to LATEST so direct construction in
        tests / fallback paths still gets a sensible value.
    """

    decision: str  # "keep" | "veto"
    confidence: float
    predicted_effect: float
    reason: str
    prompt_version: str = field(default=LATEST)

    @property
    def is_veto(self) -> bool:
        """True iff the critic vetoed the proposal. A spelling so the
        consumer reads at the call site (mirrors `is_dead_end`)."""
        return self.decision == "veto"

    def to_dict(self) -> dict:
        """Plain-dict form for JSON storage in the disposition log."""
        return {
            "decision": self.decision,
            "confidence": self.confidence,
            "predicted_effect": self.predicted_effect,
            "reason": self.reason,
            "prompt_version": self.prompt_version,
        }


def _pass_through(reason: str, *, prompt_version: str) -> ProposalCritique:
    """The FAIL-OPEN critique: a non-veto pass-through with zero signal.

    Returned on EVERY error path (LLM raised, unparseable response,
    bridge-mode with no factory). `decision="keep"` so the proposal
    survives; `confidence=0.0` + `predicted_effect=0.0` so it contributes
    no ordering signal; `reason` carries the diagnostic. This is the
    anti-starvation guarantee: a critic that cannot speak must not veto.
    """
    return ProposalCritique(
        decision="keep",
        confidence=0.0,
        predicted_effect=0.0,
        reason=reason[:1000],
        prompt_version=prompt_version,
    )


def _parse_critique(
    text: str, *, prompt_version: str = LATEST
) -> ProposalCritique:
    """Parse the critic's JSON response. Tolerates trailing prose, ```
    fences, and partial outputs (mirrors `judge._parse_verdict`). On ANY
    parse failure, FAILS OPEN to a non-veto pass-through — NOT a veto.

    A malformed critic response must never silently veto a proposal: the
    critic is an optimization, so a bad parse degrades to "no opinion,
    keep it" rather than "drop it."
    """
    text = text.strip()
    # Strip ``` fences if present.
    if text.startswith("```"):
        text = text.split("\n", 1)[1] if "\n" in text else text[3:]
        if text.endswith("```"):
            text = text[:-3].rstrip()
    # Take the FIRST balanced {...} block — the critic sometimes appends
    # a trailing comment after the JSON despite the prompt's instruction.
    start = text.find("{")
    if start == -1:
        return _pass_through(
            f"critic_error: unparseable response (no JSON): {text[:200]!r}",
            prompt_version=prompt_version,
        )
    depth = 0
    end = -1
    for i in range(start, len(text)):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                end = i + 1
                break
    if end == -1:
        return _pass_through(
            f"critic_error: unparseable response (no closing brace): {text[:200]!r}",
            prompt_version=prompt_version,
        )
    blob = text[start:end]
    try:
        data = json.loads(blob)
    except json.JSONDecodeError as e:
        return _pass_through(
            f"critic_error: unparseable response: {e!s}: {blob[:200]!r}",
            prompt_version=prompt_version,
        )

    decision = data.get("decision")
    # Normalize: only the exact tokens "keep"/"veto" are honored. Any
    # other value FAILS OPEN to keep (never a surprise veto from a
    # malformed decision field).
    if not isinstance(decision, str) or decision not in ("keep", "veto"):
        return _pass_through(
            f"critic_error: missing/invalid decision in response: {data!r}",
            prompt_version=prompt_version,
        )

    confidence = data.get("confidence", 0.0)
    try:
        confidence = float(confidence)
    except (TypeError, ValueError):
        confidence = 0.0
    confidence = max(0.0, min(1.0, confidence))

    predicted_effect = data.get("predicted_effect", 0.0)
    try:
        predicted_effect = float(predicted_effect)
    except (TypeError, ValueError):
        predicted_effect = 0.0
    predicted_effect = max(-1.0, min(1.0, predicted_effect))

    reason = str(data.get("reason", ""))[:1000]
    return ProposalCritique(
        decision=decision,
        confidence=confidence,
        predicted_effect=predicted_effect,
        reason=reason,
        prompt_version=prompt_version,
    )


def critique_proposal(
    proposal: str,
    task: str,
    *,
    client: "LLMCaller | None" = None,
    max_tokens: int = 600,
    prompt_version: str = LATEST,
) -> ProposalCritique:
    """A-priori critique of whether a proposed mutation is worth composing.

    Returns a `ProposalCritique`. CRITICAL FAILURE POSTURE — the opposite
    of `judge_diff`: on ANY LLM/parse error the critique FAILS OPEN to a
    non-veto pass-through (`decision="keep"`, `confidence=0.0`,
    `reason="critic_error: ..."`). A critic outage / bad parse therefore
    NEVER silently vetoes a proposal and starves the mutation pipeline.

    `proposal` is a short human-readable description of the mutation
    (operator + what it changes about topology / persona). `task` is the
    minimal task context. Both are rendered into the critic prompt.

    `client` is the LLM transport. Tests inject a fake. The critic runs at
    `temperature=0.0` for determinism. Mirrors `judge_diff`'s seam exactly
    so the LLM plumbing is shared, not rebuilt.

    `prompt_version` selects which immutable body from
    `liquid_org.composition.critic_prompts` to use (its OWN namespace, NOT
    the judge's). Unknown versions raise `KeyError` loudly (typo-protection)
    — BEFORE any LLM call, mirroring the judge.

    Bridge mode (OAuth-safe): when `client is None` AND
    `judge.set_bridge_mode(True, ...)` was set, the legacy
    `_default_client()` AnthropicCaller path is bypassed (it 401s under
    Claude-Code OAuth tokens). The registered factory builds a client if
    present; otherwise — unlike the judge, which fails CLOSED here — the
    critic FAILS OPEN to a pass-through so the missing-factory
    misconfiguration cannot starve the pipeline.
    """
    # Resolve the prompt FIRST so a bad `prompt_version` raises loudly
    # before any LLM call (mirrors judge_diff; typo-protection).
    template = get_critic_prompt(prompt_version)

    if client is None:
        if get_bridge_mode():
            # Bridge mode active. NEVER construct AnthropicCaller (the
            # 401-on-OAuth path). Prefer the registered factory. Read it
            # FRESH from the judge module so a factory registered after
            # import is honored.
            from liquid_org.eval import judge as _judge_mod

            factory = _judge_mod._BRIDGE_CLIENT_FACTORY
            if factory is not None:
                client = factory()
            else:
                # FAIL OPEN (NOT fail-closed like the judge): a missing
                # factory is a misconfiguration that must not veto.
                return _pass_through(
                    "critic_error: bridge_mode active with no client_factory "
                    "(caller must pass critic_client= explicitly)",
                    prompt_version=prompt_version,
                )
        else:
            client = _default_client()

    if len(proposal) > 4000:
        proposal = proposal[:4000] + "\n... [proposal truncated]"
    if len(task) > 2000:
        task = task[:2000] + " ..."
    prompt = template.format(task_context=task, proposal=proposal)
    try:
        response = client(prompt, max_tokens=max_tokens, temperature=0.0)
    except Exception as e:  # noqa: BLE001 — fail OPEN on any transport error
        return _pass_through(
            f"critic_error: LLM call failed: {type(e).__name__}: {e!s}",
            prompt_version=prompt_version,
        )
    return _parse_critique(response, prompt_version=prompt_version)


def _default_client() -> "LLMCaller":
    """Construct the production critic client. Imported lazily so test
    runs that always inject a fake client never need credentials.

    Mirrors `judge._default_client`: this is the 401 site under
    Claude-Code OAuth tokens, which is exactly why `critique_proposal`
    honors `set_bridge_mode` for `client=None` calls on the bridge path.
    """
    from liquid_org.composition.llm import AnthropicCaller

    return AnthropicCaller(model=DEFAULT_CRITIC_MODEL)


__all__ = [
    "DEFAULT_CRITIC_MODEL",
    "ProposalCritique",
    "critique_proposal",
]
