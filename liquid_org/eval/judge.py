"""v0.8 LLM-as-judge semantic-quality gate.

Single-axis, gate-only judge for self-modification patches. The judge
asks ONE question: does the diff actually change observable behavior in
the intended way, or is the new code path dead / cosmetic / never reached?

**Design constraints (per the v0.8 expert review that approved the
proposal):**

1. **Single-axis.** The prompt asks one yes/no question. Multi-axis
   evaluation (correctness + style + safety + ...) drifts toward the
   proposer's own self-assessment style and stops correlating with the
   ground-truth "is this real?" signal. One axis, one decision.

2. **Different model family from the proposer.** The proposer is
   `claude-sonnet-4-6`; the judge defaults to `claude-haiku-4-5-20251001`
   (smaller model, same provider). A different *provider* would be
   ideal but isn't available in this codebase — the size gap is the
   best available partial mitigation against the proposer rubber-
   stamping its own work.

3. **Gate-only, NEVER a training target.** The judge's verdict is used
   only as an auto-merge precondition in `liquid_org.self_mod`. It is
   NOT folded into the v0.1 composite, NOT consumed by matcher /
   Thompson / Revise. Reading it back from `raw_outcome.judge_verdict`
   is fine; gradients to it are forbidden by construction (we never
   write it into `outcome_metrics_normalized`).

**v0.8.1 — versioned prompts.** The prompt body lives in
`liquid_org.eval.judge_prompts` as one immutable module per version.
`judge_diff(..., prompt_version=LATEST)` selects which body to send;
the resulting `JudgeVerdict.prompt_version` is stamped onto
`raw_outcome.judge_verdict` so every verdict is forever attributable
to a specific, frozen prompt. v1 = the original validator-extract-
helper prompt that calibrated 20/20; v2 adds two CLI-flag few-shots
for the dominant self-mod traffic class (CLI flag additions to
`scripts/dogfood_*.py`). The judge is no longer a rubber stamp on
flag-addition diffs simply because no few-shot resembled them. See
`liquid_org/eval/judge_prompts/README.md` for the contract.

Tests inject a fake `LLMCaller`; production calls go through
`AnthropicCaller("claude-haiku-4-5-20251001")` via the default factory.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Callable

from liquid_org.eval.judge_prompts import LATEST, get_prompt

if TYPE_CHECKING:
    from liquid_org.composition.llm import LLMCaller


# Default judge model: smaller than the proposer (Sonnet) so the judge
# isn't simply restating the proposer's own justification. Override per-
# call by passing a `client=` to `judge_diff`.
DEFAULT_JUDGE_MODEL = "claude-haiku-4-5-20251001"


# v1.5 ANTI-OVERFIT-3: module-level bridge-mode hook.
#
# Background: under the Claude-Code OAuth bridge (sk-ant-oat... tokens),
# `_default_client()` constructs an `AnthropicCaller` that 401s on the
# first call. Pre-anti-overfit-3, when a caller (e.g. the prototype
# `scripts/tools/self_mod_attempt.py` or any future external-task CLI)
# forgot to thread an explicit `judge_client=` into `judge_diff`, the
# judge silently fell back to `_default_client()` and 401d at the merge
# gate — and worse, the judge prompt corpus was calibrated only on
# self-mod-shaped diffs because the live self-mod path shipped with the
# judge effectively OFF.
#
# The bridge-mode hook lets a caller register a process-wide policy:
# "we're on the live-model bridge; never let `judge_diff` fall back to
# AnthropicCaller." Two layered behaviors when bridge_mode is True and
# `judge_diff` is called with `client=None`:
#
#   (a) If `_BRIDGE_CLIENT_FACTORY` is registered: build a client via
#       the factory and use it. Preferred — the caller has expressed
#       intent ("here's how to build me one") and the judge gate fires
#       end-to-end.
#   (b) Otherwise: return a fail-closed JudgeVerdict (decision=False)
#       so the merge gate refuses by default. NEVER fall through to
#       `_default_client()` — that's the 401-on-OAuth path that
#       anti-overfit-3 closes.
#
# Reset by calling `set_bridge_mode(False)` (and tests MUST do so in
# teardown — see the autouse fixture in `tests/test_judge.py`).
_BRIDGE_MODE: bool = False
_BRIDGE_CLIENT_FACTORY: "Callable[[], LLMCaller] | None" = None


def set_bridge_mode(
    enabled: bool,
    client_factory: "Callable[[], LLMCaller] | None" = None,
) -> None:
    """Register process-wide bridge-mode policy for `judge_diff`.

    When `enabled=True` and a subsequent `judge_diff` call passes
    `client=None`, the judge MUST NOT silently fall back to
    `_default_client()` (which constructs an `AnthropicCaller` and 401s
    under Claude-Code OAuth tokens). Instead:

      - If `client_factory` is not None: call it to build a client and
        use it (preferred — caller expressed intent).
      - If `client_factory` is None: return a fail-closed verdict
        (`decision=False`, reason mentions "bridge_mode") so the merge
        gate refuses by default.

    Pass `enabled=False` to clear the policy (and the factory). The
    `client_factory` argument is IGNORED when `enabled=False`.

    Module-level state — tests MUST reset by calling
    `set_bridge_mode(False)` in teardown. The fixture in
    `tests/test_judge.py` does this autouse.
    """
    global _BRIDGE_MODE, _BRIDGE_CLIENT_FACTORY
    _BRIDGE_MODE = bool(enabled)
    _BRIDGE_CLIENT_FACTORY = client_factory if enabled else None


def get_bridge_mode() -> bool:
    """Inspect the current bridge-mode policy. Diagnostic helper."""
    return _BRIDGE_MODE


# Back-compat re-export: pre-v0.8.1 tests (and any external callers)
# imported `JUDGE_PROMPT_TEMPLATE` directly from `liquid_org.eval.judge`.
# We keep that name pointing at the LATEST body so the import doesn't
# break, while production code threads the version explicitly through
# `judge_diff(..., prompt_version=...)`.
JUDGE_PROMPT_TEMPLATE = get_prompt(LATEST)


@dataclass
class JudgeVerdict:
    """A single-axis judgment of a diff's semantic realness.

    `decision`: True if the diff actually implements the intended change,
        False if the change is cosmetic / dead / shadowed.
    `confidence`: judge's self-reported confidence in [0.0, 1.0]. Used
        only for diagnostics — the gate consumer treats `decision`
        as the binary signal.
    `reason`: short natural-language explanation. Logged into
        `raw_outcome.judge_verdict` so a human can audit the gate later.
    `prompt_version`: which `judge_prompts.vN` body produced this
        verdict. Required for re-calibration / replay; written into
        `raw_outcome.judge_verdict.prompt_version` by the recorder.
        Defaults to LATEST so direct `JudgeVerdict(...)` construction
        in tests / fallback paths still gets a sensible value.
    """

    decision: bool
    confidence: float
    reason: str
    prompt_version: str = field(default=LATEST)

    def to_dict(self) -> dict:
        """Plain-dict form for JSON storage in `raw_outcome.judge_verdict`."""
        return {
            "decision": self.decision,
            "confidence": self.confidence,
            "reason": self.reason,
            "prompt_version": self.prompt_version,
        }


def _default_client() -> "LLMCaller":
    """Construct the production judge client. Imported lazily so test
    runs that always inject a fake client never need credentials.

    drift-1 (v1.5 bridge contract): this is the PROVEN 401 site under
    Claude-Code OAuth tokens (sk-ant-oat...). The AnthropicCaller below
    rejects those credentials at __init__ / first call. Any caller that
    is on the `--use-claude-code` bridge path MUST pass an explicit
    `client=` (typically a `ClaudeCodeCaller(json_only=True)`) to
    `judge_diff`; falling through to this default will 401 the very
    first auto-merge attempt. The seam set wired by callers like
    `scripts/self_evolve_loop.py` and `scripts/tools/self_mod_attempt.py`
    therefore includes a `judge_client` alongside the
    llm_factory / signature / matcher / signature_cache quartet — making
    it a quintet. See also
    `liquid_org.orchestration.self_mod.run_self_mod_attempt`'s
    `judge_client` parameter which threads the bridge through to
    `judge_diff`.
    """
    from liquid_org.composition.llm import AnthropicCaller

    return AnthropicCaller(model=DEFAULT_JUDGE_MODEL)


def _parse_verdict(text: str, *, prompt_version: str = LATEST) -> JudgeVerdict:
    """Parse the judge's JSON response. Tolerates trailing prose, ```
    fences, and partial outputs. Falls back to `decision=False` (the
    conservative gate-fail state) when the response can't be parsed —
    a malformed judge response should never let a patch through.
    """
    text = text.strip()
    # Strip ``` fences if present.
    if text.startswith("```"):
        text = text.split("\n", 1)[1] if "\n" in text else text[3:]
        if text.endswith("```"):
            text = text[:-3].rstrip()
    # Take the FIRST balanced {...} block — the judge sometimes appends
    # a trailing comment after the JSON despite the prompt's instruction.
    start = text.find("{")
    if start == -1:
        return JudgeVerdict(
            decision=False,
            confidence=0.0,
            reason=f"unparseable judge response (no JSON): {text[:200]!r}",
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
        return JudgeVerdict(
            decision=False,
            confidence=0.0,
            reason=f"unparseable judge response (no closing brace): {text[:200]!r}",
            prompt_version=prompt_version,
        )
    blob = text[start:end]
    try:
        data = json.loads(blob)
    except json.JSONDecodeError as e:
        return JudgeVerdict(
            decision=False,
            confidence=0.0,
            reason=f"unparseable judge response: {e!s}: {blob[:200]!r}",
            prompt_version=prompt_version,
        )
    decision = data.get("decision")
    if not isinstance(decision, bool):
        return JudgeVerdict(
            decision=False,
            confidence=0.0,
            reason=f"missing/invalid decision in judge response: {data!r}",
            prompt_version=prompt_version,
        )
    confidence = data.get("confidence", 0.0)
    try:
        confidence = float(confidence)
    except (TypeError, ValueError):
        confidence = 0.0
    confidence = max(0.0, min(1.0, confidence))
    reason = str(data.get("reason", ""))[:1000]
    return JudgeVerdict(
        decision=decision,
        confidence=confidence,
        reason=reason,
        prompt_version=prompt_version,
    )


def judge_diff(
    diff: str,
    task_description: str,
    *,
    client: "LLMCaller | None" = None,
    max_tokens: int = 600,
    prompt_version: str = LATEST,
) -> JudgeVerdict:
    """Single-axis judgment of whether a diff is semantically real.

    Returns a `JudgeVerdict`. On any LLM/parse error the verdict defaults
    to `decision=False` — the gate consumer ALWAYS refuses on failure,
    so a flaky judge cannot leak a bad patch to main.

    `client` is the LLM transport. Defaults to a Haiku-backed
    `AnthropicCaller`. Tests inject a fake. The judge runs at
    `temperature=0.0` for determinism — calibration depends on the
    same diff yielding the same verdict across runs.

    `prompt_version` selects which immutable prompt body from
    `liquid_org.eval.judge_prompts` to use. Defaults to `LATEST` (the
    current production default). The selected version is stamped onto
    the returned verdict so the gate consumer can record provenance.
    Unknown versions raise `KeyError` loudly — typo-protection against
    silently falling back to LATEST.

    v1.5 ANTI-OVERFIT-3 (bridge_mode): when `client is None` AND
    `set_bridge_mode(True, ...)` was previously called, the legacy
    `_default_client()` SDK-construction path is bypassed. The
    registered `client_factory` (if any) builds a client; otherwise the
    judge fails closed (`decision=False`) without making any LLM call.
    This closes the silent-fallback failure mode where a caller forgot
    to thread `judge_client=` and `judge_diff` quietly 401'd on the
    Claude-Code OAuth bridge.
    """
    if client is None:
        if _BRIDGE_MODE:
            # v1.5 ANTI-OVERFIT-3: bridge mode is active. NEVER construct
            # AnthropicCaller — that's the 401-on-OAuth path. Prefer the
            # registered factory; fail closed otherwise.
            if _BRIDGE_CLIENT_FACTORY is not None:
                client = _BRIDGE_CLIENT_FACTORY()
            else:
                return JudgeVerdict(
                    decision=False,
                    confidence=0.0,
                    reason=(
                        "bridge_mode: no judge client provided "
                        "(set_bridge_mode(True) without client_factory; "
                        "caller must pass judge_client= explicitly)"
                    ),
                    prompt_version=prompt_version,
                )
        else:
            client = _default_client()
    template = get_prompt(prompt_version)
    # Truncate very long diffs to keep within Haiku's context comfortably.
    # 12k chars is roughly ~3k tokens — enough for any patch this system
    # composes (typical patch is <2k chars) with headroom for edge cases.
    if len(diff) > 12000:
        diff = diff[:12000] + "\n... [diff truncated]"
    if len(task_description) > 2000:
        task_description = task_description[:2000] + " ..."
    prompt = template.format(task_description=task_description, diff=diff)
    try:
        response = client(prompt, max_tokens=max_tokens, temperature=0.0)
    except Exception as e:
        return JudgeVerdict(
            decision=False,
            confidence=0.0,
            reason=f"judge LLM call failed: {type(e).__name__}: {e!s}"[:1000],
            prompt_version=prompt_version,
        )
    return _parse_verdict(response, prompt_version=prompt_version)
