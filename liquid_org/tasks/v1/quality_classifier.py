"""v1.0 M2 — LLM-as-classifier for candidate quality.

Given a `RawCandidate` from M1 sources, classifies whether it's a
GOOD training task for the v1.0 auto-task-generator pipeline. The
classifier output is the gate between the raw source firehose and
the M3 spec_synthesizer + M4 validator stages.

# Why a classifier (vs M4 validator running on everything)

M4's clone+install+verify gate is expensive (~30s-5min per
candidate depending on repo size + dep set). M2 is the cheap
filter: a single Haiku LLM call (~$0.001) decides whether to spend
M4's budget. Without M2, M5 refresh CLI would burn $/cycle linearly
with raw-source size — at 100 candidates/refresh that's $100s
weekly just to find the ~5-10 that actually pass M4.

# Output shape

`ClassificationResult` mirrors `JudgeVerdict` (v0.8 LLM-as-judge):
versioned prompt + decision + confidence + reasoning. Adds
`rubric_signals` because the classifier evaluates 5 criteria and
the M5 refresh PR review benefits from seeing WHICH criterion the
classifier failed on (operator can spot-check whether the
classifier was wrong about a specific signal).

# Conservative fail-closed

Any LLM/parse error returns `decision=False`. The M2 classifier
sits BEFORE the M4 validator — a false reject (good candidate
rejected) is cheap (operator notices the refresh PR has fewer
than expected accepted candidates, manually adds one); a false
accept (bad candidate accepted + flows into M4) wastes M4 budget
+ may smuggle a bad spec into REGISTRY if M4 has a blind spot.
Default-deny is the v0.8/v0.9 judge pattern, preserved here.

# Held-out eval set deferred

Per the design doc M2 spec ("Done when: held-out classifier
accuracy >= 80%"), the 50-example labeled set is a separate data
work-item — same pattern as the v0.9 M4 registry scaffold (which
shipped the validator before the 5+ OSS specs). The classifier
SHIPS HERE; calibration against held-out examples is the
follow-up commit when the data is assembled.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import TYPE_CHECKING

from liquid_org.security import sanitize_proposer_snapshot
from liquid_org.tasks.v1.classifier_prompts import LATEST, get_prompt
from liquid_org.tasks.v1.sources import RawCandidate


if TYPE_CHECKING:
    from liquid_org.composition.llm import LLMCaller


DEFAULT_CLASSIFIER_MODEL = "claude-haiku-4-5-20251001"


# The full rubric criterion names (single source of truth — both
# the prompt template lists these AND `_parse_classification` checks
# the response includes all five). M3+ consumers reading
# `ClassificationResult.rubric_signals` can iterate this constant
# instead of guessing the schema.
RUBRIC_CRITERIA: tuple[str, ...] = (
    "clear_bug",
    "test_exists",
    "small_scope",
    "no_api_change",
    "no_security_surface",
)


@dataclass(frozen=True, kw_only=True)
class ClassificationResult:
    """Quality-classification verdict on a single `RawCandidate`.

    `decision`: True iff the candidate is a good training task
        (rubric AND: all 5 signals True).
    `confidence`: self-reported certainty in [0, 1]. Diagnostic
        only — the M5 refresh CLI reads `decision` as the binary gate.
    `reasoning`: short natural-language explanation. v1.0 M2.1:
        sanitized via `sanitize_proposer_snapshot` before storage so
        a prompt-injected response can't propagate `</repo-context>`
        + injection text into the refresh PR body OR into any future
        M5 LLM summarizer that reads it. Capped at 1000 chars by
        the parser.
    `rubric_signals`: per-criterion bools. Names defined by
        `RUBRIC_CRITERIA`. Wrapped in `MappingProxyType` (M1.1
        precedent — frozen-dataclass doesn't freeze dict contents,
        so explicit immutability prevents downstream mutation).
    `prompt_version`: which prompt body produced this verdict.
        Required for calibration replay (the held-out eval set
        re-grades classifications when a new prompt version ships).
    `model_id`: v1.0 M2.1 — which Anthropic model produced this
        verdict. Required for calibration replay across model
        upgrades — a haiku-4-6 release would produce verdicts
        STAMPED `prompt_version="v1"` but those are NOT comparable
        with haiku-4-5-20251001 verdicts. Without this field,
        historical verdicts under mixed models are unrecoverably
        un-partitionable. (Rollback reviewer flagged this as the
        single IRREVERSIBLE M2 finding.)
    """

    decision: bool
    confidence: float
    reasoning: str
    rubric_signals: Mapping[str, bool]
    prompt_version: str = field(default=LATEST)
    model_id: str = field(default="unknown")

    def __post_init__(self) -> None:
        # M1.1 immutability precedent — wrap rubric_signals so a
        # downstream consumer can't mutate it.
        if not isinstance(self.rubric_signals, MappingProxyType):
            object.__setattr__(
                self,
                "rubric_signals",
                MappingProxyType(dict(self.rubric_signals)),
            )

    def to_dict(self) -> dict:
        """Plain-dict form for persistence (refresh PR body,
        future REGISTRY-row provenance, etc.)."""
        return {
            "decision": self.decision,
            "confidence": self.confidence,
            "reasoning": self.reasoning,
            "rubric_signals": dict(self.rubric_signals),
            "prompt_version": self.prompt_version,
            "model_id": self.model_id,
        }


def _default_client() -> "LLMCaller":
    """Construct the production classifier client. Lazy import so
    test runs that inject a fake never need credentials."""
    from liquid_org.composition.llm import AnthropicCaller

    return AnthropicCaller(model=DEFAULT_CLASSIFIER_MODEL)


def _empty_rubric() -> dict[str, bool]:
    """Conservative-fail rubric: all False. Used when the LLM
    response can't be parsed — decision goes False too, so the
    candidate is rejected at the M2 gate (NOT passed downstream
    to M4)."""
    return {criterion: False for criterion in RUBRIC_CRITERIA}


def _parse_classification(
    text: str,
    *,
    prompt_version: str = LATEST,
    model_id: str = "unknown",
) -> ClassificationResult:
    """Robust JSON parser modeled on `liquid_org/eval/judge.py::
    _parse_verdict`. Tolerates ```fences, trailing prose, partial
    output. Conservative-fails to `decision=False` on any parse
    error.

    Required keys in the response:
      - decision: bool
      - confidence: float in [0, 1] (clamped if outside)
      - reasoning: str
      - rubric_signals: dict with exactly RUBRIC_CRITERIA keys, all
        bool values
    Missing or wrong-typed values trigger the conservative-fail path.
    """
    text = text.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[1] if "\n" in text else text[3:]
        if text.endswith("```"):
            text = text[:-3].rstrip()
    start = text.find("{")
    if start == -1:
        return _fail(
            f"unparseable classifier response (no JSON): {text[:200]!r}",
            prompt_version,
            model_id,
        )
    # Find the matching closing brace via depth counter (judge.py
    # precedent — handles nested objects + tolerates trailing prose).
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
        return _fail(
            f"unparseable classifier response (no closing brace): "
            f"{text[:200]!r}",
            prompt_version,
            model_id,
        )
    blob = text[start:end]
    try:
        data = json.loads(blob)
    except json.JSONDecodeError as e:
        return _fail(
            f"unparseable classifier response: {e!s}: {blob[:200]!r}",
            prompt_version,
            model_id,
        )
    decision = data.get("decision")
    if not isinstance(decision, bool):
        return _fail(
            f"missing/invalid decision in classifier response: {data!r}",
            prompt_version,
            model_id,
        )
    raw_signals = data.get("rubric_signals")
    if not isinstance(raw_signals, dict):
        return _fail(
            f"missing rubric_signals dict in classifier response: {data!r}",
            prompt_version,
            model_id,
        )
    rubric_signals: dict[str, bool] = {}
    for criterion in RUBRIC_CRITERIA:
        val = raw_signals.get(criterion)
        if not isinstance(val, bool):
            return _fail(
                f"missing/non-bool rubric signal {criterion!r} in "
                f"response: {raw_signals!r}",
                prompt_version,
                model_id,
            )
        rubric_signals[criterion] = val
    # v1.0 M2.1 (Compounding reviewer empirically-confirmed HIGH):
    # AND cross-check. The LLM produces decision + rubric_signals
    # independently and CAN disagree. The prompt + docstring
    # promise "decision iff all 5 signals True" but pre-M2.1 the
    # parser trusted the LLM's standalone decision. Empirically
    # confirmed: a crafted `{"decision": true, "rubric_signals":
    # {all five: false}}` flowed through. Now we enforce the
    # invariant at parse time — decision is True only if BOTH
    # the LLM says True AND every rubric signal is True.
    if decision and not all(rubric_signals.values()):
        decision = False
    confidence = data.get("confidence", 0.0)
    try:
        confidence = float(confidence)
    except (TypeError, ValueError):
        confidence = 0.0
    confidence = max(0.0, min(1.0, confidence))
    # v1.0 M2.1 (Compounding + Goodhart DOUBLE HIGH): sanitize the
    # reasoning field BEFORE storing. The LLM's own output can
    # contain `</repo-context>` + injection text (whether jailbroken
    # by the candidate or by accident); reasoning flows to refresh
    # PR body and into any future M5 LLM summarizer. The 1000-char
    # cap stays; sanitize runs first.
    raw_reasoning = str(data.get("reasoning", ""))[:1000]
    reasoning = sanitize_proposer_snapshot(raw_reasoning)
    return ClassificationResult(
        decision=decision,
        confidence=confidence,
        reasoning=reasoning,
        rubric_signals=rubric_signals,
        prompt_version=prompt_version,
        model_id=model_id,
    )


def _fail(
    reason: str, prompt_version: str, model_id: str = "unknown",
) -> ClassificationResult:
    """Construct a conservative-fail ClassificationResult. Decision=
    False (reject candidate), confidence=0.0, all rubric signals
    False, reason carries the parser diagnostic for refresh-PR
    audit. v1.0 M2.1: model_id propagates through too so the
    operator can see which model the FAILED call was made against."""
    return ClassificationResult(
        decision=False,
        confidence=0.0,
        reasoning=sanitize_proposer_snapshot(reason),
        rubric_signals=_empty_rubric(),
        prompt_version=prompt_version,
        model_id=model_id,
    )


def classify_candidate(
    candidate: RawCandidate,
    *,
    client: "LLMCaller | None" = None,
    prompt_version: str = LATEST,
    max_tokens: int = 800,
    temperature: float | None = 0.0,
) -> ClassificationResult:
    """Classify a single `RawCandidate`. Returns a
    `ClassificationResult` with the rubric verdict + provenance.

    `client` defaults to `AnthropicCaller(claude-haiku-4-5)` (cheap
    Haiku — the rubric is rule-shaped and doesn't need Sonnet/Opus).
    Tests should inject a fake `LLMCaller` returning canned JSON.

    `max_tokens` is generous (800) because the rubric_signals dict
    plus a sentence of reasoning + provenance is ~150-300 tokens;
    the buffer absorbs Haiku's occasional verbose justification.

    `temperature` defaults to 0.0 per v1.0 M2.1 (Anti-overfit
    reviewer "determinism unenforced" finding). Same candidate +
    same prompt + same model → identical verdict (modulo Anthropic-
    side non-determinism that ~0.0 minimizes). M5 calibration
    replay depends on this. Tests / experimental scripts can
    override (e.g. `temperature=0.7` for exploring rubric edge
    cases) but the production default is fixed.

    The candidate's text fields (`issue_title`, `issue_body`,
    `fixing_diff`) MUST already be sanitized via
    `liquid_org.security.sanitize_proposer_snapshot` — the v1.0 M1.1
    contract puts this responsibility on the SOURCES, not on this
    classifier. The fence-escaping is idempotent, so re-running it
    here would be free, but doing so would hide bugs where a
    non-source RawCandidate constructor bypasses the contract.
    """
    template = get_prompt(prompt_version)
    prompt = template.format(
        repo_full_name=candidate.repo_full_name,
        issue_title=candidate.issue_title,
        issue_body=candidate.issue_body,
        fixing_pr_url=candidate.fixing_pr_url or "(none provided)",
        failing_tests=(
            ", ".join(candidate.failing_tests)
            if candidate.failing_tests else "(none provided)"
        ),
        fixing_diff=candidate.fixing_diff or "(none provided)",
    )
    caller = client or _default_client()
    # v1.0 M2.1 (Rollback + Drift DOUBLE): capture model_id from the
    # caller so historical verdicts are partitionable by model.
    # `caller.model` is set on AnthropicCaller; CannedLLM fakes in
    # tests may not have it — fall back to "unknown".
    model_id = getattr(caller, "model", "unknown") or "unknown"
    # v1.0 M2.1 (Goodhart reviewer #5 HIGH): SwebenchLite candidates
    # are 100% pre-cutoff (2023-2024 vintage). The proposer LLM may
    # have memorized the canonical fix from its training corpus →
    # lift numbers contaminated by construction. Hard-fail at the
    # classifier so contaminated candidates NEVER reach M3+M4.
    # GitHubSearch candidates (filtered by LLM_TRAINING_CUTOFF_DATE
    # at M1) have contamination_risk=False and pass through normally.
    if candidate.contamination_risk:
        return _fail(
            f"contamination_risk=True for source {candidate.source_name!r} "
            f"(candidate pre-dates LLM training cutoff; lift numbers would "
            f"be invalid). Either upgrade LLM_TRAINING_CUTOFF_DATE past "
            f"this candidate's date OR run via significance.py stratified "
            f"on contamination_risk.",
            prompt_version,
            model_id,
        )
    try:
        kwargs = {"max_tokens": max_tokens}
        if temperature is not None:
            kwargs["temperature"] = temperature
        response = caller(prompt, **kwargs)
    except Exception as exc:  # noqa: BLE001
        # Conservative-fail: ANY API error rejects the candidate.
        # The M5 refresh CLI's circuit-breaker pattern (inheriting
        # the v0.9 M6 ConsecutiveInfraFailureError flow) will catch
        # sustained anthropic outages separately — at the classifier
        # level we just want to never accept a candidate we couldn't
        # actually classify.
        return _fail(
            f"classifier API call failed: {type(exc).__name__}: {exc}",
            prompt_version,
            model_id,
        )
    return _parse_classification(
        response, prompt_version=prompt_version, model_id=model_id,
    )


__all__ = [
    "ClassificationResult",
    "DEFAULT_CLASSIFIER_MODEL",
    "RUBRIC_CRITERIA",
    "classify_candidate",
]
