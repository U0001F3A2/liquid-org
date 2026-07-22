"""v1.2-m1.3 — Independence-eval signal (i): judge-stack pass-through.

The anti-overfit reviewer's Sev-1 finding was that nothing v1.2
extracts has been run through an independent grader. The v1.0
judge stack (`liquid_org/eval/judge.py::judge_diff`) is the closest
thing to a Claude-independent signal we have today — it's still an
LLM, but it scores OUTCOMES (does this diff actually solve the
task?) the extractor cannot fake.

This module wires:
  1. an `ExtractionResult` → a compiled runnable graph (via
     `compile_org`),
  2. the graph's invocation against a real LLM (or a stub for the
     dry-run path), producing a diff or output text,
  3. the output passed through `judge_diff` for a `JudgeVerdict`.

The harness supports a DRY_RUN mode that exercises every wire
WITHOUT spending real API credit — useful for CI + for the user to
verify the harness end-to-end before authorizing actual eval spend.

Why kept separate from `ablation.py`: pure-Python ablation
extractor selection is cheap and fast (CI-friendly). LLM-backed
judge runs are slow + cost-bearing and gated behind explicit
caller opt-in. Don't conflate the two.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable

from liquid_org.composition.extractor import ExtractionResult
from liquid_org.composition.llm import LLMCaller
from liquid_org.eval.judge import JudgeVerdict, judge_diff
from liquid_org.runtime.compiler import compile_org, make_initial_state_for


@dataclass(frozen=True, kw_only=True)
class JudgedRun:
    """One end-to-end execution of an extracted team under the judge.

    `verdict.decision` is the boolean the bandit treats as success
    (precedent: v0.8 judge gate). `verdict.confidence` is logged
    but not used as a gating signal — conservative-fail discipline
    means a low-confidence True is still a True.

    `wall_time_s` is the full duration including the LLM invocation
    inside `compile_org(...).invoke(...)` PLUS the judge call. Lets
    callers cost-attribute extractor variants.
    """

    task_id: str
    task_description: str
    extraction: ExtractionResult
    output_text: str  # the last talent's response (or '' if nothing ran)
    verdict: JudgeVerdict
    wall_time_s: float


def judge_extraction(
    *,
    task_id: str,
    task_description: str,
    extraction: ExtractionResult,
    caller_factory: Callable[[str], LLMCaller],
    judge_client: LLMCaller | None = None,
    dry_run: bool = False,
) -> JudgedRun:
    """Run one (task, extraction) through compile + invoke + judge.

    `caller_factory(talent_id)` returns the `LLMCaller` to use for
    each talent — tests inject stubs; production passes
    `lambda tid: AnthropicCaller(model=members[tid]["model_preference"])`.

    `dry_run=True` short-circuits the LLM call: every talent's
    output becomes a fixed placeholder, the judge is fed a dummy
    diff, and the returned `JudgeVerdict` always has
    `decision=False, reason='dry-run; no LLM was called'`. Use this
    in CI and to smoke-test the harness wiring without spending
    money. Conservative-fail discipline: a dry_run never returns
    `decision=True`, so the bandit cannot accidentally accumulate
    posteriors on dry-run rows.
    """
    if dry_run:
        callers = {
            talent["id"]: _stub_caller
            for talent in extraction.members.values()
        }
    else:
        callers = {
            talent["id"]: caller_factory(talent["id"])
            for talent in extraction.members.values()
        }

    t0 = time.monotonic()
    graph = compile_org(extraction.topology, extraction.members, callers)
    initial_state = make_initial_state_for(
        extraction.topology, task_description
    )

    if dry_run:
        # Don't invoke — we'd just call stubs that return "stub".
        # Skip straight to a fixed-fail verdict so callers can see the
        # harness ran without producing a falsely-positive judgment.
        elapsed = time.monotonic() - t0
        return JudgedRun(
            task_id=task_id,
            task_description=task_description,
            extraction=extraction,
            output_text="(dry-run; no LLM invocation)",
            verdict=JudgeVerdict(
                decision=False,
                confidence=0.0,
                reason="dry-run; no LLM was called",
            ),
            wall_time_s=elapsed,
        )

    final_state = graph.invoke(initial_state)
    messages = final_state.get("messages") or []
    output_text = messages[-1]["content"] if messages else ""

    verdict = judge_diff(
        diff=output_text,
        task_description=task_description,
        client=judge_client,
    )
    elapsed = time.monotonic() - t0
    return JudgedRun(
        task_id=task_id,
        task_description=task_description,
        extraction=extraction,
        output_text=output_text,
        verdict=verdict,
        wall_time_s=elapsed,
    )


def _stub_caller(prompt: str, **kwargs) -> str:
    del prompt, kwargs
    return "stub"


__all__ = ["JudgedRun", "judge_extraction"]
