"""Paired-ablation harness — the EVIDENCE FACTORY (B).

This is the only producer of CAUSAL per-skill evidence in the integrations
layer. The ranker (B0) gates on a confidence-MASS threshold so that thin,
correlational signals never move ranking; this harness produces exactly the
high-confidence causal evidence that gate exists to admit.

The method is a paired ablation: for one task, run the agent WITH a skill
deliberately injected and WITHOUT it, score both with the same grader, and take
`paired_delta = score_with - score_without`. Because both runs share the task,
the delta isolates the skill's effect from task difficulty and other confounds —
this is what `record_observation`'s purely-observational path cannot do (hence
its 0.20 cap vs ablation's 0.80).

A NEGATIVE delta (the skill HURT) is VALID negative evidence: it lowers the
recorded outcome SCORE, never the confidence. The harness records one causal
ledger event per repeat via `SkillLedger.record_ablation_observation`.

QUARANTINE CONTRACT: this harness ONLY records causal evidence. It does NOT
prune, archive, or auto-select any skill. Causal evidence influencing ranking
through the existing mass gate IS the intended design — that is not
auto-selection.

`hermes_runner` and `grader` are INJECTABLE:
  - `hermes_runner(task, *, skill)` runs the agent on `task` with `skill`
    injected (or `skill=None` for the without-skill arm) and returns an opaque
    output. The real runner comes from a separate (F) task; tests pass a stub.
  - `grader(task, output) -> float` scores an output. Task-specific; tests pass
    a stub. NO real hermes calls happen here.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Protocol

from liquid_org.composition.signature import extract_signature
from liquid_org.integrations.skill_ledger import (
    SkillLedger,
    SkillOutcomeEvent,
    canonical_task_key,
)


class HermesRunner(Protocol):
    """Injectable agent runner.

    Called once per arm per repeat. `skill` is the skill name to inject for the
    WITH arm, or `None` for the WITHOUT arm. Returns an opaque output the grader
    understands. The real implementation comes from the F task; tests stub it.
    """

    def __call__(self, task: object, *, skill: str | None) -> object: ...


# `grader(task, output) -> float`. Task-specific; injected. Higher is better.
Grader = Callable[[object, object], float]


@dataclass(frozen=True)
class AblationResult:
    """The outcome of a paired-ablation run for one (task, skill).

    - skill:          the ablated skill name.
    - task_signature: the CANONICAL task key (string) the events were stored
                      under — what a scoped `ledger.query(skill, task_signature)`
                      must pass to match these events.
    - repeats:        number of paired runs performed.
    - paired_deltas:  per-repeat `score_with - score_without`.
    - s_with:         per-repeat grader scores for the WITH-skill arm.
    - s_without:      per-repeat grader scores for the WITHOUT-skill arm.
    - mean_delta:     arithmetic mean of `paired_deltas` (0.0 when repeats==0).
    - events:         the causal ledger events recorded (one per repeat).
    """

    skill: str
    task_signature: str
    repeats: int
    paired_deltas: list[float]
    s_with: list[float]
    s_without: list[float]
    mean_delta: float
    events: list[SkillOutcomeEvent]


def run_paired_ablation(
    task: object,
    skill_name: str,
    *,
    hermes_runner: HermesRunner,
    grader: Grader,
    ledger: SkillLedger,
    signature_fn: Callable[[object], object] = extract_signature,
    repeats: int = 1,
    source: str = "ablation",
) -> AblationResult:
    """Run a paired ablation for `skill_name` on `task`, recording causal events.

    For each of `repeats` repeats:
      - `out_with    = hermes_runner(task, skill=skill_name)`
      - `out_without = hermes_runner(task, skill=None)`
      - `s_with    = grader(task, out_with)`
      - `s_without = grader(task, out_without)`
      - `paired_delta = s_with - s_without`
    then records ONE causal ledger event via `record_ablation_observation`
    (source `ablation-v1`, usage `used_in_trace`, num_loaded_skills=1,
    residual_z=delta → confidence up to the 0.80 ablation cap). A negative delta
    lowers the recorded score, not the confidence.

    `signature_fn` maps the task to a task signature (default `extract_signature`);
    tests pass a stub to avoid any LLM/hermes call. The signature is canonicalized
    once and reused for every event so all repeats are scoped to the same key.

    `source` selects the confidence cap (default "ablation" → 0.80); it is the
    `attribution_confidence` source key, distinct from the row's stored
    `outcome_source` (always `ablation-v1`).

    Returns an `AblationResult`. Does NOT prune, archive, or auto-select.
    """
    if repeats < 1:
        raise ValueError(f"repeats must be >= 1, got {repeats}")

    task_sig = signature_fn(task)
    task_key = canonical_task_key(task_sig)

    paired_deltas: list[float] = []
    s_with_list: list[float] = []
    s_without_list: list[float] = []
    events: list[SkillOutcomeEvent] = []

    for _ in range(repeats):
        out_with = hermes_runner(task, skill=skill_name)
        out_without = hermes_runner(task, skill=None)
        s_with = float(grader(task, out_with))
        s_without = float(grader(task, out_without))
        paired_delta = s_with - s_without

        event = ledger.record_ablation_observation(
            skill=skill_name,
            task_signature=task_sig,
            paired_delta=paired_delta,
            num_loaded_skills=1,
            source=source,
        )

        s_with_list.append(s_with)
        s_without_list.append(s_without)
        paired_deltas.append(paired_delta)
        events.append(event)

    mean_delta = sum(paired_deltas) / len(paired_deltas) if paired_deltas else 0.0

    return AblationResult(
        skill=skill_name,
        task_signature=task_key,
        repeats=repeats,
        paired_deltas=paired_deltas,
        s_with=s_with_list,
        s_without=s_without_list,
        mean_delta=mean_delta,
        events=events,
    )
