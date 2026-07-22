"""Dogfood harness: one task, end-to-end.

Wires the v0.1 loop:
    compose_and_run -> extract proposer's diff -> git apply -> grade -> record

This is the function the W4 dogfood script will loop over for N=5 trials
per (task, retrieval_mode) cell. For now it runs one task at a time.

Design notes:
  - Talents are LLM-only narrators in v0.1. The runner/auditor talents don't
    actually execute pytest/ruff — they produce reports as if they did. The
    *external* grader (`liquid_org.eval.grader`) is what produces ground-truth
    pass/fail signal. Real tool-use wiring is W3+ work.
  - The proposer is the only talent whose output is *acted on* (its diff is
    applied). Other talents' outputs become signal for grading via their
    presence in `state.artifacts` and for downstream prompt context, but
    we don't yet feed their narratives back to a grader.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path
from random import Random

from sqlalchemy.engine import Engine

from liquid_org.composition.llm import LLMCaller
from liquid_org.eval.grader import grade_refactor
from liquid_org.eval.judge import JudgeVerdict, judge_diff
from liquid_org.feedback.auto_evolve import (
    load_topology_for_graph,
    reflect_and_buffer,
)
from liquid_org.feedback.recorder import record_outcome_for_graph
from liquid_org.feedback.recorder.axes import grader_result_to_axes
from liquid_org.orchestrator import LLMFactory, _passed_all_axes, compose_and_run
from liquid_org.runtime.patch_apply import apply_diff, extract_diff
from liquid_org.store.artifacts import write_grader_artifact, write_patch_artifact

PROPOSER_TALENT_ID = "t-refactor-proposer"


@dataclass(frozen=True)
class DogfoodTask:
    """One refactor task in the dogfood set.

    v0.8.1 (symmetric-grader) — `coverage_expected` mirrors the same
    field on `SelfModTask` so both grader paths report the same
    coverage-policy metadata. The external-task fixtures
    (error-msg-preservation, csv-quote-handling, dict-key-ordering,
    etc.) all bootstrap a tmp repo with a `test_*.py` file that
    imports the target — they are `"covered"` by construction. Hand-
    written tasks that bootstrap a repo WITHOUT tests, or that target
    files outside the test-suite's import graph, should set
    `coverage_expected="uncovered"` so the recorded coverage axis is
    interpreted as "no signal" rather than as a dead-code refactor.

    Unlike `SelfModTask`, the dogfood path does NOT use this field as
    a refuse-gate — external tasks are MEASURED, never auto-merged.
    The field is recorded onto the DogfoodResult for diagnostic
    comparison against the self-mod stream (see anti-overfit-diverse-
    tasks memory: asymmetric grading violates the diversity invariant
    — if self-mod is graded by more axes than external tasks, the
    system can look better on self-mod while being quietly worse on
    external tasks).
    """

    key: str  # short identifier for tables (e.g. "spaces", "rename")
    description: str
    # Repo factory: given a Path, populate it with the starting files + git init.
    bootstrap: Callable[[Path], None]
    # v0.8.1: "covered" | "uncovered". External fixtures default to
    # "covered" because their bootstrap writes a test file that
    # imports the target — coverage instrumentation can actually
    # measure something. Tasks that don't fit that shape should
    # override at construction time.
    coverage_expected: str = "covered"


@dataclass
class DogfoodResult:
    graph_id: str
    signature: dict
    proposer_emitted_diff: bool
    apply_ok: bool
    apply_message: str
    ruff_ok: bool
    pytest_ok: bool
    ast_validation: dict
    normalized: dict[str, float]
    state_messages: list[dict] = field(default_factory=list)
    retrieval_enabled: bool = True
    topology_used: str | None = None
    parent_graph_id: str | None = None
    # v0.8.1 (symmetric-grader). Mirror the self-mod grader axes onto
    # the external-task path so both streams are MEASURED on the same
    # dimensions. None means "no signal" — the diff didn't apply, the
    # repo had no tests to instrument, the coverage subprocess failed,
    # or the diff had no executable added Python lines. The external-
    # task path treats coverage as DIAGNOSTIC, never as a refuse-gate
    # (unlike `self_mod.py::run_self_mod_attempt`).
    coverage_changed_lines: float | None = None
    # v0.8.1: populated when `judge_enabled=True` AND the diff applied
    # cleanly. Records the LLM-as-judge verdict for diagnostic-only
    # comparison across streams; never participates in any composite,
    # never blocks the dogfood from continuing. Default-off because
    # the judge is paid per-call (~$0.005/trial against Haiku) and
    # the signal is diagnostic only — flip `judge_enabled=True` on
    # the specific dogfood you want to grade comprehensively.
    judge_verdict: JudgeVerdict | None = None
    # CEILING-ESCAPE: the RAW continuous axes from
    # `grader_result_to_axes(..., task_class="code_refactor")`.
    # `composite_fine_grained` blends the partial-credit ruff/pytest
    # fractions with the AST axis; `pytest_fraction` is passed/total
    # (so a 3/5 pytest pass reads 0.6 here while the frozen binary
    # `pytest_ok` reads False). These are DIAGNOSTIC ONLY — they are
    # NOT z-scored, never feed selection/Thompson, and never touch the
    # frozen v0.1 `composite`. They exist purely to make retrieval lift
    # MEASURABLE when the binary composite is pinned at the 1.00 ceiling
    # on easy tasks (ON and OFF both pass → binary lift = +0.000, but a
    # 4/5-vs-3/5 difference is visible in the fine-grained axis). RAW,
    # not the z-scored `normalized` dict. None when no signal.
    composite_fine_grained: float | None = None
    pytest_fraction: float | None = None
    # COST-AXIS (2026-06-12 improvement sweep): LLM spend for THIS run's
    # compose_and_run (signature + matcher + composition + org execution;
    # NOT the judge — that's eval-side spend). Measured as the delta of
    # the process-global UsageTracker around the call, which every live
    # transport feeds (AnthropicCaller, AgentSdkCaller).
    # Fake callers in tests never record usage, so these read 0 there.
    # DIAGNOSTIC ONLY — never z-scored, never feeds selection/Thompson,
    # never touches any composite. They exist because retrieval's
    # cheapest real win is "same quality, fewer tokens" (SCALE,
    # arXiv:2601.11147): ON skipping composition LLM calls is invisible
    # to every quality axis but shows up here. Delta-correct under the
    # sequential harness only; parallel dispatch needs per-worker
    # trackers (see runtime/safety.py module docstring).
    llm_input_tokens: int | None = None
    llm_output_tokens: int | None = None
    llm_usd: float | None = None


def _snapshot_python_files(
    repo_path: Path, *, exclude_dirs: Iterable[str] = (".git", ".venv", "__pycache__")
) -> dict[str, str]:
    excluded = set(exclude_dirs)
    snapshots: dict[str, str] = {}
    for p in repo_path.rglob("*.py"):
        if any(part in excluded for part in p.parts):
            continue
        rel = str(p.relative_to(repo_path))
        snapshots[rel] = p.read_text()
    return snapshots


def _enrich_task_with_repo_context(
    task_description: str, snapshots: dict[str, str]
) -> str:
    """Embed the repo's Python files into the task description so talents
    actually see the code they're supposed to refactor.

    Without this, talents (which have no tool access in v0.1) emit responses
    like "please share the file content." Real tool-use is W3+ work; for v0.1
    we inline the files. Acceptable for small repos; tokens grow linearly
    with repo size so this won't scale past a few hundred lines.
    """
    if not snapshots:
        return task_description
    files_section = "\n\n".join(
        f"--- FILE: {path} ---\n{content.rstrip()}"
        for path, content in sorted(snapshots.items())
    )
    return (
        f"{task_description}\n\n"
        f"REPOSITORY CONTENTS (read-only context for your work):\n"
        f"{files_section}"
    )


def _repo_has_tests(repo_path: Path) -> bool:
    """Return True iff `repo_path` contains at least one `test_*.py` file.

    Used by `run_one_dogfood_task` to decide whether the coverage axis
    can carry signal: with no tests present, `compute_coverage_changed_lines`
    would always return None (instrumentation runs against an empty
    test set), so it's cheaper to skip the subprocess entirely. The
    check is one rglob and short-circuits on the first hit.
    """
    for _ in repo_path.rglob("test_*.py"):
        return True
    return False


def run_one_dogfood_task(
    task_description: str,
    repo_path: Path,
    *,
    engine: Engine,
    task_class: str = "code_refactor",
    llm_factory: LLMFactory | None = None,
    signature_client: LLMCaller | None = None,
    matcher_client: LLMCaller | None = None,
    signature_cache: "object | None" = None,
    retrieval_enabled: bool = True,
    random_baseline: bool = False,
    random_seed: int | None = None,
    trial_metadata: dict | None = None,
    candidate_graph_ids: frozenset[str] | None = None,
    warmup_corpus_id: str | None = None,
    judge_client: LLMCaller | None = None,
    judge_enabled: bool = False,
) -> DogfoodResult:
    """Run one full dogfood iteration. Idempotent w.r.t. inputs.

    `retrieval_enabled` toggles axis-2 matched-graph reuse. The dogfood
    harness uses both modes (ON/OFF) to test the PRD's primary metric.

    v0.8.1 (symmetric-grader): the external-task path now records the
    SAME grader axes as `self_mod.py::run_self_mod_attempt` —
    coverage-of-changed-lines (always, when the diff applied and the
    tmp repo has tests) and the LLM-as-judge verdict (when
    `judge_enabled=True` AND the diff applied). Both axes are
    DIAGNOSTIC for external tasks; neither blocks the dogfood from
    continuing. `judge_enabled` defaults to False so typical dogfood
    runs don't blow the per-trial API budget on diagnostic-only
    signal — flip it on for the specific dogfood you want to grade
    comprehensively (~$0.005/trial against Haiku).

    Why symmetry matters: see the `anti-overfit-diverse-tasks` memory.
    If the self-mod path is graded by more axes than external tasks,
    the system can look better on self-mod while being quietly worse
    on external tasks; the anti-overfit invariant requires both
    streams be measured on the same dimensions.
    """
    before_snapshots = _snapshot_python_files(repo_path)
    talent_task = _enrich_task_with_repo_context(task_description, before_snapshots)

    # COST-AXIS: snapshot the process-global usage tracker around
    # compose_and_run so the run's LLM spend (composition + execution,
    # not judging) is attributable to this graph. See the
    # DogfoodResult field docs for scope/limitations.
    from liquid_org.runtime.safety import global_tracker

    _in0, _out0, _usd0 = global_tracker().totals()

    graph_id, state, signature = compose_and_run(
        talent_task,
        engine=engine,
        llm_factory=llm_factory,
        signature_client=signature_client,
        matcher_client=matcher_client,
        signature_cache=signature_cache,
        retrieval_enabled=retrieval_enabled,
        random_baseline=random_baseline,
        random_seed=random_seed,
        trial_metadata=trial_metadata,
        candidate_graph_ids=candidate_graph_ids,
        warmup_corpus_id=warmup_corpus_id,
    )

    _in1, _out1, _usd1 = global_tracker().totals()
    llm_input_tokens = _in1 - _in0
    llm_output_tokens = _out1 - _out0
    llm_usd = round(_usd1 - _usd0, 6)

    # Random baselines intentionally assign talents without role matching, so
    # the proposer talent ID is not stable. The graph slot label is stable.
    proposer_output = next(
        (
            message.get("content", "")
            for message in reversed(state.get("messages", []))
            if message.get("node_label") == "proposer"
        ),
        "",
    )
    diff = extract_diff(proposer_output)
    if diff is None:
        apply_ok = False
        apply_msg = "proposer emitted no detectable diff"
    else:
        apply_ok, apply_msg = apply_diff(diff, repo_path)
    write_patch_artifact(
        graph_id, diff=diff, apply_ok=apply_ok, apply_message=apply_msg
    )

    after_snapshots = _snapshot_python_files(repo_path)

    # v0.8.1 (symmetric-grader): only ask `grade_refactor` to invoke
    # the coverage subprocess when (a) we actually have a diff AND
    # (b) the tmp repo has at least one test file. Without a test
    # file, `compute_coverage_changed_lines` would always return None
    # (no executed lines on an empty test set); short-circuiting here
    # saves ~1s of subprocess time per trial. When both are present,
    # this is the same coverage call `self_mod.py` makes; the value
    # lands on `grader_result.coverage_changed_lines` (and on
    # `DogfoodResult.coverage_changed_lines` below for diagnostics).
    has_tests = _repo_has_tests(repo_path)
    diff_for_grader = diff if (diff is not None and has_tests) else None

    grader_result = grade_refactor(
        repo_path,
        before_snapshots=before_snapshots,
        after_snapshots=after_snapshots,
        # v0.8: pass the proposer's diff so the grader can extract
        # diagnostic shape stats (added/removed lines, files touched)
        # and (v0.8.1) the coverage-of-changed-lines axis. `diff` is
        # None when the proposer emitted nothing parseable; we ALSO
        # pass None when the repo has no tests so coverage is skipped.
        proposer_diff=diff_for_grader,
    )

    # v0.8.1 (symmetric-grader): when the diff applied cleanly AND the
    # caller asked for the judge, run the same single-axis LLM-as-judge
    # the self-mod path uses. The verdict is recorded onto
    # `grader_result.judge_verdict` BEFORE the recorder fires so the
    # recorder surfaces it into `raw_outcome.judge_verdict` for audit
    # — same persistence path self_mod.py takes. Unlike self_mod.py,
    # this verdict is DIAGNOSTIC for external tasks: it never blocks
    # anything (external tasks are measured, not auto-merged). Default-
    # off keeps the per-trial API budget at zero; flipped on for the
    # specific dogfood the caller wants to grade comprehensively.
    judge_verdict: JudgeVerdict | None = None
    if judge_enabled and apply_ok and diff is not None:
        judge_verdict = judge_diff(
            diff, task_description, client=judge_client
        )
        grader_result.judge_verdict = judge_verdict.to_dict()

    # CEILING-ESCAPE: compute the RAW continuous axes straight off the
    # GraderResult. `grader_result_to_axes` is the same helper the recorder
    # uses, but here we read its RAW output (NOT the z-scored `normalized`
    # dict returned by `record_outcome_for_graph` below). We only surface
    # `composite_fine_grained` (partial-credit composite) and `pytest_fraction`
    # (passed/total) onto the DogfoodResult for diagnostics — they make
    # retrieval lift measurable when the frozen BINARY composite is pinned at
    # the 1.00 ceiling. These values NEVER feed selection/Thompson and NEVER
    # alter the frozen v0.1 `composite`.
    raw_axes = grader_result_to_axes(grader_result, task_class=task_class)
    composite_fine_grained = raw_axes.get("composite_fine_grained")
    pytest_fraction = raw_axes.get("pytest_fraction")

    write_grader_artifact(
        graph_id,
        ruff_ok=grader_result.ruff_ok,
        pytest_ok=grader_result.pytest_ok,
        ast_validation=grader_result.ast_validation,
        raw=grader_result.raw,
    )

    # If apply failed, the grader graded the UNCHANGED baseline — its 'pass'
    # verdict reflects that baseline, not refactor success. Pass
    # change_applied=False to the recorder so all axes get zeroed, preventing
    # the matcher from rewarding do-nothing orgs.
    normalized = record_outcome_for_graph(
        graph_id,
        grader_result,
        task_class=task_class,
        engine=engine,
        change_applied=apply_ok,
        no_op_reason=apply_msg if not apply_ok else None,
        # COST-AXIS: persist the run's LLM spend into the raw_outcome
        # blob via the v0.9 M5-A metadata seam — NOT as a z-scored
        # axis, so the frozen axes/composites and the change_applied
        # zeroing rule (reward-shaped) are untouched: spend is real
        # even on a no-op run, and metadata survives the zeroing.
        extra_metadata={
            "llm_usage": {
                "input_tokens": llm_input_tokens,
                "output_tokens": llm_output_tokens,
                "usd": llm_usd,
            }
        },
    )

    # v1.3-m6.2: reflector hook. See trial_runner.py for the rationale;
    # same conservative-fail wiring here. No-op when
    # LIQUID_V1_3_M6_2_AUTOEVOLVE_ENABLED is unset.
    _reflect_topology = load_topology_for_graph(engine, graph_id)
    if _reflect_topology is not None:
        # Toy-task outcome decision: both the lint and the test gates
        # passed = a real pass. Mirrors the v0.1 composite definition.
        _outcome_pass = bool(grader_result.ruff_ok and grader_result.pytest_ok)
        reflect_and_buffer(
            engine,
            run_id=None,  # dogfood trials don't currently carry run_id
            source_graph_id=graph_id,
            task_description=talent_task,
            topology=_reflect_topology,
            trace_messages=list(state.get("messages", [])),
            outcome_decision=_outcome_pass,
        )

    # Snapshot which topology / lineage was actually used (introspect the
    # persisted graph rather than threading return values through every layer).
    with engine.connect() as conn:
        import sqlalchemy as sa

        from liquid_org.orgs.schema import org_graphs

        row = conn.execute(
            sa.select(org_graphs.c.runtime_config, org_graphs.c.parent_graph_id).where(
                org_graphs.c.id == graph_id
            )
        ).one()

    return DogfoodResult(
        graph_id=graph_id,
        signature=dict(signature),
        proposer_emitted_diff=diff is not None,
        apply_ok=apply_ok,
        apply_message=apply_msg,
        ruff_ok=grader_result.ruff_ok,
        pytest_ok=grader_result.pytest_ok,
        ast_validation=grader_result.ast_validation,
        normalized=normalized,
        state_messages=state["messages"],
        retrieval_enabled=retrieval_enabled,
        topology_used=(row.runtime_config or {}).get("topology"),
        parent_graph_id=row.parent_graph_id,
        # v0.8.1: surface the grader-axis fields onto the
        # DogfoodResult so the multi-trial harness and callers can
        # see WHY the dogfood scored what it did across the same axes
        # the self-mod path uses.
        coverage_changed_lines=grader_result.coverage_changed_lines,
        judge_verdict=judge_verdict,
        # CEILING-ESCAPE: raw continuous axes (diagnostic only).
        composite_fine_grained=composite_fine_grained,
        pytest_fraction=pytest_fraction,
        # COST-AXIS: this run's LLM spend (diagnostic only).
        llm_input_tokens=llm_input_tokens,
        llm_output_tokens=llm_output_tokens,
        llm_usd=llm_usd,
    )


# ---------------------------------------------------------------------------
# Multi-trial harness
# ---------------------------------------------------------------------------


@dataclass
class TrialRecord:
    task_key: str
    mode: str  # "on" or "off"
    trial_index: int
    duration_s: float
    graph_id: str
    topology_used: str | None
    apply_ok: bool
    proposer_emitted_diff: bool
    raw_composite: float
    normalized_composite: float
    parent_graph_id: str | None
    apply_message: str
    # v0.6.1: when a trial crashes due to an infrastructure-level LLM failure
    # (expired auth token, network outage, exhausted rate-limit fallback, 5xx
    # server error), this is a short tag like "auth" / "network" / "rate-limit"
    # / "server" / "other". `None` means the trial ran to completion (whether
    # the proposer emitted a diff or not is orthogonal). Surfaced in the
    # per-row table and the cell summary so silent infra failures stop looking
    # like legitimate zero-composite outcomes.
    error_class: str | None = None
    # CEILING-ESCAPE: the RAW continuous `composite_fine_grained` axis
    # (partial credit) carried straight off the DogfoodResult. DIAGNOSTIC
    # ONLY — never z-scored, never feeds selection. It is the metric that
    # can show sub-binary retrieval lift when the frozen binary
    # `raw_composite` is pinned at the 1.00 ceiling on easy tasks. None
    # for crashed cells or when the grader produced no fine-grained signal.
    composite_fine_grained: float | None = None
    # CEILING-ESCAPE: the FULL, untruncated exception text for a crashed
    # cell, captured as `f"{type(exc).__name__}: {str(exc)[:120]}"`. The
    # `error_class` column above is a short bucketed tag (width-limited in
    # the table); this field preserves the REAL failure (e.g. a 429 /
    # RuntimeError message) so the table no longer flattens every crash to
    # an uninformative "other". None for cells that ran to completion.
    error_detail: str | None = None
    # COST-AXIS: this trial's LLM spend (input+output tokens, and USD)
    # carried off the DogfoodResult. DIAGNOSTIC only — the cost-lift
    # report reads it; selection never does. None for crashed cells.
    # 0 under fake callers (they don't feed the usage tracker).
    llm_total_tokens: int | None = None
    llm_usd: float | None = None
    # Reproducibility protocol. Defaults preserve compatibility for callers
    # that construct diagnostic rows outside the live harness.
    master_seed: int | None = None
    trial_seed: int | None = None
    execution_index: int | None = None
    warmup_corpus_id: str | None = None


@dataclass(frozen=True)
class TrialPlan:
    """One reproducible cell in the paired retrieval experiment."""

    task: DogfoodTask
    mode: str
    trial_index: int
    trial_seed: int
    execution_index: int


def build_trial_plan(
    tasks: list[DogfoodTask], *, trials_per_cell: int, master_seed: int
) -> list[TrialPlan]:
    """Build shuffled blocks whose ON/OFF cells remain adjacent.

    The master seed determines block order, arm order within each block, and
    each cell's independent 63-bit seed. The schedule can therefore be
    persisted and replayed without depending on module-global RNG state.
    """
    if trials_per_cell <= 0:
        raise ValueError("trials_per_cell must be positive")
    keys = [task.key for task in tasks]
    if len(keys) != len(set(keys)):
        raise ValueError("dogfood task keys must be unique")

    rng = Random(master_seed)
    blocks = [
        (task, trial_index)
        for task in tasks
        for trial_index in range(trials_per_cell)
    ]
    rng.shuffle(blocks)

    plan: list[TrialPlan] = []
    for task, trial_index in blocks:
        modes = ["on", "off"]
        rng.shuffle(modes)
        for mode in modes:
            plan.append(
                TrialPlan(
                    task=task,
                    mode=mode,
                    trial_index=trial_index,
                    trial_seed=rng.randrange(1 << 63),
                    execution_index=len(plan),
                )
            )
    return plan


def _freeze_warmup_candidate_ids(
    engine: Engine, *, warmup_corpus_id: str
) -> frozenset[str]:
    """Return the exact graded graph allowlist for one named warmup corpus."""
    if not warmup_corpus_id or not warmup_corpus_id.strip():
        raise ValueError("retrieval experiment requires an explicit warmup_corpus_id")

    import sqlalchemy as sa

    from liquid_org.orgs.schema import org_graphs

    with engine.connect() as conn:
        rows = conn.execute(sa.select(org_graphs)).all()

    admitted: set[str] = set()
    for row in rows:
        composition = (row.runtime_config or {}).get("composition") or {}
        if composition.get("corpus") != {
            "role": "warmup",
            "id": warmup_corpus_id,
        }:
            continue
        # The frozen experiment corpus must use the same historical-parent
        # quality gate as live retrieval.  Otherwise provenance metadata can
        # claim more eligible candidates than the retrieval cascade admits.
        if not _passed_all_axes(row):
            continue
        score = (row.outcome_metrics_normalized or {}).get("composite")
        if (
            isinstance(score, (int, float))
            and not isinstance(score, bool)
            and math.isfinite(score)
        ):
            admitted.add(row.id)
    return frozenset(admitted)


# v0.6.1: classification of infrastructure-level LLM exceptions. The point is
# to distinguish "the LLM never got a real chance to answer" from "the LLM
# answered and the proposer chose not to emit a diff" — those two outcomes
# look identical at the trial-record level (raw=0, apply=✗) but mean very
# different things. Returns the tag, or None for any non-infra exception
# (which is recorded as "other" so it's still visibly flagged).
def _classify_infra_error(exc: BaseException) -> str | None:
    try:
        import anthropic
    except ImportError:  # pragma: no cover — anthropic is a runtime dep
        return None
    if isinstance(exc, anthropic.AuthenticationError):
        return "auth"
    if isinstance(exc, anthropic.PermissionDeniedError):
        return "auth"
    if isinstance(exc, anthropic.RateLimitError):
        # Only reaches here when ModelFallbackCaller's whole chain was
        # exhausted (every fallback model 429'd). At that point it IS infra.
        return "rate-limit"
    if isinstance(exc, anthropic.APIConnectionError):
        return "network"
    if isinstance(exc, anthropic.APITimeoutError):
        return "network"
    if isinstance(exc, anthropic.InternalServerError):
        return "server"
    if isinstance(exc, anthropic.APIStatusError):
        # Generic 4xx/5xx that didn't match a more specific subclass above.
        status = getattr(exc, "status_code", None)
        if isinstance(status, int) and 500 <= status < 600:
            return "server"
        if isinstance(status, int) and status in (401, 403):
            return "auth"
        if isinstance(status, int) and status == 429:
            return "rate-limit"
    return None


class ConsecutiveInfraFailureError(RuntimeError):
    """Raised by run_multi_trial when N consecutive trials hit infra errors.

    Differs from a single transient failure (which might be a flaky 429 we'd
    want to skip past) — this is the harness's circuit-breaker for a
    systematic failure (expired credentials, sustained outage). The first
    such error doesn't trip it; only `max_consecutive_infra_errors` in a row.
    Carries the exception class name + count + last error message so the
    caller can show one loud, actionable line instead of N silent zeros.
    """

    def __init__(self, *, error_class: str, count: int, last_message: str) -> None:
        self.error_class = error_class
        self.count = count
        self.last_message = last_message
        super().__init__(
            f"aborting dogfood: {count} consecutive infrastructure errors "
            f"(class={error_class}). last: {last_message}"
        )


def run_multi_trial(
    tasks: list[DogfoodTask],
    *,
    engine: Engine,
    repos_dir: Path,
    trials_per_cell: int = 2,
    llm_factory: LLMFactory | None = None,
    signature_client: LLMCaller | None = None,
    matcher_client: LLMCaller | None = None,
    signature_cache: "object | None" = None,
    judge_client: LLMCaller | None = None,
    judge_enabled: bool = False,
    task_class: str = "code_refactor",
    progress: Callable[[str], None] | None = None,
    max_consecutive_infra_errors: int = 3,
    backoff_after: int = 3,
    backoff_base_s: float = 5.0,
    backoff_cap_s: float = 60.0,
    sleep: Callable[[float], None] = time.sleep,
    master_seed: int = 0,
    require_historical_candidates: bool = True,
    warmup_corpus_id: str | None = None,
) -> list[TrialRecord]:
    """Run a seeded schedule of adjacent ON/OFF trial pairs.

    Each trial gets a fresh tmp repo via `task.bootstrap()`. Retrieval is
    frozen before the first LLM call to finite-scored graphs explicitly
    marked as members of `warmup_corpus_id`; experiment outputs can never
    leak into later treatment cells. Set `require_historical_candidates=False`
    only for isolated harness tests that are not measuring retrieval lift.

    Returns a flat list of `TrialRecord`s (rows). Use any pandas/SQL flow
    to aggregate; the harness itself produces no statistics.

    v0.6.1 safety net: when ``max_consecutive_infra_errors`` trials in a row
    fail with an infrastructure-level LLM error (auth, network, rate-limit
    exhausted, 5xx), the run aborts with ``ConsecutiveInfraFailureError``.
    Default 3 — a single flaky 429 still gets retried (it might be transient),
    but a systematic failure (expired token) kills the run before it wastes
    30+ minutes of wall clock recording aggregate-zero composites. Set to
    a large number to disable.

    THROUGHPUT / rate-aware backoff: a fast-fail spin (we observed 84% of
    cells dying in ~1.5s) burns a whole night hammering a saturated endpoint.
    After ``backoff_after`` CONSECUTIVE cell errors (infra OR application), the
    loop ``sleep``s a capped exponential backoff (``backoff_base_s`` *
    2**(n - backoff_after), e.g. 5, 10, 20s, capped at ``backoff_cap_s``)
    BEFORE the next cell, and resets the counter on the first success. The
    backoff and the abort circuit-breaker are orthogonal: the breaker counts
    INFRA-only errors and aborts the whole run; the backoff slows the loop on
    ANY consecutive errors so we stop spinning. ``sleep`` is injectable so
    tests run instantly (pass a recording stub).

    OAuth single-stream cap: the ``--agent-sdk`` / OAuth (sk-ant-oat...)
    transport is rate-limited to a single concurrent stream, so a parallel
    burst of cells trips 429s — that's the failure mode this backoff absorbs.
    To AVOID the cap entirely, use the ``api`` transport (set
    ANTHROPIC_API_KEY=sk-ant-api...), which is not single-stream-capped.
    """
    import sqlalchemy as sa

    from liquid_org.orgs.schema import org_graphs

    plan = build_trial_plan(
        tasks, trials_per_cell=trials_per_cell, master_seed=master_seed
    )
    destinations = [
        repos_dir / f"{cell.task.key}-{cell.mode}-{cell.trial_index}"
        for cell in plan
    ]
    existing = [path for path in destinations if path.exists()]
    if existing:
        raise RuntimeError(
            f"trial repo already exists at {existing[0]}; clear repos_dir first"
        )

    if require_historical_candidates:
        frozen_candidate_ids = _freeze_warmup_candidate_ids(
            engine,
            warmup_corpus_id=warmup_corpus_id or "",
        )
        if not frozen_candidate_ids:
            raise ValueError(
                "retrieval experiment requires a non-empty, finite-scored "
                f"warmup corpus {warmup_corpus_id!r}"
            )
    else:
        frozen_candidate_ids = frozenset()

    records: list[TrialRecord] = []
    repos_dir.mkdir(parents=True, exist_ok=True)
    total_cells = len(plan)
    cell_index = 0
    consecutive_infra_failures = 0
    last_infra_class: str | None = None
    last_infra_message: str = ""
    # THROUGHPUT: counts CONSECUTIVE cell errors of ANY class (infra OR
    # application). Drives the rate-aware backoff; reset on first success.
    consecutive_cell_errors = 0

    # Three levels retain the existing safety/backoff cell body while making
    # the explicit plan's adjacent pairs visible: batches -> pairs -> cells.
    batch_size = max(2, 2 * trials_per_cell)
    plan_batches = [
        plan[start : start + batch_size]
        for start in range(0, len(plan), batch_size)
    ]
    for batch in plan_batches:
        for pair_start in range(0, len(batch), 2):
            for cell in batch[pair_start : pair_start + 2]:
                task = cell.task
                mode = cell.mode
                trial_idx = cell.trial_index
                cell_index += 1
                repo = repos_dir / f"{task.key}-{mode}-{trial_idx}"
                task.bootstrap(repo)

                t0 = time.time()
                if progress is not None:
                    progress(
                        f"[{cell_index}/{total_cells}] {task.key} "
                        f"mode={mode} trial={trial_idx} ..."
                    )
                # Per-trial isolation: one transient API error (Cloudflare
                # 522, origin 529, etc.) shouldn't murder a 30-cell run that
                # already invested 10+ minutes of compute. Record the trial
                # as failed, continue to the next cell. The SDK already
                # retries 5x with backoff (see AnthropicCaller); reaching
                # here means it's a persistent failure.
                try:
                    result = run_one_dogfood_task(
                        task.description,
                        repo,
                        engine=engine,
                        task_class=task_class,
                        llm_factory=llm_factory,
                        signature_client=signature_client,
                        matcher_client=matcher_client,
                        signature_cache=signature_cache,
                        judge_client=judge_client,
                        judge_enabled=judge_enabled,
                        retrieval_enabled=(mode == "on"),
                        random_baseline=(mode == "off"),
                        # Both arms get a per-cell seed: OFF uses it for
                        # topology/member sampling; ON uses it for the mature
                        # Thompson exploration pick inside the frozen corpus.
                        random_seed=cell.trial_seed,
                        trial_metadata={
                            "master_seed": master_seed,
                            "trial_seed": cell.trial_seed,
                            "execution_index": cell.execution_index,
                            "task_key": task.key,
                            "mode": mode,
                            "trial_index": trial_idx,
                            "warmup_corpus_id": warmup_corpus_id,
                            "frozen_candidate_count": len(frozen_candidate_ids),
                            "frozen_candidate_ids": sorted(frozen_candidate_ids),
                        },
                        candidate_graph_ids=frozen_candidate_ids,
                    )
                except Exception as e:
                    duration = time.time() - t0
                    err_msg = f"{type(e).__name__}: {str(e)[:200]}"
                    # CEILING-ESCAPE: capture the REAL exception (type +
                    # truncated message) so the table shows the actual failure
                    # — a 429 / rate-limit / RuntimeError text — instead of
                    # collapsing every crash to the bucketed "other" tag.
                    err_detail = f"{type(e).__name__}: {str(e)[:120]}"
                    # v0.6.1: tag infra vs application errors. Infra failures
                    # (auth/network/rate-limit/5xx) prevent the LLM from
                    # giving the proposer a real chance; they must NOT be
                    # confused with a legitimate "no diff" outcome.
                    err_class = _classify_infra_error(e) or "other"
                    if progress is not None:
                        progress(
                            f"  → CRASHED[{err_class}] {err_detail} "
                            f"dur={duration:.1f}s"
                        )
                    records.append(
                        TrialRecord(
                            task_key=task.key,
                            mode=mode,
                            trial_index=trial_idx,
                            duration_s=round(duration, 2),
                            graph_id="",
                            topology_used=None,
                            apply_ok=False,
                            proposer_emitted_diff=False,
                            raw_composite=0.0,
                            normalized_composite=0.0,
                            parent_graph_id=None,
                            apply_message=f"trial crashed: {err_msg}",
                            error_class=err_class,
                            # CEILING-ESCAPE: full real-exception text on the
                            # record (the short `error_class` tag is the
                            # width-limited table column).
                            error_detail=err_detail,
                            master_seed=master_seed,
                            trial_seed=cell.trial_seed,
                            execution_index=cell.execution_index,
                            warmup_corpus_id=warmup_corpus_id,
                        )
                    )
                    # Infra circuit-breaker: N in a row kills the run loudly
                    # so a misleading "DONE" notification never reaches the
                    # user. Non-infra ("other") errors don't trip the breaker
                    # — they're application bugs, surface them in the table
                    # but keep going.
                    if err_class != "other":
                        consecutive_infra_failures += 1
                        last_infra_class = err_class
                        last_infra_message = err_msg
                        if (
                            consecutive_infra_failures
                            >= max_consecutive_infra_errors
                        ):
                            raise ConsecutiveInfraFailureError(
                                error_class=last_infra_class,
                                count=consecutive_infra_failures,
                                last_message=last_infra_message,
                            ) from e
                    else:
                        consecutive_infra_failures = 0
                    # THROUGHPUT: rate-aware backoff. Count CONSECUTIVE cell
                    # errors (any class) and, once we cross `backoff_after`,
                    # sleep a capped exponential backoff BEFORE the next cell.
                    # This stops the fast-fail spin (84% of cells dying in
                    # ~1.5s) that burned a whole night hammering a saturated
                    # endpoint. `sleep` is injectable so tests are instant.
                    consecutive_cell_errors += 1
                    if consecutive_cell_errors >= backoff_after:
                        # n=0 at the threshold → base; doubles each further
                        # consecutive error; capped at backoff_cap_s.
                        n = consecutive_cell_errors - backoff_after
                        delay = min(backoff_base_s * (2**n), backoff_cap_s)
                        if progress is not None:
                            progress(
                                f"  → backoff: {consecutive_cell_errors} "
                                f"consecutive errors, sleeping {delay:.0f}s"
                            )
                        sleep(delay)
                    continue
                duration = time.time() - t0
                # Successful trial — reset the infra circuit-breaker AND the
                # throughput backoff counter (THROUGHPUT).
                consecutive_infra_failures = 0
                consecutive_cell_errors = 0

                # Pull raw composite from the DB (recorder wrote it).
                with engine.connect() as conn:
                    row = conn.execute(
                        sa.select(org_graphs.c.raw_outcome).where(
                            org_graphs.c.id == result.graph_id
                        )
                    ).one()
                raw_composite = (
                    (row.raw_outcome or {}).get("axes", {}).get("composite", 0.0)
                )
                # v1.5 GOODHART-1: the recorder now writes
                # `axes.composite = None` for the self_mod path with
                # empty ast_validation (no signal). Coerce to 0.0
                # here for the typed float TrialRecord column. The
                # DB still carries the literal None so post-hoc
                # analysis can distinguish "no signal" from a real 0.
                if raw_composite is None:
                    raw_composite = 0.0

                # v1.5 GOODHART-1: `result.normalized["composite"]`
                # can be None when the recorder propagates the
                # no-AST-signal case (self_mod path with empty
                # ast_validation). Treat None as 0.0 in the table
                # column — `TrialRecord.normalized_composite` is
                # typed float for downstream aggregation, and 0.0 is
                # the same "neutral / no information" stand-in the
                # cold-start path already uses (n<3 → z_score returns
                # 0.0). The audit trail keeps the raw signal: the
                # underlying `outcome_metrics_normalized` JSON in the
                # DB still records None, this is purely the row-
                # rendering view.
                norm_composite = result.normalized.get("composite")
                if norm_composite is None:
                    norm_composite = 0.0
                rec = TrialRecord(
                    task_key=task.key,
                    mode=mode,
                    trial_index=trial_idx,
                    duration_s=round(duration, 2),
                    graph_id=result.graph_id,
                    topology_used=result.topology_used,
                    apply_ok=result.apply_ok,
                    proposer_emitted_diff=result.proposer_emitted_diff,
                    raw_composite=float(raw_composite),
                    normalized_composite=float(norm_composite),
                    parent_graph_id=result.parent_graph_id,
                    apply_message=result.apply_message,
                    # CEILING-ESCAPE: carry the raw fine-grained composite
                    # (diagnostic only) so the fine-grained lift report can
                    # see sub-binary ON/OFF differences. None-safe: a
                    # no-signal grade leaves this None.
                    composite_fine_grained=result.composite_fine_grained,
                    # COST-AXIS: per-trial LLM spend (diagnostic only).
                    llm_total_tokens=(
                        (result.llm_input_tokens or 0)
                        + (result.llm_output_tokens or 0)
                    ),
                    llm_usd=result.llm_usd,
                    master_seed=master_seed,
                    trial_seed=cell.trial_seed,
                    execution_index=cell.execution_index,
                    warmup_corpus_id=warmup_corpus_id,
                )
                records.append(rec)
                if progress is not None:
                    progress(
                        f"  → apply={'✓' if rec.apply_ok else '✗'} "
                        f"raw={rec.raw_composite:.2f} "
                        f"dur={rec.duration_s:.1f}s"
                    )

    return records


def trial_records_to_table(records: list[TrialRecord]) -> str:
    """Render a fixed-width table of trial results for terminal display.

    v0.6.1: rightmost ``err`` column shows infra-error tags ("auth",
    "rate-limit", "network", "server") or "other" for application crashes;
    blank for trials that ran to completion. This is the load-bearing
    column for distinguishing silent infra failure from legitimate "no diff".

    CEILING-ESCAPE: the ``fine`` column (next to ``raw``/``norm``) shows the
    RAW continuous ``composite_fine_grained`` axis — partial credit. When the
    binary ``raw`` is pinned at the 1.00 ceiling on easy tasks, ``fine`` is
    the column that can still move (e.g. 0.87 for a 4/5 partial pass).
    DIAGNOSTIC only; never feeds selection. "-" when there's no signal.
    """
    if not records:
        return "(no records)"
    header = (
        f"{'task':<10}  {'mode':<4}  {'trial':>5}  "
        f"{'topo':<14}  {'apply':<5}  {'diff?':<5}  "
        f"{'raw':>5}  {'norm':>6}  {'fine':>6}  {'parent':>10}  {'dur(s)':>7}  "
        f"{'err':<10}"
    )
    lines = [header, "-" * len(header)]
    for r in records:
        parent = (r.parent_graph_id or "")[:10]
        fine = (
            f"{r.composite_fine_grained:>6.2f}"
            if r.composite_fine_grained is not None
            else f"{'-':>6}"
        )
        lines.append(
            f"{r.task_key:<10}  {r.mode:<4}  {r.trial_index:>5}  "
            f"{(r.topology_used or '-'):<14}  "
            f"{'✓' if r.apply_ok else '✗':<5}  "
            f"{'y' if r.proposer_emitted_diff else 'n':<5}  "
            f"{r.raw_composite:>5.2f}  {r.normalized_composite:>6.2f}  "
            f"{fine}  "
            f"{parent:>10}  {r.duration_s:>7.1f}  "
            f"{(r.error_class or ''):<10}"
        )
    return "\n".join(lines)


def cell_summary(records: list[TrialRecord]) -> dict[str, dict[str, dict]]:
    """Aggregate by (task, mode): apply_rate, mean + sample-stddev raw_composite,
    individual trial composites (so the table can also show per-trial detail).
    Sample stddev (n-1 denominator) for consistency with feedback.normalize.

    v0.6.1: each cell also reports ``infra_errors`` (count of trials in this
    cell that hit an infra-class LLM failure) and ``error_classes`` (set of
    distinct tags seen, e.g. ``{"auth"}``). When ``infra_errors > 0`` the
    cell's mean/stddev should be treated as contaminated — they include
    raw=0 rows that were never given a real chance.
    """
    import math

    by_cell: dict[str, dict[str, list[TrialRecord]]] = {}
    for r in records:
        by_cell.setdefault(r.task_key, {}).setdefault(r.mode, []).append(r)
    summary: dict[str, dict[str, dict]] = {}
    for task_key, modes in by_cell.items():
        summary[task_key] = {}
        for mode, rs in modes.items():
            n = len(rs)
            applied = sum(1 for r in rs if r.apply_ok)
            composites = [r.raw_composite for r in rs]
            mean_raw = sum(composites) / n if n else 0.0
            if n >= 2:
                var = sum((c - mean_raw) ** 2 for c in composites) / (n - 1)
                stddev = math.sqrt(var)
            else:
                stddev = 0.0
            infra_records = [r for r in rs if r.error_class not in (None, "other")]
            # CEILING-ESCAPE: mean of the RAW continuous composite_fine_grained
            # axis over cells that carry signal (None means "no signal" — a
            # crash or a grade with no fine-grained value). This is the
            # diagnostic mean the fine-grained retrieval-lift report reads;
            # `None` when no trial in the cell produced a value. DIAGNOSTIC
            # only — never feeds selection/Thompson.
            fine_vals = [
                r.composite_fine_grained
                for r in rs
                if r.composite_fine_grained is not None
            ]
            mean_fine = sum(fine_vals) / len(fine_vals) if fine_vals else None
            # COST-AXIS: mean LLM spend per trial over cells that carry
            # signal (None = crashed before compose_and_run returned).
            # DIAGNOSTIC only — read by the cost-lift report, never by
            # selection. "Same quality, fewer tokens" is the cheapest
            # measurable retrieval win (SCALE, arXiv:2601.11147).
            token_vals = [
                r.llm_total_tokens for r in rs if r.llm_total_tokens is not None
            ]
            usd_vals = [r.llm_usd for r in rs if r.llm_usd is not None]
            mean_tokens = (
                sum(token_vals) / len(token_vals) if token_vals else None
            )
            mean_usd = sum(usd_vals) / len(usd_vals) if usd_vals else None
            summary[task_key][mode] = {
                "n": n,
                "apply_rate": round(applied / n, 2) if n else 0.0,
                "mean_raw_composite": round(mean_raw, 3),
                "stddev_raw_composite": round(stddev, 3),
                "trials_raw": composites,
                "mean_fine_grained": (
                    round(mean_fine, 3) if mean_fine is not None else None
                ),
                "trials_fine": fine_vals,
                "mean_llm_total_tokens": (
                    round(mean_tokens, 1) if mean_tokens is not None else None
                ),
                "mean_llm_usd": (
                    round(mean_usd, 6) if mean_usd is not None else None
                ),
                "infra_errors": len(infra_records),
                "error_classes": sorted(
                    {r.error_class for r in rs if r.error_class}
                ),
            }
    return summary
