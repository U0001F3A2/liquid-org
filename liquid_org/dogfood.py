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
from liquid_org.feedback.recorder import record_outcome_for_graph
from liquid_org.orchestrator import LLMFactory, compose_and_run
from liquid_org.runtime.patch_apply import apply_diff, extract_diff

@dataclass(frozen=True)
class DogfoodTask:
    """One refactor task in the dogfood set."""

    key: str  # short identifier for tables (e.g. "spaces", "rename")
    description: str
    # Repo factory: given a Path, populate it with the starting files + git init.
    bootstrap: Callable[[Path], None]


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


def run_one_dogfood_task(
    task_description: str,
    repo_path: Path,
    *,
    engine: Engine,
    task_class: str = "code_refactor",
    llm_factory: LLMFactory | None = None,
    signature_client: LLMCaller | None = None,
    matcher_client: LLMCaller | None = None,
    retrieval_enabled: bool = True,
    random_baseline: bool = False,
    random_seed: int | None = None,
    trial_metadata: dict | None = None,
    candidate_graph_ids: set[str] | None = None,
) -> DogfoodResult:
    """Run one full dogfood iteration. Idempotent w.r.t. inputs.

    `retrieval_enabled` toggles axis-2 matched-graph reuse. The dogfood
    harness uses both modes (ON/OFF) to test the PRD's primary metric.
    """
    before_snapshots = _snapshot_python_files(repo_path)
    talent_task = _enrich_task_with_repo_context(task_description, before_snapshots)

    graph_id, state, signature = compose_and_run(
        talent_task,
        engine=engine,
        llm_factory=llm_factory,
        signature_client=signature_client,
        matcher_client=matcher_client,
        retrieval_enabled=retrieval_enabled,
        random_baseline=random_baseline,
        random_seed=random_seed,
        trial_metadata=trial_metadata,
        candidate_graph_ids=candidate_graph_ids,
    )

    # The experiment's random baseline deliberately assigns talents to slots
    # without role matching. The actionable output is therefore identified by
    # the stable graph slot, not by a particular talent identity.
    proposer_output = next(
        (
            message["content"]
            for message in reversed(state.get("messages", []))
            if message["node_label"] == "proposer"
        ),
        "",
    )
    diff = extract_diff(proposer_output)
    if diff is None:
        apply_ok = False
        apply_msg = "proposer emitted no detectable diff"
    else:
        apply_ok, apply_msg = apply_diff(diff, repo_path)

    after_snapshots = _snapshot_python_files(repo_path)

    grader_result = grade_refactor(
        repo_path,
        before_snapshots=before_snapshots,
        after_snapshots=after_snapshots,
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
    master_seed: int
    trial_seed: int
    execution_index: int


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
    """Create shuffled, adjacent ON/OFF blocks from a recorded master seed.

    Adjacent execution limits temporal model drift within each task/trial
    comparison while still randomizing which arm goes first. Individual cell
    seeds are independent 63-bit values so every OFF composition is replayable.
    """
    if trials_per_cell <= 0:
        raise ValueError("trials_per_cell must be positive")
    keys = [task.key for task in tasks]
    if len(keys) != len(set(keys)):
        raise ValueError("dogfood task keys must be unique")

    rng = Random(master_seed)
    blocks = [(task, trial_index) for task in tasks for trial_index in range(trials_per_cell)]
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


def run_multi_trial(
    tasks: list[DogfoodTask],
    *,
    engine: Engine,
    repos_dir: Path,
    trials_per_cell: int = 2,
    llm_factory: LLMFactory | None = None,
    task_class: str = "code_refactor",
    master_seed: int = 0,
    require_historical_candidates: bool = True,
    warmup_corpus_id: str | None = None,
) -> list[TrialRecord]:
    """Run every randomized, paired (task × {ON, OFF} × trial) cell.

    Each trial gets a fresh tmp repo via `task.bootstrap()`. The retrieval
    corpus is frozen to graded warm-up graphs that existed before this run;
    neither ON nor OFF trial graphs can affect a later cell.

    Returns a flat list of `TrialRecord`s (rows). Use any pandas/SQL flow
    to aggregate; the harness itself produces no statistics.
    """
    import sqlalchemy as sa

    from liquid_org.orgs.schema import org_graphs

    plan = build_trial_plan(
        tasks, trials_per_cell=trials_per_cell, master_seed=master_seed
    )
    # Validate every destination before starting any LLM call, so a collision
    # cannot leave a partially completed experiment whose schedule was altered.
    destinations = [
        repos_dir / f"{cell.task.key}-{cell.mode}-{cell.trial_index}" for cell in plan
    ]
    existing = [path for path in destinations if path.exists()]
    if existing:
        raise RuntimeError(f"trial repo already exists at {existing[0]}; clear repos_dir first")

    # Retrieval may use historical graphs that existed before this run, but it
    # may never consume a newly-created ON or OFF trial graph. Otherwise the
    # randomized execution order changes the treatment's candidate corpus.
    with engine.connect() as conn:
        graph_rows = conn.execute(
            sa.select(
                org_graphs.c.id,
                org_graphs.c.runtime_config,
                org_graphs.c.outcome_metrics_normalized,
            )
        ).all()
    if require_historical_candidates and not warmup_corpus_id:
        raise ValueError("retrieval experiment requires an explicit warmup_corpus_id")
    frozen_candidate_ids = {
        row.id
        for row in graph_rows
        if ((row.runtime_config or {}).get("composition") or {}).get("corpus")
        == {"role": "warmup", "id": warmup_corpus_id}
        and isinstance((score := (row.outcome_metrics_normalized or {}).get("composite")), (int, float))
        and not isinstance(score, bool)
        and math.isfinite(score)
    }
    if require_historical_candidates and not frozen_candidate_ids:
        raise ValueError(
            "retrieval experiment requires a non-empty historical candidate corpus; "
            "provision and grade warm-up graphs before freezing the trial run"
        )

    records: list[TrialRecord] = []
    repos_dir.mkdir(parents=True, exist_ok=True)

    for cell in plan:
        task = cell.task
        repo = repos_dir / f"{task.key}-{cell.mode}-{cell.trial_index}"
        task.bootstrap(repo)

        t0 = time.time()
        result = run_one_dogfood_task(
            task.description,
            repo,
            engine=engine,
            task_class=task_class,
            llm_factory=llm_factory,
            retrieval_enabled=(cell.mode == "on"),
            random_baseline=(cell.mode == "off"),
            random_seed=cell.trial_seed if cell.mode == "off" else None,
            trial_metadata={
                "master_seed": master_seed,
                "trial_seed": cell.trial_seed,
                "execution_index": cell.execution_index,
                "task_key": task.key,
                "mode": cell.mode,
                "trial_index": cell.trial_index,
                "frozen_candidate_count": len(frozen_candidate_ids),
                "frozen_candidate_ids": sorted(frozen_candidate_ids),
            },
            candidate_graph_ids=frozen_candidate_ids,
        )
        duration = time.time() - t0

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

        records.append(
            TrialRecord(
                task_key=task.key,
                mode=cell.mode,
                trial_index=cell.trial_index,
                duration_s=round(duration, 2),
                graph_id=result.graph_id,
                topology_used=result.topology_used,
                apply_ok=result.apply_ok,
                proposer_emitted_diff=result.proposer_emitted_diff,
                raw_composite=float(raw_composite),
                normalized_composite=float(result.normalized["composite"]),
                parent_graph_id=result.parent_graph_id,
                apply_message=result.apply_message,
                master_seed=master_seed,
                trial_seed=cell.trial_seed,
                execution_index=cell.execution_index,
            )
        )

    return records


def trial_records_to_table(records: list[TrialRecord]) -> str:
    """Render a fixed-width table of trial results for terminal display."""
    if not records:
        return "(no records)"
    header = (
        f"{'task':<10}  {'mode':<4}  {'trial':>5}  "
        f"{'topo':<14}  {'apply':<5}  {'diff?':<5}  "
        f"{'raw':>5}  {'norm':>6}  {'parent':>10}  {'dur(s)':>7}"
    )
    lines = [header, "-" * len(header)]
    for r in records:
        parent = (r.parent_graph_id or "")[:10]
        lines.append(
            f"{r.task_key:<10}  {r.mode:<4}  {r.trial_index:>5}  "
            f"{(r.topology_used or '-'):<14}  "
            f"{'✓' if r.apply_ok else '✗':<5}  "
            f"{'y' if r.proposer_emitted_diff else 'n':<5}  "
            f"{r.raw_composite:>5.2f}  {r.normalized_composite:>6.2f}  "
            f"{parent:>10}  {r.duration_s:>7.1f}"
        )
    return "\n".join(lines)


def cell_summary(records: list[TrialRecord]) -> dict[str, dict[str, dict]]:
    """Aggregate by (task, mode): mean raw_composite, count of successful applies."""
    by_cell: dict[str, dict[str, list[TrialRecord]]] = {}
    for r in records:
        by_cell.setdefault(r.task_key, {}).setdefault(r.mode, []).append(r)
    summary: dict[str, dict[str, dict]] = {}
    for task_key, modes in by_cell.items():
        summary[task_key] = {}
        for mode, rs in modes.items():
            n = len(rs)
            applied = sum(1 for r in rs if r.apply_ok)
            mean_raw = sum(r.raw_composite for r in rs) / n if n else 0.0
            summary[task_key][mode] = {
                "n": n,
                "apply_rate": round(applied / n, 2) if n else 0.0,
                "mean_raw_composite": round(mean_raw, 3),
            }
    return summary
