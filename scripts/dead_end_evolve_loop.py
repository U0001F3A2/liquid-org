#!/usr/bin/env python3
"""LIVE driver for the dead-end registry produce->prune loop.

The dead-end registry (AutoScientists import #2) is fully implemented and
unit-tested, but until now NOTHING drove its produce->prune loop outside
`scripts/synthetic_registry_critic_demo.py` and the test suite. This file
is the missing DRIVER: a runnable CLI that wires the PRODUCER
(`compose_and_run_with_topology(mutation_metadata=..., grader_result=...)`
/ `empirical_apply(mutant_grader=...)`) to the CONSUMER
(`filter_proposals` STAGE-1 dead-end drop) and runs N cycles, printing a
coherent produce+prune trace each cycle.

  ===================================================================
  TRANSPORTS
  ===================================================================

  --transport fake (DEFAULT, OFFLINE, ZERO API spend)
      Deterministic stub LLM factory + scripted grader (mirrors
      `synthetic_registry_critic_demo.py` / `test_registry_critic_e2e.py`).
      The producer path is `compose_and_run_with_topology(...)` with
      mutation provenance + a scripted GraderResult, exactly like the
      demo's `_run_mutant`. This path is COMPLETE and is what the tests
      and the offline self-check exercise.

  --transport agent-sdk | claude-cli (LIVE — makes real model calls)
      Builds the real bridge seams (`build_agent_sdk_seams` /
      `build_claude_code_seams`) and drives the producer through
      `empirical_apply(..., mutant_grader=_real_grader)`, where the real
      grader applies the proposer's emitted diff to a scratch git repo
      and runs `grade_refactor` (ruff + pytest + AST). These transports
      REQUIRE a real target repo (`--repo`) and spend budget; they are
      gated behind an explicit flag and never run in the offline path.

  ===================================================================

The cycle (per `run_cycle`):

  1. GENERATE candidate topology-mutation suggestions on a base topology
     (LINEAR) — a deterministic, structurally-distinct catalogue of
     `swap_edge_pattern` edits (the same shape the mutator emits).
  2. PRUNE known dead-ends: route the proposals through
     `filter_proposals` (STAGE-1). On cycle 1 the registry is empty so
     nothing is pruned; once a mutant has failed `min_dead_count` times
     it is dropped here on every subsequent cycle.
  3. PRODUCE: run each survivor's mutant through the producer path so a
     FAILED mutant gets a dead-end row recorded (with mutation
     provenance). In `fake` mode the grade is scripted (one specific
     mutant always FAILS, one always passes); in the live modes the
     grade comes from `grade_refactor` on the applied diff.
  4. REPORT: print suggestions / pruned-as-dead / applied / current
     `load_dead_ends(...)` set size.

End-of-run summary: registry grew by K, M proposals pruned across cycles.

Run (OFFLINE — fake transport, no model calls):

    uv run python scripts/dead_end_evolve_loop.py --transport fake --cycles 2
"""

from __future__ import annotations

import argparse
import os
import sys
import tempfile
from dataclasses import dataclass, field

from liquid_org.composition.mutator import MutationResult
from liquid_org.composition.proposal_filter import filter_proposals
from liquid_org.composition.topology_apply import apply_suggestion_to_topology
from liquid_org.eval.grader import GraderResult
from liquid_org.feedback.dead_end_registry import (
    DEAD_END_REGISTRY_ENV,
    load_dead_ends,
    topology_structural_hash,
)
from liquid_org.feedback.recorder import record_outcome_for_graph
from liquid_org.orchestrator import compose_and_run_with_topology
from liquid_org.orgs.seeds import LINEAR
from liquid_org.store.db import create_all, make_engine
from liquid_org.talents.seeds import seed_talents_into

# Deterministic injected clock so dead-end timestamps are stable run-to-run.
_NOW = "2026-06-03T00:00:00+00:00"
_TASK = "refactor the auth module"
_TASK_CLASS = "code_refactor"
# The parent graph's signature, threaded so the mutant skips the (live)
# signature-extraction call and stays comparable to its parent.
_SIG = {
    "embedding": "task",
    "tool_requirements": ["pytest"],
    "decision_depth": "one-shot",
    "output_modality": "code-patch",
}

# The deterministic catalogue of candidate mutations the driver re-proposes
# every cycle. Each is a structurally-distinct `swap_edge_pattern` on LINEAR.
# `_DEAD_SWAP` is scripted to FAIL in fake mode (so it crosses the
# min_dead_count bar and gets registered, then pruned); the rest stay live.
_DEAD_SWAP = {
    "kind": "swap_edge_pattern",
    "src": "reader",
    "dst": "proposer",
    "pattern": "broadcast",
}
_LIVE_SWAP = {
    "kind": "swap_edge_pattern",
    "src": "proposer",
    "dst": "runner",
    "pattern": "debate",
}


def candidate_suggestions() -> list[dict]:
    """The deterministic per-cycle candidate set the driver re-proposes:
    one mutation scripted to fail (the eventual dead-end) and one that
    stays live. Returned fresh each cycle so the producer's prune step
    has the dead mutant to drop once it's registered."""
    return [dict(_DEAD_SWAP), dict(_LIVE_SWAP)]


# ---------------------------------------------------------------------------
# FAKE transport — deterministic stub factory + scripted grader (mirrors
# scripts/synthetic_registry_critic_demo.py). NO network, NO claude -p.
# ---------------------------------------------------------------------------


def _stub_factory(member):
    """Fake LLMCaller factory: every member returns a canned string. The
    seam tests / offline runs inject through (`llm_factory=`); zero spend."""

    def caller(prompt: str, *, max_tokens: int = 2048, **kwargs) -> str:
        return f"output from {member['id']}"

    caller.model = "stub"
    return caller


def _grade(*, ruff_ok: bool, pytest_ok: bool) -> GraderResult:
    """composite = mean(ruff, pytest, ast). A perfect grade is composite
    1.0; a ruff failure drops composite below the perfect parent so the
    recorder attributes a dead-end on the ruff axis."""
    return GraderResult(
        ruff_ok=ruff_ok,
        pytest_ok=pytest_ok,
        ast_validation={
            "f.py": {
                "g": {
                    "function_preserved": True,
                    "signature_match": True,
                    "node_count_delta": 0,
                }
            }
        },
        raw={"ruff": "", "pytest": ""},
    )


def _perfect() -> GraderResult:
    return _grade(ruff_ok=True, pytest_ok=True)  # composite 1.0


def _failing() -> GraderResult:
    return _grade(ruff_ok=False, pytest_ok=True)  # composite 0.667 < parent


def _is_dead_suggestion(suggestion: dict) -> bool:
    """True iff this suggestion is the one scripted to FAIL in fake mode."""
    return (
        suggestion.get("src") == _DEAD_SWAP["src"]
        and suggestion.get("dst") == _DEAD_SWAP["dst"]
        and suggestion.get("pattern") == _DEAD_SWAP["pattern"]
    )


def default_fake_grader(suggestion: dict) -> GraderResult:
    """The scripted grade for fake mode: the dead swap always FAILS (so it
    is recorded as a dead-end after min_dead_count failures); every other
    suggestion passes (so it stays a live, re-proposable mutation)."""
    return _failing() if _is_dead_suggestion(suggestion) else _perfect()


# ---------------------------------------------------------------------------
# Provenance + proposal shaping (shared by all transports).
# ---------------------------------------------------------------------------


def _meta_for(suggestion: dict) -> dict:
    """The mutation provenance the producer threads to the recorder — the
    EXACT keys `_compute_dead_end_signature` reads (operator + parent /
    mutant structural hashes). The recorder, gated by the registry flag,
    derives the dead-end signature from these."""
    mutant = apply_suggestion_to_topology(LINEAR, suggestion)
    assert mutant is not None, f"invalid suggestion: {suggestion}"
    return {
        "mutation_op": "swap_edge_pattern",
        "parent_topology_hash": topology_structural_hash(LINEAR),
        "mutant_topology_hash": topology_structural_hash(mutant),
    }


def _make_proposal(suggestion: dict) -> MutationResult:
    """A mutator-shaped `MutationResult` for `filter_proposals` (it reads
    only `topology`, `mutation_op`, and `op_params`)."""
    mutant = apply_suggestion_to_topology(LINEAR, suggestion)
    assert mutant is not None, f"invalid suggestion: {suggestion}"
    return MutationResult(
        topology=mutant,
        members={},
        mutation_op="swap_edge_pattern",
        op_params={
            "src": suggestion["src"],
            "dst": suggestion["dst"],
            "pattern": suggestion["pattern"],
        },
    )


# ---------------------------------------------------------------------------
# Producer — drives ONE mutant through the recorder so a FAILED mutant gets
# a dead-end row. The fake transport uses `compose_and_run_with_topology`
# (like the demo); the live transports use `empirical_apply(mutant_grader=)`.
# ---------------------------------------------------------------------------


def produce_fake(engine, suggestion: dict, parent_id: str, grade: GraderResult) -> str:
    """Run+record half of the loop on the fake caller: compose the mutant,
    then record its graded outcome WITH mutation provenance. The recorder
    (registry flag ON) computes the signature and UPSERTs a dead-end row for
    a FAILED mutant. Mirrors the demo's `_run_mutant`."""
    mutant = apply_suggestion_to_topology(LINEAR, suggestion)
    gid, _, _ = compose_and_run_with_topology(
        _TASK,
        mutant,
        engine=engine,
        llm_factory=_stub_factory,
        signature=_SIG,
        parent_graph_id=parent_id,
        force_general=True,
        mutation_metadata=_meta_for(suggestion),
        grader_result=grade,
        task_class=_TASK_CLASS,
        now=_NOW,
    )
    return gid


def seed_perfect_parent_fake(engine) -> str:
    """A composite=1.0 LINEAR parent so a failing mutant is unambiguously
    below its parent (the recorder's failure bar). Mirrors the demo."""
    gid, _, _ = compose_and_run_with_topology(
        _TASK, LINEAR, engine=engine, llm_factory=_stub_factory, signature=_SIG
    )
    record_outcome_for_graph(
        gid, _perfect(), task_class=_TASK_CLASS, engine=engine, now=None
    )
    return gid


# ---------------------------------------------------------------------------
# LIVE producer (agent-sdk / claude-cli). Gated behind --repo; spends budget.
# ---------------------------------------------------------------------------


def _real_mutant_grader(repo_path):
    """Build a `mutant_grader(graph_id, final_state) -> GraderResult` that
    extracts the proposer's emitted diff from the mutant run's final_state,
    applies it to a scratch copy of `repo_path`, and grades the result with
    `grade_refactor` (ruff + pytest). This is the REAL apply+grade path
    (`extract_diff` / `apply_diff` / `grade_refactor`) reused from
    `liquid_org.dogfood.run_one_dogfood_task`.

    LIVE only — not exercised by the offline path or the tests; the fake
    transport never reaches here.
    """
    import shutil
    from pathlib import Path

    from liquid_org.dogfood import PROPOSER_TALENT_ID
    from liquid_org.eval.grader import grade_refactor
    from liquid_org.runtime.patch_apply import apply_diff, extract_diff

    repo_path = Path(repo_path)

    def grader(graph_id: str, final_state: dict) -> GraderResult:
        proposer_output = final_state.get("artifacts", {}).get(
            PROPOSER_TALENT_ID, ""
        )
        diff = extract_diff(proposer_output)
        # Grade against a throwaway copy so repeated samples don't compound.
        scratch = Path(tempfile.mkdtemp(prefix="dead_end_grade_"))
        work = scratch / "repo"
        shutil.copytree(repo_path, work)
        try:
            if diff is not None:
                apply_diff(diff, work)
            return grade_refactor(work, proposer_diff=diff)
        finally:
            shutil.rmtree(scratch, ignore_errors=True)

    return grader


def produce_live(engine, suggestion, parent_id, *, seams, repo_path) -> None:
    """Run ONE mutant through `empirical_apply` with a REAL mutant_grader
    (apply diff + grade_refactor). The grader's FAILED outcome is recorded
    by `empirical_apply` with provenance -> dead-end row. LIVE — spends
    budget; only reachable via the agent-sdk / claude-cli transports."""
    from liquid_org.composition.topology_apply import empirical_apply

    def _evaluator(graph_id: str, final_state: dict) -> float:
        # A minimal empirical signal for the keep/reject margin. The
        # dead-end producer fires off the `mutant_grader`, independent of
        # this score, so a flat evaluator is fine for driving the registry.
        return 0.0

    empirical_apply(
        engine,
        suggestion,
        base_topology=LINEAR,
        task=_TASK,
        evaluator=_evaluator,
        samples=1,
        llm_factory=seams["llm_factory"],
        signature=None,
        parent_graph_id=parent_id,
        mutant_grader=_real_mutant_grader(repo_path),
        task_class=_TASK_CLASS,
        now=_NOW,
    )


# ---------------------------------------------------------------------------
# The cycle.
# ---------------------------------------------------------------------------


@dataclass
class CycleReport:
    """What one produce->prune cycle did, for the per-cycle trace + summary."""

    index: int
    suggested: int = 0
    pruned_dead: list[str] = field(default_factory=list)
    applied: list[str] = field(default_factory=list)
    dead_set_size_after: int = 0


def run_cycle(
    engine,
    parent_id: str,
    index: int,
    *,
    transport: str,
    grader=default_fake_grader,
    seams=None,
    repo_path=None,
) -> CycleReport:
    """One produce->prune cycle: generate candidates, PRUNE known dead-ends
    via `filter_proposals` (STAGE-1), then PRODUCE each survivor through the
    transport's producer so a failed mutant is recorded as a dead-end.

    Returns a `CycleReport` (suggestions / pruned-as-dead / applied / current
    confirmed dead-end count) for the caller's trace + summary.
    """
    report = CycleReport(index=index)
    suggestions = candidate_suggestions()
    report.suggested = len(suggestions)

    # ---- PRUNE (consumer): drop known dead-ends via the proposal filter --
    proposals = [_make_proposal(s) for s in suggestions]
    filtered = filter_proposals(
        proposals,
        engine=engine,
        task_class=_TASK_CLASS,
        parent_topology=LINEAR,
    )
    report.pruned_dead = [
        d.mutant_topology_hash for d in filtered.log if d.reason == "dead_end"
    ]
    survivor_hashes = {topology_structural_hash(p.topology) for p in filtered.survivors}

    # ---- PRODUCE: run each SURVIVING suggestion through the producer ------
    for suggestion in suggestions:
        mutant = apply_suggestion_to_topology(LINEAR, suggestion)
        mutant_hash = topology_structural_hash(mutant)
        if mutant_hash not in survivor_hashes:
            # Pruned by stage 1 — the whole point is to NOT re-run it.
            continue
        if transport == "fake":
            produce_fake(engine, suggestion, parent_id, grader(suggestion))
        else:
            produce_live(
                engine, suggestion, parent_id, seams=seams, repo_path=repo_path
            )
        report.applied.append(mutant_hash)

    report.dead_set_size_after = len(
        load_dead_ends(engine, _TASK_CLASS, min_dead_count=2)
    )
    return report


def run_loop(
    engine,
    *,
    cycles: int,
    transport: str,
    grader=default_fake_grader,
    seams=None,
    repo_path=None,
) -> list[CycleReport]:
    """Seed a perfect parent, then run `cycles` produce->prune cycles.

    Returns the per-cycle reports. Caller is responsible for having set the
    registry flag ON (the driver's `main` does this) — the producer only
    records dead-ends when `LIQUID_DEAD_END_REGISTRY=1`.
    """
    if transport == "fake":
        parent_id = seed_perfect_parent_fake(engine)
    else:
        # Live parent: a real composed LINEAR run (signature extracted live).
        parent_id, _, _ = compose_and_run_with_topology(
            _TASK, LINEAR, engine=engine, llm_factory=seams["llm_factory"]
        )
    reports = []
    for i in range(1, cycles + 1):
        reports.append(
            run_cycle(
                engine,
                parent_id,
                i,
                transport=transport,
                grader=grader,
                seams=seams,
                repo_path=repo_path,
            )
        )
    return reports


# ---------------------------------------------------------------------------
# CLI.
# ---------------------------------------------------------------------------


def _print_cycle(report: CycleReport) -> None:
    print(f"--- cycle {report.index} ---")
    print(f"  suggestions:        {report.suggested}")
    print(
        f"  pruned as dead-end: {len(report.pruned_dead)} "
        f"{report.pruned_dead if report.pruned_dead else ''}"
    )
    print(f"  applied (produced): {len(report.applied)} {report.applied}")
    print(f"  confirmed dead-ends now (min_dead_count=2): {report.dead_set_size_after}")
    print()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cycles", type=int, default=3,
        help="Number of produce->prune cycles to run (default: 3).",
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Print the plan (transport, cycles, candidate set) and exit "
             "without composing/recording anything.",
    )
    parser.add_argument(
        "--db", default=None,
        help="SQLAlchemy DB URL (e.g. sqlite:///path.db). Default: a temp "
             "file DB created fresh for this run.",
    )
    parser.add_argument(
        "--transport", choices=["fake", "agent-sdk", "claude-cli"],
        default="fake",
        help="fake (default, OFFLINE, zero spend) drives the producer with a "
             "stub factory + scripted grader. agent-sdk / claude-cli build "
             "the real bridge seams and grade via grade_refactor — LIVE, "
             "spends budget, REQUIRES --repo.",
    )
    parser.add_argument(
        "--repo", default=None,
        help="Target repo path for the LIVE transports' real grader "
             "(apply diff + grade_refactor). Required for agent-sdk / "
             "claude-cli; ignored for fake.",
    )
    args = parser.parse_args(argv)

    # THE WHOLE POINT: the dead-end registry produce->prune loop only fires
    # when the registry flag is ON. Without it the producer records no rows
    # and the consumer (`filter_proposals`) is the identity function.
    os.environ[DEAD_END_REGISTRY_ENV] = "1"

    db_url = args.db
    if db_url is None:
        db_path = os.path.join(
            tempfile.mkdtemp(prefix="dead_end_evolve_"), "corpus.db"
        )
        db_url = f"sqlite:///{db_path}"

    print("=" * 72)
    print("DEAD-END REGISTRY produce->prune LIVE DRIVER")
    print(f"  transport: {args.transport}   cycles: {args.cycles}")
    print(f"  registry flag {DEAD_END_REGISTRY_ENV}=1 (produce+prune enabled)")
    print(f"  db: {db_url}")
    if args.transport == "fake":
        print("  fake transport -> OFFLINE, zero API spend "
              "(stub factory + scripted grader)")
    else:
        print(f"  LIVE transport -> real model calls; grading repo: {args.repo}")
    print("=" * 72)
    print()

    if args.transport in ("agent-sdk", "claude-cli") and not args.repo:
        print("ERROR: the live transports (agent-sdk / claude-cli) require "
              "--repo PATH for the real grader (apply diff + grade_refactor).")
        return 2

    candidates = candidate_suggestions()
    print(f"candidate mutations per cycle: {len(candidates)}")
    for c in candidates:
        mutant = apply_suggestion_to_topology(LINEAR, c)
        tag = "  [scripted-FAIL in fake mode]" if _is_dead_suggestion(c) else ""
        print(f"  {c['kind']} {c['src']}->{c['dst']}={c['pattern']} "
              f"-> mutant_hash={topology_structural_hash(mutant)}{tag}")
    print()

    if args.dry_run:
        print("dry-run: no composition, no recording. Exiting.")
        return 0

    engine = make_engine(db_url)
    create_all(engine)
    seed_talents_into(engine)

    seams = None
    if args.transport == "agent-sdk":
        from liquid_org.composition.bridge import build_agent_sdk_seams
        seams = build_agent_sdk_seams("opus")
    elif args.transport == "claude-cli":
        from liquid_org.composition.bridge import build_claude_code_seams
        seams = build_claude_code_seams("opus")

    reports = run_loop(
        engine,
        cycles=args.cycles,
        transport=args.transport,
        seams=seams,
        repo_path=args.repo,
    )

    for report in reports:
        _print_cycle(report)

    # ---- final PRUNE verification -------------------------------------
    # A dead-end is only CONFIRMED at the END of the cycle that pushes its
    # dead_count to min_dead_count. So a run whose LAST in-loop cycle is the
    # one that confirms it (e.g. --cycles 2) records the produce but never
    # reaches a later cycle's generate->prune step. Re-propose the candidates
    # ONE more time here — the exact STAGE-1 check the next generate would do
    # — so produce+prune is demonstrated regardless of cycle count.
    final_pruned, final_kept = _final_prune_check(engine)
    print("--- final prune check (re-propose the candidate set) ---")
    print(f"  pruned as dead-end: {len(final_pruned)} {final_pruned}")
    print(f"  kept (live):        {len(final_kept)} {final_kept}")
    print()

    # ---- summary -------------------------------------------------------
    final_dead = len(load_dead_ends(engine, _TASK_CLASS, min_dead_count=2))
    in_loop_pruned = sum(len(r.pruned_dead) for r in reports)
    total_pruned = in_loop_pruned + len(final_pruned)
    print("=" * 72)
    print("SUMMARY")
    print(f"  registry grew to {final_dead} confirmed dead-end(s) "
          f"(min_dead_count=2)")
    print(f"  {in_loop_pruned} proposal(s) pruned in-loop across "
          f"{len(reports)} cycles; {len(final_pruned)} pruned in the final "
          f"prune check")
    # PRODUCE = a dead-end was registered; PRUNE = the re-proposed dead
    # mutant is dropped by filter_proposals (in-loop OR the final check).
    produced_then_pruned = final_dead > 0 and total_pruned > 0
    print(f"  PRODUCE+PRUNE demonstrated: "
          f"{'YES' if produced_then_pruned else 'NO'}")
    print("=" * 72)
    return 0 if produced_then_pruned else 1


def _final_prune_check(engine) -> tuple[list[str], list[str]]:
    """Re-propose the candidate set through `filter_proposals` (STAGE-1)
    once more after the cycles complete and report (pruned-as-dead hashes,
    surviving live hashes). This is the consumer-side proof that a
    just-confirmed dead-end IS dropped on the very next generate, even when
    the confirming failure happened in the run's final cycle."""
    proposals = [_make_proposal(s) for s in candidate_suggestions()]
    result = filter_proposals(
        proposals,
        engine=engine,
        task_class=_TASK_CLASS,
        parent_topology=LINEAR,
    )
    pruned = [d.mutant_topology_hash for d in result.log if d.reason == "dead_end"]
    kept = [topology_structural_hash(p.topology) for p in result.survivors]
    return pruned, kept


if __name__ == "__main__":
    sys.exit(main())
