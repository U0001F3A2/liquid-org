"""v1.5 (self-dev) Cycle 3 — empirical topology-apply driver.

Turns a topology SUGGESTION into a live, evaluated topology MUTATION.
Two surfaces:

  - `apply_suggestion_to_topology(base, suggestion)` — pure,
    deterministic. Applies an add_edge / remove_edge /
    swap_edge_pattern suggestion to a base topology and returns the
    mutant SeedTopology (or None when the suggestion is invalid or a
    no-op). No LLM, no IO.

  - `empirical_apply(...)` — the gate. Applies the suggestion, RUNS
    the mutant on a task (via the cycle-2 injection point), EVALUATES
    it, and keeps it only if it beats a baseline. This is the
    'empirical run-and-judge' pass deferred since v1.3-m4 — the piece
    that makes topology promotion a real live mutation instead of
    inert bookkeeping.

Conservative-fail throughout: an invalid suggestion, a no-op, or a
mutant that won't compile/run all resolve to "not kept" rather than
raising into the caller. Not every mutation yields a runnable graph
(see cycle-2: a fan-in mutant raises in the reducer-less DAG
compiler), and silently keeping an unrunnable mutant would be the
worst outcome — so the gate must observe the failure and reject.

Gated by LIQUID_V1_5_TOPOLOGY_APPLY_ENABLED (default OFF).
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from enum import Enum
from statistics import median
from typing import TYPE_CHECKING

from liquid_org.composition.mutator import _VALID_EDGE_PATTERNS
from liquid_org.orgs.seeds import SeedEdge, SeedTopology

if TYPE_CHECKING:
    from liquid_org.composition.reflector import TopologySuggestion

_log = logging.getLogger(__name__)


def apply_suggestion_to_topology(
    base: SeedTopology,
    suggestion: "TopologySuggestion | Mapping[str, object]",
) -> SeedTopology | None:
    """Apply a topology suggestion to `base`, returning the mutant.

    `suggestion` may be the producer's typed `TopologySuggestion` (the
    reflector's frozen dataclass) — preferred — or any Mapping with the
    same `kind/src/dst/pattern` keys (the JSON/wire seam). v1.5 cycle 6
    (type review #4): the producer already has a strong type; accept it
    directly instead of forcing callers to hand-build a dict. Any object
    exposing `to_dict()` is normalized at the boundary.

    Returns None (caller treats as "no valid mutation") when:
      - kind is unknown;
      - src/dst aren't slot labels in `base`;
      - the edge pattern is invalid (add_edge / swap_edge_pattern);
      - the operation is a no-op (add an edge that exists; swap to the
        same pattern; remove an edge that doesn't exist).
    """
    if hasattr(suggestion, "to_dict"):
        suggestion = suggestion.to_dict()
    kind = suggestion.get("kind")
    src = suggestion.get("src")
    dst = suggestion.get("dst")
    pattern = suggestion.get("pattern")

    labels = {s.label for s in base.slots}
    if src not in labels or dst not in labels:
        return None
    existing = {(e.src, e.dst): e for e in base.edges}

    if kind == "add_edge":
        if pattern not in _VALID_EDGE_PATTERNS:
            return None
        if (src, dst) in existing:
            return None  # no-op
        new_edges = (*base.edges, SeedEdge(src, dst, pattern))
        suffix = f"add:{src}->{dst}={pattern}"
    elif kind == "remove_edge":
        if (src, dst) not in existing:
            return None  # no-op
        new_edges = tuple(
            e for e in base.edges if (e.src, e.dst) != (src, dst)
        )
        suffix = f"rm:{src}->{dst}"
    elif kind == "swap_edge_pattern":
        if pattern not in _VALID_EDGE_PATTERNS:
            return None
        if (src, dst) not in existing:
            return None
        if existing[(src, dst)].pattern == pattern:
            return None  # no-op
        new_edges = tuple(
            SeedEdge(src, dst, pattern) if (e.src, e.dst) == (src, dst) else e
            for e in base.edges
        )
        suffix = f"swap:{src}->{dst}={pattern}"
    else:
        return None

    return SeedTopology(
        name=f"{base.name}~{suffix}",
        description=f"{base.description} ~ {suffix}",
        slots=base.slots,
        edges=new_edges,
    )


class ApplyStatus(str, Enum):
    """v1.5 cycle 4 (type-design review): the five distinct outcomes of
    an empirical-apply attempt, replacing the batch-1 `kept:bool +
    reason:str` flattening that forced tests to string-match `reason`
    and let incoherent states (`kept=False, recording_withheld=True`)
    be representable.

      - INVALID_SUGGESTION: no valid mutant (no-op / bad labels / kind).
      - BASELINE_FAILED:    the baseline run raised (can't compare).
      - MUTANT_FAILED:      the mutant run raised (e.g., unrunnable
                            fan-in). NO empirical signal exists.
      - REJECTED:           a real negative signal — mutant did not
                            beat the baseline by the margin.
      - KEPT:               mutant beat the baseline; verdict recorded.
      - KEPT_WITHHELD:      mutant beat the baseline but recording was
                            withheld pending human review (autoevolve
                            live, not human-approved).
    """

    INVALID_SUGGESTION = "invalid_suggestion"
    BASELINE_FAILED = "baseline_failed"
    MUTANT_FAILED = "mutant_failed"
    REJECTED = "rejected"
    KEPT = "kept"
    KEPT_WITHHELD = "kept_withheld"


@dataclass(frozen=True, kw_only=True)
class ApplyResult:
    """Outcome of one empirical-apply attempt. `kept` and
    `recording_withheld` are DERIVED from `status` so they can't drift
    into incoherent combinations."""

    status: ApplyStatus
    reason: str
    mutant_name: str | None = None
    mutant_graph_id: str | None = None
    mutant_score: float | None = None
    baseline_score: float | None = None
    samples: int = 0

    @property
    def kept(self) -> bool:
        return self.status in (ApplyStatus.KEPT, ApplyStatus.KEPT_WITHHELD)

    @property
    def recording_withheld(self) -> bool:
        return self.status == ApplyStatus.KEPT_WITHHELD


@dataclass(frozen=True, kw_only=True)
class _Measurement:
    """Result of the *measure* phase (run + median), separate from the
    *commit* phase (record/withhold). Splitting them was the type +
    architecture reviewers' ask."""

    ok: bool
    fail_status: ApplyStatus | None = None
    fail_reason: str = ""
    mutant_graph_id: str | None = None
    mutant_median: float | None = None
    baseline_median: float | None = None
    # v1.5 AutoScientists-import-2: the representative (final) mutant run's
    # final_state, so the commit phase can grade it for the dead-end
    # producer. None unless the mutant ran successfully.
    mutant_final_state: dict | None = None


def _measure(
    engine,
    mutant: SeedTopology,
    *,
    base_topology: SeedTopology,
    task: str,
    evaluator: Callable[[str, dict], float],
    samples: int,
    llm_factory,
    signature: dict | None,
    parent_graph_id: str | None,
) -> _Measurement:
    """Run baseline + mutant `samples` times each on the SAME task and
    the SAME (general DAG) compiler, return median scores. Baseline and
    mutant failures are distinguished (the code-review bug: batch-1
    wrapped both in one try and mislabeled a baseline failure as
    "mutant failed").
    """
    from liquid_org.orchestrator import compose_and_run_with_topology

    def _run_score(topo: SeedTopology) -> float:
        _gid, final_state, _sig = compose_and_run_with_topology(
            task, topo, engine=engine, llm_factory=llm_factory,
            signature=signature, parent_graph_id=parent_graph_id,
            force_general=True,  # base + mutant on the SAME compiler
        )
        return evaluator(_gid, final_state)

    def _run_score_with_id(topo: SeedTopology) -> tuple[str, float, dict]:
        gid, final_state, _sig = compose_and_run_with_topology(
            task, topo, engine=engine, llm_factory=llm_factory,
            signature=signature, parent_graph_id=parent_graph_id,
            force_general=True,
        )
        return gid, evaluator(gid, final_state), final_state

    try:
        baseline_scores = [_run_score(base_topology) for _ in range(samples)]
    except Exception as e:  # noqa: BLE001
        _log.warning(
            "empirical_apply: BASELINE run failed for base %s: %s: %s",
            base_topology.name, type(e).__name__, e,
        )
        return _Measurement(
            ok=False, fail_status=ApplyStatus.BASELINE_FAILED,
            fail_reason=f"baseline failed to run: {type(e).__name__}",
        )
    try:
        mutant_runs = [_run_score_with_id(mutant) for _ in range(samples)]
    except Exception as e:  # noqa: BLE001
        _log.warning(
            "empirical_apply: MUTANT run failed for %s: %s: %s",
            mutant.name, type(e).__name__, e,
        )
        return _Measurement(
            ok=False, fail_status=ApplyStatus.MUTANT_FAILED,
            fail_reason=f"mutant failed to run: {type(e).__name__}",
        )

    return _Measurement(
        ok=True,
        mutant_graph_id=mutant_runs[-1][0],
        mutant_median=median([s for _, s, _ in mutant_runs]),
        baseline_median=median(baseline_scores),
        # The final mutant run's state — graded by the commit phase for
        # the dead-end producer. `mutant_runs[-1][0]` is the matching gid.
        mutant_final_state=mutant_runs[-1][2],
    )


def _build_mutation_metadata(
    *, suggestion: dict, base_topology: SeedTopology, mutant: SeedTopology
) -> dict | None:
    """v1.5 AutoScientists-import-2 (DEAD-END PRODUCER): the mutation
    provenance the recorder's `_compute_dead_end_signature` reads —
    ``{mutation_op, parent_topology_hash, mutant_topology_hash}`` (the
    EXACT key names; verified against
    `liquid_org.feedback.recorder.persistence._compute_dead_end_signature`).

    Returns None (so the producer threads NOTHING) unless the registry
    flag is ON — keeping the flag-off path byte-identical to a build
    without the registry. `mutation_op` is the suggestion's operator
    `kind` (the operator that produced this mutant); the parent/mutant
    hashes are the structural hashes of the base + mutant topologies.
    """
    from liquid_org.feedback.dead_end_registry import (
        dead_end_registry_enabled,
        topology_structural_hash,
    )

    if not dead_end_registry_enabled():
        return None
    op = suggestion.get("kind")
    if not op:
        return None
    return {
        "mutation_op": str(op),
        "parent_topology_hash": topology_structural_hash(base_topology),
        "mutant_topology_hash": topology_structural_hash(mutant),
    }


def empirical_apply(
    engine,
    suggestion: dict,
    *,
    base_topology: SeedTopology,
    task: str,
    evaluator: Callable[[str, dict], float],
    samples: int = 3,
    min_margin: float = 0.0,
    llm_factory=None,
    signature: dict | None = None,
    parent_graph_id: str | None = None,
    record_outcome: Callable[[str, bool, float], None] | None = None,
    human_approved: bool = False,
    mutant_grader: "Callable[[str, dict], object] | None" = None,
    task_class: str = "code_refactor",
    now: str | None = None,
) -> ApplyResult:
    """Apply `suggestion` to `base_topology`, then decide whether the
    mutant is a genuine improvement via a PAIRED, same-task, same-
    compiler comparison — and keep it only if it clears a margin.

    Keep rule: run BOTH the base and the mutant `force_general=True`
    (same DAG compiler — v1.5 cycle-4 replaces the `~asis` rename hack
    with the explicit compiler selector) on the SAME `task`, `samples`
    times each; keep iff median(mutant) > median(baseline) +
    `min_margin`. Isolates the edge edit from a compiler swap (Goodhart
    Sev-1), holds the task constant (Sev-3), suppresses single-sample
    noise (compounding/drift Sev-2).

    `evaluator(graph_id, final_state) -> float`: the empirical signal.

    `record_outcome(graph_id, kept, score)`: optional callback that
    records the verdict so the matcher's axis-2 reuse + v0.5 quality
    gate include (kept) or exclude (rejected) the mutant graph.

    Gate coupling: when the self-evolution loop is live
    (`human_review_required_now`), a KEPT mutant is NOT auto-recorded
    unless `human_approved` — recording is withheld (status
    KEPT_WITHHELD) so the v1.3-m6.3 human gate stays in the loop. The
    coupling is the SHARED `human_review_required_now` helper, not a
    re-implementation (the architecture review flagged the duplication).

    `mutant_grader(graph_id, final_state) -> GraderResult` (v1.5
    AutoScientists-import-2 DEAD-END PRODUCER): grades the mutant's
    representative run so its outcome can be recorded with mutation
    provenance — the recorder then computes the mutation_signature and,
    for a FAILED mutant, UPSERTs a dead-end row. The provenance
    (`{mutation_op, parent_topology_hash, mutant_topology_hash}`) is built
    ONLY when `dead_end_registry_enabled()`; with the flag OFF NOTHING is
    threaded to the recorder and behavior is byte-identical to main. The
    record happens for BOTH outcomes — the recorder decides failure
    (composite below the parent / floor → dead-end) vs success (no row),
    so a SUCCESSFUL mutant writes no dead-end. No-op when `mutant_grader`
    is None (the matcher / existing callers stay byte-identical).
    `now` is an injectable ISO string threaded to the recorder for
    deterministic dead-end timestamps.
    """
    if samples < 1:
        samples = 1
    mutant = apply_suggestion_to_topology(base_topology, suggestion)
    if mutant is None:
        return ApplyResult(
            status=ApplyStatus.INVALID_SUGGESTION,
            reason="suggestion did not yield a valid mutant",
        )

    m = _measure(
        engine, mutant, base_topology=base_topology, task=task,
        evaluator=evaluator, samples=samples, llm_factory=llm_factory,
        signature=signature, parent_graph_id=parent_graph_id,
    )
    if not m.ok:
        return ApplyResult(
            status=m.fail_status, reason=m.fail_reason,
            mutant_name=mutant.name, samples=samples,
        )

    # v1.5 AutoScientists-import-2 (DEAD-END PRODUCER): record the
    # mutant's graded outcome with mutation provenance so the recorder
    # can index a FAILED mutant. Built flag-gated (None with the flag
    # OFF → no recorder call → byte-identical). Fires for BOTH the
    # rejected and the kept paths below; the recorder itself decides
    # whether the row is a dead-end (failure) or not (success).
    mutation_metadata = _build_mutation_metadata(
        suggestion=suggestion, base_topology=base_topology, mutant=mutant
    )
    if (
        mutation_metadata is not None
        and mutant_grader is not None
        and m.mutant_graph_id is not None
    ):
        from liquid_org.feedback.recorder import record_outcome_for_graph

        grade = mutant_grader(m.mutant_graph_id, m.mutant_final_state or {})
        record_outcome_for_graph(
            m.mutant_graph_id,
            grade,
            task_class=task_class,
            engine=engine,
            now=_iso_now(now),
            extra_metadata=mutation_metadata,
        )

    kept = m.mutant_median > m.baseline_median + min_margin
    if not kept:
        return ApplyResult(
            status=ApplyStatus.REJECTED,
            reason="mutant did not beat baseline by margin",
            mutant_name=mutant.name, mutant_graph_id=m.mutant_graph_id,
            mutant_score=m.mutant_median, baseline_score=m.baseline_median,
            samples=samples,
        )

    # Commit phase: kept. Record unless the fail-closed coupling withholds.
    from liquid_org.feedback.auto_evolve import human_review_required_now

    withhold = human_review_required_now(human_approved=human_approved)
    if record_outcome is not None and not withhold:
        record_outcome(m.mutant_graph_id, True, m.mutant_median)
    return ApplyResult(
        status=ApplyStatus.KEPT_WITHHELD if withhold else ApplyStatus.KEPT,
        reason=(
            "mutant beat baseline by margin (recording withheld: "
            "autoevolve live, human review required)" if withhold
            else "mutant beat baseline by margin"
        ),
        mutant_name=mutant.name, mutant_graph_id=m.mutant_graph_id,
        mutant_score=m.mutant_median, baseline_score=m.baseline_median,
        samples=samples,
    )


def _iso_now(now: str | None):
    """Parse an injectable ISO-8601 string to an aware datetime for the
    recorder's `now` kwarg, or None (recorder stamps its own UTC clock).
    Keeps the lib path free of a naked wall-clock read — reproducible
    callers pass an explicit ISO string."""
    if now is None:
        return None
    from datetime import datetime

    return datetime.fromisoformat(now)


__all__ = [
    "ApplyResult",
    "ApplyStatus",
    "apply_suggestion_to_topology",
    "empirical_apply",
]
