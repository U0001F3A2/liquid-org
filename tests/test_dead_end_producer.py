"""v1.5 AutoScientists-import-2 — DEAD-END REGISTRY PRODUCER wiring.

The registry shipped its consumer (`_fetch_candidates` drop) and recorder
(`_compute_dead_end_signature` + `_maybe_record_dead_end`) halves, but NO
live caller threaded the mutation provenance, so the producer was dormant:
a FAILED mutant left no dead-end row because nothing built the
`extra_metadata` the recorder reads.

These tests prove the producer is now wired end-to-end through the two
live seams:

  1. `compose_and_run_with_topology(mutation_metadata=..., grader_result=...)`
     — the run+persist entry records the mutant's outcome with provenance.
  2. `empirical_apply(..., mutant_grader=...)` — the empirical-apply driver
     mutates a parent, runs the mutant, grades it, and records with
     provenance built ONLY when `dead_end_registry_enabled()`.

Contract proven per case:
  - flag ON  + FAILED mutant      -> a dead_end_registry row IS written,
                                     keyed by the right signature.
  - flag ON  + SUCCESSFUL mutant  -> NO dead_end_registry row.
  - flag OFF                      -> NO row AND NO `mutation_signature`
                                     in raw_outcome (byte-identical to a
                                     build without the registry).
  - the producer threads the EXACT keys the recorder reads
    (mutation_op / parent_topology_hash / mutant_topology_hash).

Stub LLM callers + an in-memory DB; no live API, no wall clock (an ISO
`now` is injected so the dead-end timestamps are deterministic).
"""

from __future__ import annotations

import sqlalchemy as sa

from liquid_org.composition.topology_apply import (
    ApplyStatus,
    apply_suggestion_to_topology,
    empirical_apply,
)
from liquid_org.eval.grader import GraderResult
from liquid_org.feedback.dead_end_registry import (
    DEAD_END_REGISTRY_ENV,
    failing_axis,
    load_dead_ends,
    mutation_signature,
    topology_structural_hash,
)
from liquid_org.feedback.recorder import record_outcome_for_graph
from liquid_org.orchestrator import compose_and_run_with_topology
from liquid_org.orgs.schema import org_graphs
from liquid_org.orgs.seeds import LINEAR
from liquid_org.store.db import create_all, make_engine
from liquid_org.talents.seeds import seed_talents_into

_NOW = "2026-06-03T00:00:00+00:00"

_RUNNABLE_SWAP = {
    "kind": "swap_edge_pattern",
    "src": "reader",
    "dst": "proposer",
    "pattern": "broadcast",
}


# ---------------------------------------------------------------------------
# Fixtures / stubs
# ---------------------------------------------------------------------------


def _seeded_engine():
    e = make_engine("sqlite:///:memory:")
    create_all(e)
    seed_talents_into(e)
    return e


def _stub_factory(member):
    def caller(prompt: str, *, max_tokens: int = 2048, **kwargs) -> str:
        return f"output from {member['id']}"

    caller.model = "stub"
    return caller


def _sig() -> dict:
    return {
        "embedding": "task",
        "tool_requirements": ["pytest"],
        "decision_depth": "one-shot",
        "output_modality": "code-patch",
    }


def _failing_grade() -> GraderResult:
    """A genuinely-failing mutant: ruff fails -> ruff axis 0.0 ->
    composite < 1.0 -> a real failure on the ruff axis (the recorder's
    `failing_axis` attributes the dead-end to `ruff`)."""
    return GraderResult(
        ruff_ok=False,
        pytest_ok=True,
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


def _passing_grade() -> GraderResult:
    """A clean mutant: every axis 1.0 -> composite 1.0 -> matches the
    perfect parent -> NOT a dead-end."""
    return GraderResult(
        ruff_ok=True,
        pytest_ok=True,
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


def _seed_perfect_parent(engine) -> str:
    """Run a baseline LINEAR graph and record it with composite=1.0 so a
    failing mutant child is unambiguously below its parent."""
    gid, _, _ = compose_and_run_with_topology(
        "refactor the auth module",
        LINEAR,
        engine=engine,
        llm_factory=_stub_factory,
        signature=_sig(),
    )
    record_outcome_for_graph(
        gid,
        _passing_grade(),
        task_class="code_refactor",
        engine=engine,
        now=None,
    )
    return gid


# ---------------------------------------------------------------------------
# Seam 1 — compose_and_run_with_topology(mutation_metadata=, grader_result=)
# ---------------------------------------------------------------------------


def test_compose_with_topology_flag_on_failed_mutant_writes_dead_end(monkeypatch):
    monkeypatch.setenv(DEAD_END_REGISTRY_ENV, "1")
    engine = _seeded_engine()
    parent_id = _seed_perfect_parent(engine)

    mutant = apply_suggestion_to_topology(LINEAR, _RUNNABLE_SWAP)
    assert mutant is not None
    meta = {
        "mutation_op": "swap_edge_pattern",
        "parent_topology_hash": topology_structural_hash(LINEAR),
        "mutant_topology_hash": topology_structural_hash(mutant),
    }

    gid, _, _ = compose_and_run_with_topology(
        "refactor the auth module",
        mutant,
        engine=engine,
        llm_factory=_stub_factory,
        signature=_sig(),
        parent_graph_id=parent_id,
        force_general=True,
        mutation_metadata=meta,
        grader_result=_failing_grade(),
        task_class="code_refactor",
        now=_NOW,
    )

    # The producer threaded provenance -> the recorder computed the
    # signature, persisted it into raw_outcome, AND wrote a dead-end row.
    raw = _raw_outcome(engine, gid)
    expected_sig = mutation_signature(
        operator="swap_edge_pattern",
        parent_topology_hash=meta["parent_topology_hash"],
        mutant_topology_hash=meta["mutant_topology_hash"],
        failing_axis=failing_axis(raw["axes"]),
    )
    assert raw["mutation_signature"] == expected_sig
    assert expected_sig in load_dead_ends(
        engine, "code_refactor", min_dead_count=1
    )


def test_compose_with_topology_flag_on_successful_mutant_no_dead_end(monkeypatch):
    monkeypatch.setenv(DEAD_END_REGISTRY_ENV, "1")
    engine = _seeded_engine()
    parent_id = _seed_perfect_parent(engine)
    mutant = apply_suggestion_to_topology(LINEAR, _RUNNABLE_SWAP)
    meta = {
        "mutation_op": "swap_edge_pattern",
        "parent_topology_hash": topology_structural_hash(LINEAR),
        "mutant_topology_hash": topology_structural_hash(mutant),
    }

    compose_and_run_with_topology(
        "refactor the auth module", mutant, engine=engine,
        llm_factory=_stub_factory, signature=_sig(),
        parent_graph_id=parent_id, force_general=True,
        mutation_metadata=meta, grader_result=_passing_grade(),
        task_class="code_refactor", now=_NOW,
    )

    # Mutant matched its perfect parent -> NOT a dead-end.
    assert load_dead_ends(engine, "code_refactor", min_dead_count=1) == set()


def test_compose_with_topology_flag_off_byte_identical(monkeypatch):
    """Flag OFF: even with a producer threading mutation_metadata +
    a failing grade, NO mutation_signature lands in raw_outcome and NO
    registry row is written -> byte-identical to main."""
    monkeypatch.delenv(DEAD_END_REGISTRY_ENV, raising=False)
    engine = _seeded_engine()
    parent_id = _seed_perfect_parent(engine)
    mutant = apply_suggestion_to_topology(LINEAR, _RUNNABLE_SWAP)
    meta = {
        "mutation_op": "swap_edge_pattern",
        "parent_topology_hash": topology_structural_hash(LINEAR),
        "mutant_topology_hash": topology_structural_hash(mutant),
    }

    gid, _, _ = compose_and_run_with_topology(
        "refactor the auth module", mutant, engine=engine,
        llm_factory=_stub_factory, signature=_sig(),
        parent_graph_id=parent_id, force_general=True,
        mutation_metadata=meta, grader_result=_failing_grade(),
        task_class="code_refactor", now=_NOW,
    )

    raw = _raw_outcome(engine, gid)
    assert "mutation_signature" not in raw
    assert load_dead_ends(engine, "code_refactor", min_dead_count=1) == set()


def test_compose_with_topology_no_metadata_is_no_op(monkeypatch):
    """The default path (no mutation_metadata) makes NO recorder call —
    the run+persist entry stays byte-identical for every non-mutant
    caller even with the flag ON."""
    monkeypatch.setenv(DEAD_END_REGISTRY_ENV, "1")
    engine = _seeded_engine()
    gid, _, _ = compose_and_run_with_topology(
        "refactor the auth module", LINEAR, engine=engine,
        llm_factory=_stub_factory, signature=_sig(),
    )
    # No outcome recorded -> raw_outcome stays NULL (compose only persists
    # structure; grading is the caller's job).
    assert _raw_outcome(engine, gid) is None
    assert load_dead_ends(engine, "code_refactor", min_dead_count=1) == set()


# ---------------------------------------------------------------------------
# Seam 2 — empirical_apply driver (mutate -> run -> grade -> record)
# ---------------------------------------------------------------------------


class _SeqEvaluator:
    def __init__(self, base_score: float, mutant_score: float, samples: int):
        self._scores = [base_score] * samples + [mutant_score] * samples
        self._i = 0

    def __call__(self, gid: str, state: dict) -> float:
        s = self._scores[self._i]
        self._i += 1
        return s


def _captured_grader(grade: GraderResult, sink: list):
    """A mutant_grader that records the (gid, state) it was handed AND
    returns a fixed grade — lets a test assert the producer graded the
    mutant's REAL run."""

    def grader(gid: str, state: dict) -> GraderResult:
        sink.append((gid, state))
        return grade

    return grader


def test_empirical_apply_flag_on_rejected_mutant_writes_dead_end(monkeypatch):
    monkeypatch.setenv(DEAD_END_REGISTRY_ENV, "1")
    engine = _seeded_engine()
    parent_id = _seed_perfect_parent(engine)

    seen: list = []
    result = empirical_apply(
        engine, _RUNNABLE_SWAP,
        base_topology=LINEAR, task="refactor the auth module",
        evaluator=_SeqEvaluator(0.9, 0.3, samples=2), samples=2,
        llm_factory=_stub_factory, signature=_sig(),
        parent_graph_id=parent_id,
        mutant_grader=_captured_grader(_failing_grade(), seen),
        task_class="code_refactor", now=_NOW,
    )
    # Mutant lost the empirical comparison -> REJECTED.
    assert result.status is ApplyStatus.REJECTED

    # Producer graded the mutant's REAL run (its surfaced graph id).
    assert len(seen) == 1
    assert seen[0][0] == result.mutant_graph_id

    # Provenance reached the recorder -> dead-end row written with the
    # signature derived from the suggestion's operator + the structural
    # hashes of base + applied mutant.
    mutant = apply_suggestion_to_topology(LINEAR, _RUNNABLE_SWAP)
    raw = _raw_outcome(engine, result.mutant_graph_id)
    expected_sig = mutation_signature(
        operator="swap_edge_pattern",
        parent_topology_hash=topology_structural_hash(LINEAR),
        mutant_topology_hash=topology_structural_hash(mutant),
        failing_axis=failing_axis(raw["axes"]),
    )
    assert raw["mutation_signature"] == expected_sig
    assert expected_sig in load_dead_ends(
        engine, "code_refactor", min_dead_count=1
    )


def test_empirical_apply_flag_on_kept_mutant_no_dead_end(monkeypatch):
    monkeypatch.setenv(DEAD_END_REGISTRY_ENV, "1")
    engine = _seeded_engine()
    parent_id = _seed_perfect_parent(engine)

    result = empirical_apply(
        engine, _RUNNABLE_SWAP,
        base_topology=LINEAR, task="refactor the auth module",
        evaluator=_SeqEvaluator(0.3, 0.9, samples=2), samples=2,
        llm_factory=_stub_factory, signature=_sig(),
        parent_graph_id=parent_id,
        mutant_grader=_captured_grader(_passing_grade(), []),
        task_class="code_refactor", now=_NOW,
    )
    # Mutant won the empirical comparison AND graded clean -> kept, no row.
    assert result.kept is True
    assert load_dead_ends(engine, "code_refactor", min_dead_count=1) == set()


def test_empirical_apply_flag_off_byte_identical(monkeypatch):
    """Flag OFF: the driver builds NO mutation_metadata, so even with a
    mutant_grader supplied NOTHING is threaded to the recorder — no row,
    and the rejected mutant's raw_outcome carries no signature (it is not
    recorded at all on this path)."""
    monkeypatch.delenv(DEAD_END_REGISTRY_ENV, raising=False)
    engine = _seeded_engine()
    parent_id = _seed_perfect_parent(engine)

    seen: list = []
    result = empirical_apply(
        engine, _RUNNABLE_SWAP,
        base_topology=LINEAR, task="refactor the auth module",
        evaluator=_SeqEvaluator(0.9, 0.3, samples=2), samples=2,
        llm_factory=_stub_factory, signature=_sig(),
        parent_graph_id=parent_id,
        mutant_grader=_captured_grader(_failing_grade(), seen),
        task_class="code_refactor", now=_NOW,
    )
    assert result.status is ApplyStatus.REJECTED
    # Flag off -> provenance is None -> the grader is never even consulted
    # and no recorder call is made for the dead-end producer.
    assert seen == []
    assert _raw_outcome(engine, result.mutant_graph_id) is None
    assert load_dead_ends(engine, "code_refactor", min_dead_count=1) == set()


def test_empirical_apply_threads_exact_provenance_keys(monkeypatch):
    """Producer->recorder contract: the dict the driver builds carries the
    EXACT keys `_compute_dead_end_signature` reads (mutation_op /
    parent_topology_hash / mutant_topology_hash) with the right values."""
    monkeypatch.setenv(DEAD_END_REGISTRY_ENV, "1")

    from liquid_org.composition.topology_apply import _build_mutation_metadata

    mutant = apply_suggestion_to_topology(LINEAR, _RUNNABLE_SWAP)
    meta = _build_mutation_metadata(
        suggestion=_RUNNABLE_SWAP, base_topology=LINEAR, mutant=mutant
    )
    assert meta == {
        "mutation_op": "swap_edge_pattern",
        "parent_topology_hash": topology_structural_hash(LINEAR),
        "mutant_topology_hash": topology_structural_hash(mutant),
    }

    # And the recorder's signature-computer accepts exactly this dict.
    from liquid_org.feedback.recorder.persistence import (
        _compute_dead_end_signature,
    )

    sig = _compute_dead_end_signature(
        raw_axes={"composite": 0.0, "ruff": 0.0, "pytest": 1.0, "ast": 1.0},
        extra_metadata=meta,
    )
    assert sig is not None


def test_empirical_apply_builds_no_metadata_when_flag_off(monkeypatch):
    monkeypatch.delenv(DEAD_END_REGISTRY_ENV, raising=False)
    from liquid_org.composition.topology_apply import _build_mutation_metadata

    mutant = apply_suggestion_to_topology(LINEAR, _RUNNABLE_SWAP)
    assert (
        _build_mutation_metadata(
            suggestion=_RUNNABLE_SWAP, base_topology=LINEAR, mutant=mutant
        )
        is None
    )


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _raw_outcome(engine, gid):
    with engine.connect() as conn:
        return conn.execute(
            sa.select(org_graphs.c.raw_outcome).where(org_graphs.c.id == gid)
        ).scalar_one()
