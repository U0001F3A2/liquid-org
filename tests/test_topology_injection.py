"""v1.5 (self-dev) Cycle 2 — compose_and_run_with_topology.

The injection point that lets a caller-supplied (machine-mutated)
topology actually execute, bypassing the matcher/picker, and persist
its full structure so it's reusable afterward. Driven with stub LLM
callers (no live API) exactly like the existing orchestrator suite.
"""

from __future__ import annotations

import sqlalchemy as sa

from liquid_org.orchestrator import (
    _load_reusable_graph,
    _load_talent_pool,
    compose_and_run_with_topology,
)
from liquid_org.orgs.schema import org_edges, org_graphs, org_nodes
from liquid_org.orgs.seeds import (
    LINEAR,
    SeedEdge,
    SeedTopology,
    topology_to_dict,
)
from liquid_org.store.db import create_all, make_engine
from liquid_org.talents.seeds import seed_talents_into


def _seeded_engine():
    e = make_engine("sqlite:///:memory:")
    create_all(e)
    seed_talents_into(e)
    return e


def _runnable_mutant() -> SeedTopology:
    """LINEAR with reader->proposer flipped handoff->broadcast.

    'broadcast' stays in the DAG compiler's ordering set (unlike
    'feedback', which would drop out, leave reader unconstrained, and
    non-deterministically create a fan-in the reducer-less OrgState
    can't handle). So this mutant routes to the general DAG compiler
    (novel name) and compiles to a clean, deterministic chain.
    """
    new_edges = tuple(
        SeedEdge(e.src, e.dst, "broadcast")
        if (e.src, e.dst) == ("reader", "proposer")
        else e
        for e in LINEAR.edges
    )
    return SeedTopology(
        name="linear~edge:reader->proposer=broadcast",
        description=LINEAR.description + " ~ mutant",
        slots=LINEAR.slots,
        edges=new_edges,
    )


def _unrunnable_mutant() -> SeedTopology:
    """A handoff CYCLE: reader -> proposer -> reader.

    The DAG compiler topologically sorts handoff/broadcast edges; a cycle
    among them has no valid run order, so compile_dag_org raises ValueError.
    This is a GENUINELY unrunnable mutant.

    (Before the DAG reducer fix this fixture was a diamond fan-in that raised
    InvalidUpdateError only because the DAG state lacked message/artifact
    reducers — but that was a BUG: fan-in is a supported topology
    [PARALLEL_FAN_IN, ADVERSARIAL_TRIANGLE are first-class seeds], so a fan-in
    mutant must RUN and be judged on merit, not crash. A cyclic handoff graph
    is unrunnable for a legitimate reason.) Cycle 3's run-and-judge gate
    relies on such mutants surfacing an error rather than silently corrupting
    state.
    """
    return SeedTopology(
        name="cyclic-handoff-mutant",
        description="reader and proposer hand off to each other (cycle)",
        slots=LINEAR.slots,
        edges=(
            SeedEdge("reader", "proposer", "handoff"),
            SeedEdge("proposer", "reader", "handoff"),
        ),
    )


def _stub_factory(member):
    def caller(prompt: str, *, max_tokens: int = 2048, **kwargs) -> str:
        return f"output from {member['id']}"

    caller.model = "stub"
    return caller


def _sig() -> dict:
    return {
        "embedding": "refactor a module",
        "tool_requirements": ["pytest"],
        "decision_depth": "one-shot",
        "output_modality": "code-patch",
    }


def test_runs_and_persists_mutant_then_rehydrates():
    # The headline cycle-2 guarantee: a machine-mutated topology runs
    # end-to-end, persists its full structure, and is reusable.
    engine = _seeded_engine()
    mutant = _runnable_mutant()
    gid, state, sig = compose_and_run_with_topology(
        "refactor the auth module",
        mutant,
        engine=engine,
        llm_factory=_stub_factory,
        signature=_sig(),  # precomputed -> no extract_signature LLM call
    )
    assert gid.startswith("g-")

    # Persisted runtime_config carries the full mutant structure.
    with engine.connect() as conn:
        rc = conn.execute(
            sa.select(org_graphs.c.runtime_config).where(
                org_graphs.c.id == gid
            )
        ).scalar_one()
    assert rc["topology"] == mutant.name
    assert rc["topology_struct"] == topology_to_dict(mutant)

    # The mutant's edges were persisted with the flipped pattern.
    with engine.connect() as conn:
        edges = conn.execute(
            sa.select(
                org_edges.c.src_node_label,
                org_edges.c.dst_node_label,
                org_edges.c.comm_pattern,
            ).where(org_edges.c.graph_id == gid)
        ).all()
    flipped = {
        (e.src_node_label, e.dst_node_label): e.comm_pattern for e in edges
    }
    assert flipped[("reader", "proposer")] == "broadcast"

    # And it rehydrates for reuse (cycle-1 persistence + cycle-2 run
    # working together).
    pool = _load_talent_pool(engine)
    result = _load_reusable_graph(engine, gid, pool)
    assert result is not None
    assert result[0] == mutant


def test_unrunnable_mutant_surfaces_error_not_silent_corruption():
    # Not every mutation compiles to a runnable graph. A handoff-CYCLE mutant
    # has no valid topological order, so the DAG compiler raises ValueError
    # rather than silently corrupting state. Cycle 3's run-and-judge gate
    # relies on this: a mutant that can't run must be detectably rejected,
    # never quietly promoted.
    engine = _seeded_engine()
    # Specific exception, not bare Exception — a broad catch would pass on any
    # error and mask "compiler correctly rejected the cycle" vs "something
    # else blew up" (expert test review nit).
    import pytest

    with pytest.raises(ValueError, match="cycle"):
        compose_and_run_with_topology(
            "task", _unrunnable_mutant(), engine=engine,
            llm_factory=_stub_factory, signature=_sig(),
        )


def test_force_general_reroutes_off_native_compiler():
    # v1.5 cycle 4: behaviorally prove the force_general selector
    # bypasses name-based dispatch. A topology NAMED "linear" but with a
    # non-handoff (broadcast) edge violates the linear compiler's
    # all-handoff rule -> raises on the native compiler; the general DAG
    # compiler accepts it -> runs. So the SAME topology must raise
    # without force_general and run with it.
    import pytest

    engine = _seeded_engine()
    illegal_linear = SeedTopology(
        name="linear",  # routes to the hand-coded linear compiler...
        description="linear-named but carries a non-handoff edge",
        slots=LINEAR.slots,
        edges=(
            SeedEdge("reader", "proposer", "broadcast"),  # ...which forbids this
            SeedEdge("proposer", "runner", "handoff"),
            SeedEdge("runner", "auditor", "handoff"),
        ),
    )
    with pytest.raises(ValueError, match="handoff"):
        compose_and_run_with_topology(
            "task", illegal_linear, engine=engine,
            llm_factory=_stub_factory, signature=_sig(),
        )
    # Same topology, force_general=True -> general DAG compiler -> runs.
    gid, _, _ = compose_and_run_with_topology(
        "task", illegal_linear, engine=engine,
        llm_factory=_stub_factory, signature=_sig(),
        force_general=True,
    )
    assert gid.startswith("g-")


def test_explicit_members_are_used():
    engine = _seeded_engine()
    pool = _load_talent_pool(engine)
    by_id = {t["id"]: t for t in pool}
    members = {
        "reader": by_id["t-code-reader"],
        "proposer": by_id["t-refactor-proposer"],
        "runner": by_id["t-test-runner"],
        "auditor": by_id["t-lint-auditor"],
    }
    gid, _, _ = compose_and_run_with_topology(
        "task", LINEAR, engine=engine,
        members=members, llm_factory=_stub_factory, signature=_sig(),
    )
    with engine.connect() as conn:
        node_talents = conn.execute(
            sa.select(org_nodes.c.node_label, org_nodes.c.talent_id).where(
                org_nodes.c.graph_id == gid
            )
        ).all()
    assigned = {n.node_label: n.talent_id for n in node_talents}
    assert assigned["reader"] == "t-code-reader"


def test_parent_graph_id_recorded_for_lineage():
    engine = _seeded_engine()
    # First graph (the "parent").
    parent_id, _, _ = compose_and_run_with_topology(
        "parent task", LINEAR, engine=engine,
        llm_factory=_stub_factory, signature=_sig(),
    )
    # Mutant derived from it, lineage pointer set.
    mutant = _runnable_mutant()
    child_id, _, _ = compose_and_run_with_topology(
        "child task", mutant, engine=engine,
        llm_factory=_stub_factory, signature=_sig(),
        parent_graph_id=parent_id,
    )
    with engine.connect() as conn:
        parent_ptr = conn.execute(
            sa.select(org_graphs.c.parent_graph_id).where(
                org_graphs.c.id == child_id
            )
        ).scalar_one()
    assert parent_ptr == parent_id


def test_auto_assign_raises_when_pool_missing_role():
    import pytest

    engine = _seeded_engine()
    bad = SeedTopology(
        name="needs-a-ghost",
        description="references a role no seed talent fills",
        slots=(LINEAR.slots[0], type(LINEAR.slots[0])("ghost", "nonexistent-role")),
        edges=(),
    )
    with pytest.raises(ValueError, match="no member for role"):
        compose_and_run_with_topology(
            "task", bad, engine=engine,
            llm_factory=_stub_factory, signature=_sig(),
        )
