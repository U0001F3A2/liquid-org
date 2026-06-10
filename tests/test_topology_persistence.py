"""v1.5 (self-dev) Cycle 1 — full-topology-structure persistence.

Before v1.5 a composed graph persisted only its topology NAME, and
reuse resolved that name against the frozen SEED_TOPOLOGIES tuple. A
machine-mutated topology (novel name) was therefore dropped by the
reuse drift-guard — the system "forgot" every mutation. These tests
lock in the fix: graphs persist their full structure and rehydrate
regardless of whether the name is known in code, with a legacy
fallback for pre-v1.5 rows.
"""

from __future__ import annotations

from liquid_org.orchestrator import (
    _load_reusable_graph,
    _load_talent_pool,
    _resolve_topology,
)
from liquid_org.orgs.schema import org_graphs, org_nodes
from liquid_org.orgs.seeds import (
    LINEAR,
    SeedEdge,
    SeedTopology,
    topology_from_dict,
    topology_to_dict,
)
from liquid_org.store.db import create_all, make_engine
from liquid_org.talents.seeds import seed_talents_into


def _mutant_of_linear() -> SeedTopology:
    """LINEAR with the reader->proposer edge flipped to 'feedback' and
    a novel name that is NOT in SEED_TOPOLOGIES."""
    new_edges = tuple(
        SeedEdge(e.src, e.dst, "feedback")
        if (e.src, e.dst) == ("reader", "proposer")
        else e
        for e in LINEAR.edges
    )
    return SeedTopology(
        name="linear~edge:reader->proposer=feedback",
        description=LINEAR.description + " ~ mutant",
        slots=LINEAR.slots,
        edges=new_edges,
    )


# ---------------------------------------------------------------------------
# Serializer round-trips
# ---------------------------------------------------------------------------


def test_topology_dict_round_trip_seed():
    assert topology_from_dict(topology_to_dict(LINEAR)) == LINEAR


def test_topology_dict_round_trip_mutant():
    mutant = _mutant_of_linear()
    assert topology_from_dict(topology_to_dict(mutant)) == mutant


def test_topology_to_dict_is_json_safe():
    import json

    blob = json.dumps(topology_to_dict(_mutant_of_linear()))
    assert "feedback" in blob


# ---------------------------------------------------------------------------
# _resolve_topology: struct preferred, name fallback
# ---------------------------------------------------------------------------


def test_resolve_prefers_struct_over_unknown_name():
    mutant = _mutant_of_linear()
    rc = {
        "topology": mutant.name,  # NOT in SEED_TOPOLOGIES
        "topology_struct": topology_to_dict(mutant),
    }
    resolved = _resolve_topology(rc)
    assert resolved == mutant


def test_resolve_falls_back_to_name_when_struct_absent():
    # Legacy (pre-v1.5) row: only a known name, no struct.
    resolved = _resolve_topology({"topology": "linear"})
    assert resolved == LINEAR


def test_resolve_malformed_struct_falls_back_to_name():
    resolved = _resolve_topology(
        {"topology": "linear", "topology_struct": {"name": "x"}}  # missing slots/edges
    )
    assert resolved == LINEAR


def test_resolve_returns_none_when_both_absent():
    assert _resolve_topology({"topology": "does-not-exist"}) is None
    assert _resolve_topology({}) is None


# ---------------------------------------------------------------------------
# End-to-end: the system no longer forgets mutants
# ---------------------------------------------------------------------------


def _seeded_engine():
    e = make_engine("sqlite:///:memory:")
    create_all(e)
    seed_talents_into(e)
    return e


def _insert_graph_with_struct(engine, *, graph_id, topology, members):
    with engine.begin() as conn:
        conn.execute(
            org_graphs.insert().values(
                id=graph_id,
                task_signature_v2={"decision_depth": "one-shot"},
                runtime_config={
                    "runtime": "langgraph",
                    "topology": topology.name,
                    "topology_struct": topology_to_dict(topology),
                },
            )
        )
        for ordinal, (label, talent_id) in enumerate(members.items()):
            conn.execute(
                org_nodes.insert().values(
                    graph_id=graph_id,
                    talent_id=talent_id,
                    node_label=label,
                    ordinal=ordinal,
                )
            )


def test_load_reusable_graph_rehydrates_a_mutant():
    # The headline guarantee: a graph that ran a machine-mutated
    # topology (novel name) is faithfully reconstructed for reuse —
    # the pre-v1.5 name-only path would have dropped it.
    engine = _seeded_engine()
    mutant = _mutant_of_linear()
    members = {
        "reader": "t-code-reader",
        "proposer": "t-refactor-proposer",
        "runner": "t-test-runner",
        "auditor": "t-lint-auditor",
    }
    _insert_graph_with_struct(
        engine, graph_id="g-mutant", topology=mutant, members=members,
    )
    pool = _load_talent_pool(engine)
    result = _load_reusable_graph(engine, "g-mutant", pool)
    assert result is not None, "mutant topology should rehydrate from struct"
    rehydrated_topology, rehydrated_members = result
    assert rehydrated_topology == mutant
    assert set(rehydrated_members.keys()) == set(members.keys())


def test_legacy_graph_without_struct_still_reuses_by_name():
    # Back-compat: a pre-v1.5 row (no struct) with a KNOWN seed name
    # still rehydrates via the name fallback.
    engine = _seeded_engine()
    members = {
        "reader": "t-code-reader",
        "proposer": "t-refactor-proposer",
        "runner": "t-test-runner",
        "auditor": "t-lint-auditor",
    }
    with engine.begin() as conn:
        conn.execute(
            org_graphs.insert().values(
                id="g-legacy",
                task_signature_v2={"decision_depth": "one-shot"},
                runtime_config={"runtime": "langgraph", "topology": "linear"},
            )
        )
        for ordinal, (label, talent_id) in enumerate(members.items()):
            conn.execute(
                org_nodes.insert().values(
                    graph_id="g-legacy", talent_id=talent_id,
                    node_label=label, ordinal=ordinal,
                )
            )
    pool = _load_talent_pool(engine)
    result = _load_reusable_graph(engine, "g-legacy", pool)
    assert result is not None
    assert result[0] == LINEAR
