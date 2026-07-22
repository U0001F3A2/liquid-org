"""End-to-end orchestrator tests with mocked LLMs.

Covers axes 1, 2, 3:
  axis 1 — member assignment from talent pool
  axis 2 — high-score matches reuse the matched graph's exact structure
  axis 3 — decision_depth selects LINEAR (one-shot) or HUB (multi-step)
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field

import sqlalchemy as sa

from liquid_org.orchestrator import _assign_members, _fetch_candidates, compose_and_run
from liquid_org.orgs.seeds import HUB_AND_SPOKE
from liquid_org.orgs.schema import org_edges, org_graphs, org_nodes
from liquid_org.store.db import create_all, make_engine
from liquid_org.talents.seeds import SEED_TALENTS, seed_talents_into


@dataclass
class RecordingLLM:
    canned: str
    prompts: list[str] = field(default_factory=list)

    def __call__(self, prompt: str, *, max_tokens: int = 2048) -> str:
        self.prompts.append(prompt)
        return self.canned


def _signature_response(decision_depth: str = "multi-step") -> str:
    return json.dumps(
        {
            "embedding": "Refactor the authentication module for clarity.",
            "tool_requirements": ["pytest", "ruff"],
            "decision_depth": decision_depth,
            "output_modality": "code-patch",
        }
    )


def _seeded_engine():
    engine = make_engine("sqlite:///:memory:")
    create_all(engine)
    inserted = seed_talents_into(engine)
    assert inserted == 7
    return engine


def _factory_with_canned(canned_by_role: dict[str, str]):
    registry: dict[str, RecordingLLM] = {}

    def factory(talent):
        role = talent["id"].removeprefix("t-")
        rec = RecordingLLM(canned=canned_by_role.get(role, f"output:{role}"))
        registry[talent["id"]] = rec
        return rec

    return factory, registry


# ---------------------------------------------------------------------------
# Axis 3: decision_depth → topology
# ---------------------------------------------------------------------------


def test_one_shot_signature_picks_linear():
    engine = _seeded_engine()
    factory, _ = _factory_with_canned({})

    graph_id, state, _ = compose_and_run(
        "Tiny one-line tweak",
        engine=engine,
        llm_factory=factory,
        signature_client=RecordingLLM(_signature_response("one-shot")),
    )

    labels = [m["node_label"] for m in state["messages"]]
    assert labels == ["reader", "proposer", "runner", "auditor"]

    with engine.connect() as conn:
        graph = conn.execute(
            sa.select(org_graphs).where(org_graphs.c.id == graph_id)
        ).one()
    assert graph.runtime_config["topology"] == "linear"


def test_multi_step_signature_picks_hub():
    engine = _seeded_engine()
    factory, _ = _factory_with_canned({})

    graph_id, state, _ = compose_and_run(
        "Coordinate refactor across files",
        engine=engine,
        llm_factory=factory,
        signature_client=RecordingLLM(_signature_response("multi-step")),
    )

    labels = [m["node_label"] for m in state["messages"]]
    # HUB: brief, 4 spokes (any order across parallel), integrate.
    assert labels.count("planner_brief") == 1
    assert labels.count("planner_integrate") == 1
    for spoke in ("reader", "proposer", "runner", "auditor"):
        assert labels.count(spoke) == 1

    with engine.connect() as conn:
        graph = conn.execute(
            sa.select(org_graphs).where(org_graphs.c.id == graph_id)
        ).one()
        nodes = conn.execute(
            sa.select(org_nodes).where(org_nodes.c.graph_id == graph_id)
        ).all()
    assert graph.runtime_config["topology"] == "hub-and-spoke"
    # HUB has 5 slots (planner + 4 spokes), one row each.
    assert {n.node_label for n in nodes} == {"planner", "reader", "proposer", "runner", "auditor"}


# ---------------------------------------------------------------------------
# Axis 2: high-score match reuses graph; low-score falls through
# ---------------------------------------------------------------------------


def _insert_completed_graph(
    engine,
    graph_id: str,
    topology_name: str,
    members: dict[str, str],  # node_label -> talent_id
    edges: list[tuple[str, str, str]] | None = None,
):
    """Insert a graph that looks 'reusable' — has nodes and a clear topology."""
    with engine.begin() as conn:
        conn.execute(
            org_graphs.insert().values(
                id=graph_id,
                task_signature_v2={
                    "embedding": "prior task",
                    "tool_requirements": ["pytest"],
                    "decision_depth": "multi-step",
                    "output_modality": "code-patch",
                },
                runtime_config={"runtime": "langgraph", "topology": topology_name},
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
        for src, dst, pattern in edges or []:
            conn.execute(
                org_edges.insert().values(
                    graph_id=graph_id,
                    src_node_label=src,
                    dst_node_label=dst,
                    comm_pattern=pattern,
                )
            )


def test_high_score_match_reuses_graph_and_sets_parent_id():
    engine = _seeded_engine()
    _insert_completed_graph(
        engine,
        "g-prior",
        topology_name="hub-and-spoke",
        members={
            "planner": "t-planner",
            "reader": "t-code-reader",
            "proposer": "t-refactor-proposer",
            "runner": "t-test-runner",
            "auditor": "t-lint-auditor",
        },
    )
    matcher_response = json.dumps(
        {"rankings": [{"graph_id": "g-prior", "score": 0.95, "reasoning": "very similar"}]}
    )
    factory, _ = _factory_with_canned({})

    graph_id, _, _ = compose_and_run(
        "Similar to a past one",
        engine=engine,
        llm_factory=factory,
        signature_client=RecordingLLM(_signature_response("multi-step")),
        matcher_client=RecordingLLM(matcher_response),
        retrieval_threshold=0.7,
    )

    with engine.connect() as conn:
        new = conn.execute(
            sa.select(org_graphs).where(org_graphs.c.id == graph_id)
        ).one()
    # New graph is distinct from the matched one but lineage points back.
    assert graph_id != "g-prior"
    assert new.parent_graph_id == "g-prior"
    # Reused the EXACT topology of the matched graph.
    assert new.runtime_config["topology"] == "hub-and-spoke"


def test_low_score_match_falls_through_to_seed_no_parent():
    engine = _seeded_engine()
    _insert_completed_graph(
        engine,
        "g-prior",
        topology_name="linear",
        members={
            "reader": "t-code-reader",
            "proposer": "t-refactor-proposer",
            "runner": "t-test-runner",
            "auditor": "t-lint-auditor",
        },
    )
    matcher_response = json.dumps(
        {"rankings": [{"graph_id": "g-prior", "score": 0.4, "reasoning": "weak"}]}
    )
    factory, _ = _factory_with_canned({})

    graph_id, _, _ = compose_and_run(
        "Different task",
        engine=engine,
        llm_factory=factory,
        signature_client=RecordingLLM(_signature_response("one-shot")),
        matcher_client=RecordingLLM(matcher_response),
        retrieval_threshold=0.7,
    )

    with engine.connect() as conn:
        new = conn.execute(
            sa.select(org_graphs).where(org_graphs.c.id == graph_id)
        ).one()
    # Fresh seed, no lineage.
    assert new.parent_graph_id is None
    # Used the seed for one-shot (LINEAR), not the matched graph's topology
    # (which was also linear here, but the choice path is different).
    assert new.runtime_config["topology"] == "linear"


def test_reuse_falls_through_when_matched_topology_is_unknown():
    """A matched graph with topology='debate' can't be recompiled yet — fall through."""
    engine = _seeded_engine()
    _insert_completed_graph(
        engine,
        "g-debate",
        topology_name="debate",  # no compiler for this yet
        members={
            "planner": "t-planner",
            "proposer": "t-refactor-proposer",
            "auditor": "t-lint-auditor",
        },
    )
    matcher_response = json.dumps(
        {"rankings": [{"graph_id": "g-debate", "score": 0.99, "reasoning": "match"}]}
    )
    factory, _ = _factory_with_canned({})

    graph_id, _, _ = compose_and_run(
        "x",
        engine=engine,
        llm_factory=factory,
        signature_client=RecordingLLM(_signature_response("multi-step")),
        matcher_client=RecordingLLM(matcher_response),
        retrieval_threshold=0.7,
    )

    with engine.connect() as conn:
        new = conn.execute(
            sa.select(org_graphs).where(org_graphs.c.id == graph_id)
        ).one()
    # No parent — reuse failed, fell through to seed.
    assert new.parent_graph_id is None
    assert new.runtime_config["topology"] in ("hub-and-spoke", "linear")


# ---------------------------------------------------------------------------
# Misc invariants
# ---------------------------------------------------------------------------


def test_matcher_called_exactly_once_when_candidates_exist():
    engine = _seeded_engine()
    _insert_completed_graph(
        engine,
        "g-prior",
        topology_name="linear",
        members={
            "reader": "t-code-reader",
            "proposer": "t-refactor-proposer",
            "runner": "t-test-runner",
            "auditor": "t-lint-auditor",
        },
    )
    matcher_response = json.dumps({"rankings": []})  # no match
    matcher_client = RecordingLLM(canned=matcher_response)
    factory, _ = _factory_with_canned({})

    compose_and_run(
        "x",
        engine=engine,
        llm_factory=factory,
        signature_client=RecordingLLM(_signature_response("one-shot")),
        matcher_client=matcher_client,
    )

    assert len(matcher_client.prompts) == 1
    assert "g-prior" in matcher_client.prompts[0]


def test_orchestrator_fails_loudly_when_pool_missing_a_role():
    """A LINEAR-shaped task (one-shot) requires lint-auditor in the pool."""
    engine = make_engine("sqlite:///:memory:")
    create_all(engine)
    from liquid_org.talents.schema import talents

    partial_seeds = [s for s in SEED_TALENTS if s["id"] != "t-lint-auditor"]
    with engine.begin() as conn:
        for s in partial_seeds:
            conn.execute(
                talents.insert().values(
                    id=s["id"],
                    persona_prompt=s["persona_prompt"],
                    tools=s["tools"],
                    model_preference=s["model_preference"],
                    performance_history=[],
                    tags=s["tags"],
                )
            )

    factory, _ = _factory_with_canned({})
    try:
        compose_and_run(
            "x",
            engine=engine,
            llm_factory=factory,
            signature_client=RecordingLLM(_signature_response("one-shot")),
        )
    except ValueError as e:
        assert "lint-auditor" in str(e)
    else:
        raise AssertionError("expected ValueError for missing role")


def test_seed_talents_into_is_idempotent():
    engine = _seeded_engine()
    second = seed_talents_into(engine)
    assert second == 0


def test_random_baseline_is_seeded_and_persisted():
    first_engine = _seeded_engine()
    second_engine = _seeded_engine()
    factory, _ = _factory_with_canned({})
    signature = RecordingLLM(_signature_response("one-shot"))

    first_id, _, _ = compose_and_run(
        "x",
        engine=first_engine,
        llm_factory=factory,
        signature_client=signature,
        retrieval_enabled=False,
        random_baseline=True,
        random_seed=17,
        trial_metadata={"execution_index": 3},
    )
    second_id, _, _ = compose_and_run(
        "x",
        engine=second_engine,
        llm_factory=factory,
        signature_client=RecordingLLM(_signature_response("one-shot")),
        retrieval_enabled=False,
        random_baseline=True,
        random_seed=17,
    )

    def graph_shape(engine, graph_id):
        with engine.connect() as conn:
            graph = conn.execute(
                sa.select(org_graphs).where(org_graphs.c.id == graph_id)
            ).one()
            nodes = conn.execute(
                sa.select(org_nodes.c.node_label, org_nodes.c.talent_id)
                .where(org_nodes.c.graph_id == graph_id)
                .order_by(org_nodes.c.ordinal)
            ).all()
        return graph, [(node.node_label, node.talent_id) for node in nodes]

    first, first_nodes = graph_shape(first_engine, first_id)
    second, second_nodes = graph_shape(second_engine, second_id)
    assert first.runtime_config["topology"] in {"linear", "hub-and-spoke"}
    assert first_nodes == second_nodes
    assert len({talent_id for _, talent_id in first_nodes}) == len(first_nodes)
    assert first.runtime_config["composition"] == {
        "selection": "random-baseline",
        "random_seed": 17,
        "trial": {"execution_index": 3},
        "corpus": None,
    }


def test_random_baseline_requires_disabled_retrieval_and_a_seed():
    engine = _seeded_engine()
    factory, _ = _factory_with_canned({})
    kwargs = {
        "engine": engine,
        "llm_factory": factory,
        "signature_client": RecordingLLM(_signature_response("one-shot")),
        "random_baseline": True,
    }
    import pytest

    with pytest.raises(ValueError, match="retrieval_enabled=False"):
        compose_and_run("x", **kwargs)
    kwargs["retrieval_enabled"] = False
    with pytest.raises(ValueError, match="random_seed"):
        compose_and_run("x", **kwargs)


def test_seeded_member_assignment_is_independent_of_pool_order():
    from random import Random

    forward = _assign_members(HUB_AND_SPOKE, list(SEED_TALENTS), rng=Random(31))
    reverse = _assign_members(HUB_AND_SPOKE, list(reversed(SEED_TALENTS)), rng=Random(31))
    assert forward == reverse


def test_frozen_candidate_ids_exclude_graphs_added_after_snapshot():
    engine = _seeded_engine()
    _insert_completed_graph(
        engine,
        "g-historical",
        topology_name="linear",
        members={
            "reader": "t-code-reader",
            "proposer": "t-refactor-proposer",
            "runner": "t-test-runner",
            "auditor": "t-lint-auditor",
        },
    )
    frozen = {"g-historical"}
    _insert_completed_graph(
        engine,
        "g-experiment",
        topology_name="linear",
        members={
            "reader": "t-code-reader",
            "proposer": "t-refactor-proposer",
            "runner": "t-test-runner",
            "auditor": "t-lint-auditor",
        },
    )
    assert [candidate.graph_id for candidate in _fetch_candidates(
        engine, candidate_graph_ids=frozen
    )] == ["g-historical"]


def test_retrieval_disabled_skips_matcher_even_with_candidates():
    engine = _seeded_engine()
    _insert_completed_graph(
        engine,
        "g-prior",
        topology_name="linear",
        members={
            "reader": "t-code-reader",
            "proposer": "t-refactor-proposer",
            "runner": "t-test-runner",
            "auditor": "t-lint-auditor",
        },
    )
    matcher_client = RecordingLLM(
        canned=json.dumps(
            {"rankings": [{"graph_id": "g-prior", "score": 0.99, "reasoning": "x"}]}
        )
    )
    factory, _ = _factory_with_canned({})

    graph_id, _, _ = compose_and_run(
        "x",
        engine=engine,
        llm_factory=factory,
        signature_client=RecordingLLM(_signature_response("one-shot")),
        matcher_client=matcher_client,
        retrieval_enabled=False,
    )

    # Matcher was NEVER invoked — retrieval is off.
    assert len(matcher_client.prompts) == 0
    # New graph has no parent (no reuse possible without matcher).
    with engine.connect() as conn:
        new = conn.execute(
            sa.select(org_graphs).where(org_graphs.c.id == graph_id)
        ).one()
    assert new.parent_graph_id is None
