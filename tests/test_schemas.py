"""Round-trip: insert + read back every table."""

from __future__ import annotations

import sqlalchemy as sa

from liquid_org.orgs.schema import org_edges, org_graphs, org_nodes
from liquid_org.store.db import create_all, make_engine
from liquid_org.talents.schema import talents


def _fresh_engine():
    engine = make_engine("sqlite:///:memory:")
    create_all(engine)
    return engine


def test_talent_roundtrip():
    engine = _fresh_engine()
    with engine.begin() as conn:
        conn.execute(
            talents.insert().values(
                id="t-test",
                persona_prompt="You are a careful code reader.",
                tools=["read_file"],
                langgraph_assistant_id=None,
                model_preference="claude-sonnet-4-6",
                performance_history=[],
                tags=["refactor", "reader"],
            )
        )
        row = conn.execute(sa.select(talents).where(talents.c.id == "t-test")).one()
    assert row.persona_prompt.startswith("You are")
    assert row.tools == ["read_file"]
    assert row.archived is False
    assert row.schema_version == 1


def test_org_graph_with_nodes_and_edges():
    engine = _fresh_engine()
    with engine.begin() as conn:
        conn.execute(
            talents.insert().values(
                id="t-reader",
                persona_prompt="reader",
                tools=[],
                model_preference="claude-sonnet-4-6",
                performance_history=[],
                tags=[],
            )
        )
        conn.execute(
            talents.insert().values(
                id="t-proposer",
                persona_prompt="proposer",
                tools=[],
                model_preference="claude-sonnet-4-6",
                performance_history=[],
                tags=[],
            )
        )
        conn.execute(
            org_graphs.insert().values(
                id="g1",
                task_signature_v2={
                    "embedding": "refactor auth module",
                    "tool_requirements": ["pytest", "ruff"],
                    "decision_depth": "multi-step",
                    "output_modality": "code-patch",
                },
                runtime_config={"runtime": "langgraph"},
            )
        )
        conn.execute(
            org_nodes.insert().values(
                graph_id="g1", talent_id="t-reader", node_label="reader", ordinal=0
            )
        )
        conn.execute(
            org_nodes.insert().values(
                graph_id="g1",
                talent_id="t-proposer",
                node_label="proposer",
                ordinal=1,
            )
        )
        conn.execute(
            org_edges.insert().values(
                graph_id="g1",
                src_node_label="reader",
                dst_node_label="proposer",
                comm_pattern="handoff",
            )
        )

        graph_row = conn.execute(
            sa.select(org_graphs).where(org_graphs.c.id == "g1")
        ).one()
        node_rows = conn.execute(
            sa.select(org_nodes).where(org_nodes.c.graph_id == "g1")
        ).all()
        edge_rows = conn.execute(
            sa.select(org_edges).where(org_edges.c.graph_id == "g1")
        ).all()

    assert graph_row.task_signature_v2["decision_depth"] == "multi-step"
    assert len(node_rows) == 2
    assert len(edge_rows) == 1
    assert edge_rows[0].comm_pattern == "handoff"


def test_cascade_delete_org_graph_drops_nodes_and_edges():
    engine = _fresh_engine()
    with engine.begin() as conn:
        conn.execute(
            talents.insert().values(
                id="t-x",
                persona_prompt="x",
                tools=[],
                model_preference="claude-sonnet-4-6",
                performance_history=[],
                tags=[],
            )
        )
        conn.execute(
            org_graphs.insert().values(
                id="g2",
                task_signature_v2={
                    "embedding": "",
                    "tool_requirements": [],
                    "decision_depth": "one-shot",
                    "output_modality": "code-patch",
                },
                runtime_config={},
            )
        )
        conn.execute(
            org_nodes.insert().values(
                graph_id="g2", talent_id="t-x", node_label="x", ordinal=0
            )
        )
        conn.execute(
            org_edges.insert().values(
                graph_id="g2",
                src_node_label="x",
                dst_node_label="x",
                comm_pattern="feedback",
            )
        )
        conn.execute(sa.delete(org_graphs).where(org_graphs.c.id == "g2"))

        assert (
            conn.execute(
                sa.select(sa.func.count()).select_from(org_nodes)
            ).scalar()
            == 0
        )
        assert (
            conn.execute(
                sa.select(sa.func.count()).select_from(org_edges)
            ).scalar()
            == 0
        )
