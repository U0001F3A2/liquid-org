"""Tests for `compose_plan` — the model-free compose-without-run path.

`compose_plan` does only the deterministic data work (build signature →
reuse-or-assemble a topology+members → persist the UNGRADED graph) and returns
an OrgPlan dict. The defining property: it makes ZERO LLM calls — neither
`extract_signature` nor `match_signature`.

Covered here:
  - no LLM call: both LLM touchpoints monkeypatched to raise; plan still built
  - fresh assembly on an empty corpus (no candidates -> reused_from None,
    UNGRADED graph persisted)
  - reuse path (deterministic top-candidate) + prefer_reuse=False forces fresh
  - persisted nodes/edges match the chosen topology and parent_graph_id
  - plan_org.py --json emits a valid, parseable OrgPlan
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import sqlalchemy as sa

import liquid_org.orchestrator as orch
from liquid_org.orchestrator import compose_plan
from liquid_org.orgs.schema import org_edges, org_graphs, org_nodes
from liquid_org.store.db import create_all, make_engine
from liquid_org.talents.seeds import SEED_TALENTS, seed_talents_into


def _seeded_engine():
    engine = make_engine("sqlite:///:memory:")
    create_all(engine)
    inserted = seed_talents_into(engine)
    assert inserted == len(SEED_TALENTS)
    return engine


def _insert_completed_graph(
    engine,
    graph_id: str,
    topology_name: str,
    members: dict[str, str],  # node_label -> talent_id
    edges: list[tuple[str, str, str]] | None = None,
    composite: float = 1.0,
):
    """Insert a graph that passes the v0.5 quality gate + DRIFT-2 cohort
    filter in `_fetch_candidates`, so it can be reused. Mirrors the helper
    in test_orchestrator.py.
    """
    from liquid_org.composition.signature import SIGNATURE_PROMPT_VERSION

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
                raw_outcome={
                    "task_class": "code_refactor",
                    "axes": {
                        "composite": composite,
                        "ruff": composite,
                        "pytest": composite,
                        "ast": composite,
                    },
                    "change_applied": composite > 0,
                    "graded_at": "2026-05-14",
                },
                outcome_metrics_normalized={"composite": composite},
                signature_prompt_version=SIGNATURE_PROMPT_VERSION,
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


# ---------------------------------------------------------------------------
# ZERO LLM calls
# ---------------------------------------------------------------------------


def test_compose_plan_makes_no_llm_call(monkeypatch):
    """Both LLM touchpoints raise if called — compose_plan must still return
    a full plan, proving neither extract_signature nor match_signature runs.
    """
    engine = _seeded_engine()

    def _boom(*args, **kwargs):  # pragma: no cover - must never be reached
        raise AssertionError("compose_plan made an LLM call")

    monkeypatch.setattr(orch, "extract_signature", _boom)
    monkeypatch.setattr(orch, "match_signature", _boom)

    plan = compose_plan(
        "Refactor the auth module for clarity",
        engine=engine,
        decision_depth="multi-step",
        output_modality="code-patch",
    )

    assert plan["graph_id"].startswith("g-")
    assert plan["topology"] == "hub-and-spoke"  # multi-step -> HUB
    assert plan["reused_from"] is None
    assert plan["signature"] == {
        "decision_depth": "multi-step",
        "output_modality": "code-patch",
    }
    assert plan["steps"]
    assert plan["edges"]


# ---------------------------------------------------------------------------
# Fresh assembly on an empty corpus
# ---------------------------------------------------------------------------


def test_fresh_assembly_on_empty_corpus_persists_ungraded():
    engine = _seeded_engine()  # no graphs persisted -> no candidates

    plan = compose_plan(
        "Tiny one-line tweak",
        engine=engine,
        decision_depth="one-shot",  # -> LINEAR
        output_modality="code-patch",
    )

    assert plan["reused_from"] is None
    assert plan["topology"] == "linear"

    # Steps cover the LINEAR seed slots, in run order, with real personas.
    assert [s["node_label"] for s in plan["steps"]] == [
        "reader",
        "proposer",
        "runner",
        "auditor",
    ]
    for step in plan["steps"]:
        assert step["persona_prompt"].strip()  # a real, non-empty persona
        assert step["talent_id"].startswith("t-")
        assert step["model_preference"]
    assert [s["ordinal"] for s in plan["steps"]] == [0, 1, 2, 3]

    # A graph row is persisted UNGRADED (raw_outcome NULL, no parent).
    with engine.connect() as conn:
        row = conn.execute(
            sa.select(org_graphs).where(org_graphs.c.id == plan["graph_id"])
        ).one()
    assert row.raw_outcome is None
    assert row.outcome_metrics_normalized is None
    assert row.parent_graph_id is None
    assert row.runtime_config["topology"] == "linear"


def test_fresh_assembly_multi_step_orders_planner_first():
    """HUB run order: the planner leads (topo-sort over handoff edges), then
    the spokes in slot order. Faithful to compile_dag_org / the runtime.
    """
    engine = _seeded_engine()

    plan = compose_plan(
        "coordinate a multi-concern refactor",
        engine=engine,
        decision_depth="multi-step",  # -> HUB_AND_SPOKE
    )

    assert plan["topology"] == "hub-and-spoke"
    assert plan["steps"][0]["node_label"] == "planner"
    assert {s["node_label"] for s in plan["steps"]} == {
        "planner",
        "reader",
        "proposer",
        "runner",
        "auditor",
    }


# ---------------------------------------------------------------------------
# Reuse path (deterministic top-candidate, no matcher)
# ---------------------------------------------------------------------------


def test_reuse_path_reuses_top_candidate_and_sets_parent():
    engine = _seeded_engine()
    parent_members = {
        "planner": "t-planner",
        "reader": "t-code-reader",
        "proposer": "t-refactor-proposer",
        "runner": "t-test-runner",
        "auditor": "t-lint-auditor",
    }
    _insert_completed_graph(
        engine,
        "g-parent",
        topology_name="hub-and-spoke",
        members=parent_members,
    )

    plan = compose_plan(
        "Similar to a past one",
        engine=engine,
        decision_depth="multi-step",
        output_modality="code-patch",
        prefer_reuse=True,
    )

    # Reused the parent: lineage set, topology + members match the parent.
    assert plan["reused_from"] == "g-parent"
    assert plan["graph_id"] != "g-parent"
    assert plan["topology"] == "hub-and-spoke"
    reused = {s["node_label"]: s["talent_id"] for s in plan["steps"]}
    assert reused == parent_members


def test_prefer_reuse_false_forces_fresh_even_with_candidate():
    engine = _seeded_engine()
    _insert_completed_graph(
        engine,
        "g-parent",
        topology_name="hub-and-spoke",
        members={
            "planner": "t-planner",
            "reader": "t-code-reader",
            "proposer": "t-refactor-proposer",
            "runner": "t-test-runner",
            "auditor": "t-lint-auditor",
        },
    )

    plan = compose_plan(
        "Similar to a past one",
        engine=engine,
        decision_depth="multi-step",
        output_modality="code-patch",
        prefer_reuse=False,
    )

    # No reuse despite an eligible candidate present.
    assert plan["reused_from"] is None
    with engine.connect() as conn:
        row = conn.execute(
            sa.select(org_graphs).where(org_graphs.c.id == plan["graph_id"])
        ).one()
    assert row.parent_graph_id is None


# ---------------------------------------------------------------------------
# Persisted structure matches the chosen topology + members
# ---------------------------------------------------------------------------


def test_persisted_graph_has_chosen_topology_members_and_parent():
    engine = _seeded_engine()
    parent_members = {
        "planner": "t-planner",
        "reader": "t-code-reader",
        "proposer": "t-refactor-proposer",
        "runner": "t-test-runner",
        "auditor": "t-lint-auditor",
    }
    _insert_completed_graph(
        engine,
        "g-parent",
        topology_name="hub-and-spoke",
        members=parent_members,
    )

    plan = compose_plan(
        "Reuse the hub graph",
        engine=engine,
        decision_depth="multi-step",
        output_modality="code-patch",
    )
    gid = plan["graph_id"]

    with engine.connect() as conn:
        graph = conn.execute(
            sa.select(org_graphs).where(org_graphs.c.id == gid)
        ).one()
        node_rows = conn.execute(
            sa.select(org_nodes.c.node_label, org_nodes.c.talent_id).where(
                org_nodes.c.graph_id == gid
            )
        ).all()
        edge_rows = conn.execute(
            sa.select(
                org_edges.c.src_node_label,
                org_edges.c.dst_node_label,
                org_edges.c.comm_pattern,
            ).where(org_edges.c.graph_id == gid)
        ).all()

    assert graph.parent_graph_id == "g-parent" == plan["reused_from"]
    assert graph.runtime_config["topology"] == "hub-and-spoke"

    # org_nodes match the reused (HUB) members.
    persisted_members = {r.node_label: r.talent_id for r in node_rows}
    assert persisted_members == parent_members

    # org_edges match the HUB topology's 8 edges (4 handoff + 4 feedback).
    from liquid_org.orgs.seeds import HUB_AND_SPOKE

    expected_edges = {
        (e.src, e.dst, e.pattern) for e in HUB_AND_SPOKE.edges
    }
    assert {
        (r.src_node_label, r.dst_node_label, r.comm_pattern) for r in edge_rows
    } == expected_edges
    # The plan's edges mirror the persisted edges.
    assert {
        (e["src"], e["dst"], e["pattern"]) for e in plan["edges"]
    } == expected_edges


# ---------------------------------------------------------------------------
# CLI: plan_org.py --json emits a valid, parseable OrgPlan
# ---------------------------------------------------------------------------


def test_plan_org_cli_emits_valid_json(tmp_path):
    db = tmp_path / "plan.db"
    db_url = f"sqlite:///{db}"
    # Resolve the repo root portably from THIS test file (tests/ is one level
    # below the root) — never hardcode a worktree path: it would pass only
    # inside that one worktree and fail on main once the worktree is removed.
    repo_root = Path(__file__).resolve().parents[1]
    script = str(repo_root / "skills" / "compose-org" / "scripts" / "plan_org.py")
    proc = subprocess.run(
        [
            sys.executable,
            script,
            "refactor the parser to drop the legacy branch",
            "--db",
            db_url,
            "--decision-depth",
            "one-shot",
            "--json",
        ],
        capture_output=True,
        text=True,
        cwd=str(repo_root),
    )
    assert proc.returncode == 0, proc.stderr

    plan = json.loads(proc.stdout)
    assert plan["graph_id"].startswith("g-")
    assert plan["topology"] == "linear"
    assert plan["reused_from"] is None
    assert plan["steps"]
    assert [s["node_label"] for s in plan["steps"]] == [
        "reader",
        "proposer",
        "runner",
        "auditor",
    ]
    assert plan["edges"]

    # The CLI persisted the graph into the temp DB (UNGRADED).
    engine = make_engine(db_url)
    with engine.connect() as conn:
        row = conn.execute(
            sa.select(org_graphs).where(org_graphs.c.id == plan["graph_id"])
        ).one()
    assert row.raw_outcome is None
