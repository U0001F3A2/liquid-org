"""v1.2-m1.1 — Tests for compile_dag_org + the updated dispatcher.

The DAG compiler is what makes company-template extractions runnable
(and incidentally lights up the v1.1 PARALLEL_FAN_IN +
ADVERSARIAL_TRIANGLE topologies, which had no compiler before this).

Coverage:
  - compile_dag_org accepts mixed edge patterns (handoff / broadcast /
    debate / feedback) — no more 'must be handoff' restriction.
  - Topological sort orders slots by handoff/broadcast edges; debate
    and feedback edges DON'T constrain order (so cycles formed only
    by debate/feedback don't block compilation).
  - True cycles in handoff/broadcast edges DO raise (compounding-
    error guard: a cycle here would loop the graph at runtime).
  - Dispatcher (compile_org) routes unknown topology names to the
    DAG compiler, not raises.
  - Empty topology refused with a clear error (anti-overfit guard:
    silent empty-topology runs would let degenerate graphs pass).
"""

from __future__ import annotations

import pytest

from liquid_org.composition.llm import LLMCaller
from liquid_org.orgs.seeds import (
    ADVERSARIAL_TRIANGLE,
    HUB_AND_SPOKE,
    LINEAR,
    PARALLEL_FAN_IN,
    SeedEdge,
    SeedSlot,
    SeedTopology,
)
from liquid_org.runtime.compiler import (
    compile_dag_org,
    compile_org,
    make_initial_state_for,
)
from liquid_org.talents.seeds import SEED_TALENTS, TalentSeed


def _stub_callers(pool: list[TalentSeed]) -> dict[str, LLMCaller]:
    def _stub(prompt: str, *, model: str | None = None) -> str:
        del prompt, model
        return "stub"

    return {t["id"]: _stub for t in pool}


def _members_by_role(pool: list[TalentSeed], slots) -> dict:
    by_role = {t["id"].removeprefix("t-"): t for t in pool}
    return {s.label: by_role[s.role_hint] for s in slots}


# ---------------------------------------------------------------------------
# compile_dag_org accepts mixed edge patterns
# ---------------------------------------------------------------------------


def test_dag_compiler_runs_v1_1_parallel_fan_in_topology():
    """PARALLEL_FAN_IN uses broadcast + handoff edges; it never had
    a compiler before v1.2-m1.1. Now compile_org should route it
    through the DAG compiler."""
    pool = list(SEED_TALENTS)
    members = _members_by_role(pool, PARALLEL_FAN_IN.slots)
    graph = compile_org(PARALLEL_FAN_IN, members, _stub_callers(pool))
    assert graph is not None


def test_dag_compiler_runs_v1_1_adversarial_triangle_topology():
    """ADVERSARIAL_TRIANGLE uses debate + handoff edges. Debate edges
    don't constrain execution order; they appear in each downstream
    slot's prompt context."""
    pool = list(SEED_TALENTS)
    members = _members_by_role(pool, ADVERSARIAL_TRIANGLE.slots)
    graph = compile_org(ADVERSARIAL_TRIANGLE, members, _stub_callers(pool))
    assert graph is not None


# ---------------------------------------------------------------------------
# Dispatcher routing
# ---------------------------------------------------------------------------


def test_compile_org_still_routes_linear_to_linear_compiler():
    """Back-compat: LINEAR topology must still go through the
    specialized compile_linear_org (which enforces handoff-only)."""
    pool = list(SEED_TALENTS)
    members = _members_by_role(pool, LINEAR.slots)
    graph = compile_org(LINEAR, members, _stub_callers(pool))
    assert graph is not None


def test_compile_org_still_routes_hub_to_hub_compiler():
    pool = list(SEED_TALENTS)
    members = _members_by_role(pool, HUB_AND_SPOKE.slots)
    graph = compile_org(HUB_AND_SPOKE, members, _stub_callers(pool))
    assert graph is not None


def test_compile_org_routes_unknown_name_to_dag_compiler():
    """Any name not 'linear' / 'hub-and-spoke' / 'debate' falls through to
    the DAG compiler. That's the wire the v1.2 extractor depends on — its
    topology.name starts with 'company:' which has no specialized compiler."""
    pool = list(SEED_TALENTS)
    # A `company:*`-named topology is the extractor's real output shape; no
    # specialized compiler handles it, so it must route to the DAG compiler.
    company = SeedTopology(
        name="company:acme-pipeline",
        description="extracted company template",
        slots=(
            SeedSlot(label="reader", role_hint="code-reader"),
            SeedSlot(label="proposer", role_hint="refactor-proposer"),
        ),
        edges=(SeedEdge(src="reader", dst="proposer", pattern="handoff"),),
    )
    members = _members_by_role(pool, company.slots)
    graph = compile_org(company, members, _stub_callers(pool))
    assert graph is not None


# ---------------------------------------------------------------------------
# Cycle / empty-graph guards
# ---------------------------------------------------------------------------


def test_dag_compiler_raises_on_cycle_in_handoff_edges():
    pool = list(SEED_TALENTS)
    cyclic = SeedTopology(
        name="cyclic-fixture",
        description="...",
        slots=(
            SeedSlot(label="a", role_hint="code-reader"),
            SeedSlot(label="b", role_hint="planner"),
        ),
        edges=(
            SeedEdge(src="a", dst="b", pattern="handoff"),
            SeedEdge(src="b", dst="a", pattern="handoff"),
        ),
    )
    members = _members_by_role(pool, cyclic.slots)
    with pytest.raises(ValueError, match="cycle"):
        compile_dag_org(cyclic, members, _stub_callers(pool))


def test_dag_compiler_tolerates_cycle_in_debate_or_feedback_only():
    """Debate/feedback edges between two slots is the WHOLE POINT of
    those patterns. The DAG compiler must NOT treat them as cycles
    for the purpose of ordering — only handoff/broadcast constrain
    execution order."""
    pool = list(SEED_TALENTS)
    debate_loop = SeedTopology(
        name="debate-loop-fixture",
        description="...",
        slots=(
            SeedSlot(label="a", role_hint="code-reader"),
            SeedSlot(label="b", role_hint="planner"),
        ),
        edges=(
            SeedEdge(src="a", dst="b", pattern="debate"),
            SeedEdge(src="b", dst="a", pattern="debate"),
        ),
    )
    members = _members_by_role(pool, debate_loop.slots)
    graph = compile_dag_org(debate_loop, members, _stub_callers(pool))
    assert graph is not None


def test_dag_compiler_refuses_empty_topology():
    empty = SeedTopology(
        name="empty-fixture", description="...", slots=(), edges=()
    )
    pool = list(SEED_TALENTS)
    with pytest.raises(ValueError, match="empty"):
        compile_dag_org(empty, {}, _stub_callers(pool))


# ---------------------------------------------------------------------------
# Initial state factory still works for the DAG shape
# ---------------------------------------------------------------------------


def test_make_initial_state_for_dag_returns_orgstate_shape():
    """DAG-shaped topologies share OrgState (task + messages +
    artifacts + parent_trace), same as LINEAR. Only HUB has the
    different planner_brief field."""
    state = make_initial_state_for(
        PARALLEL_FAN_IN, "demo task", parent_trace="prior trace"
    )
    assert state["task"] == "demo task"
    assert state["parent_trace"] == "prior trace"
    assert state["messages"] == []
    assert state["artifacts"] == {}
    assert "planner_brief" not in state
