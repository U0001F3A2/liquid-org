"""Compile a SeedTopology + member assignments into a runnable LangGraph.

Two compilers live here:
  - LINEAR: sequential handoff (reader -> proposer -> runner -> auditor),
    where each talent sees its predecessors' outputs.
  - HUB_AND_SPOKE: planner briefs the spokes, each spoke runs in turn
    seeing ONLY the brief (not other spokes' outputs), planner integrates.

DEBATE (cyclic with adjudication) is still deferred — it needs explicit
recursion limits and termination heuristics that warrant its own compiler.

Why HUB executes sequentially (not in parallel):
  Conceptually, hub-and-spoke spokes are independent of each other — that
  IS preserved (each spoke's prompt contains only the task + brief, never
  another spoke's output). The execution order is sequential because:
    (a) Claude.ai OAuth tokens have rate limits calibrated for interactive
        single-stream use; bursting 4 concurrent calls trips a 429.
    (b) Single-user runs are single-threaded anyway — there's nothing to
        gain from parallelism at v0.1 scale.
  State reducers remain wired (Annotated[list, add] etc.) so a future
  switch to parallel only requires changing the edge wiring, not the state.

Contract:
  - Compilers are pure: input topology + members + callers, output compiled graph.
  - No store reads, no LLM calls during compile. Calls happen at invoke time.
  - Each slot becomes one or more LangGraph nodes. In HUB the planner runs
    twice (brief + integrate); LINEAR slots each run exactly once.
"""

from __future__ import annotations

from operator import add
from typing import Annotated, TypedDict

from langgraph.graph import END, START, StateGraph

from liquid_org.composition.llm import LLMCaller
from liquid_org.orgs.seeds import SeedTopology
from liquid_org.talents.seeds import TalentSeed


class OrgState(TypedDict):
    task: str
    messages: list[dict]  # each: {"talent_id": str, "node_label": str, "content": str}
    artifacts: dict[str, str]  # talent_id -> last output


def _merge_artifacts(left: dict[str, str], right: dict[str, str]) -> dict[str, str]:
    """Reducer for parallel writes to the artifacts dict.

    Late-writer wins on key collision; that matches the LINEAR convention
    where `artifacts[talent_id]` holds the LAST output a talent produced.
    In HUB this only matters for the planner (it runs twice); spokes write
    distinct keys.
    """
    return {**left, **right}


class HubOrgState(TypedDict):
    task: str
    # Reducer concatenates messages across parallel spoke branches.
    messages: Annotated[list[dict], add]
    # Reducer merges artifacts dicts across parallel spoke branches.
    artifacts: Annotated[dict[str, str], _merge_artifacts]
    # Written once by planner_brief, read by every spoke. Default "" set
    # via make_hub_initial_state so spokes never see an unset value.
    planner_brief: str


def _format_prior(messages: list[dict]) -> str:
    if not messages:
        return "(none)"
    return "\n\n".join(
        f"--- {m['node_label']} ({m['talent_id']}) ---\n{m['content']}"
        for m in messages
    )


def _make_talent_node(node_label: str, talent: TalentSeed, caller: LLMCaller):
    def _node(state: OrgState) -> dict:
        prompt = (
            f"{talent['persona_prompt']}\n\n"
            f"TASK:\n{state['task']}\n\n"
            f"PRIOR OUTPUTS:\n{_format_prior(state['messages'])}"
        )
        response = caller(prompt)
        new_msg = {
            "talent_id": talent["id"],
            "node_label": node_label,
            "content": response,
        }
        return {
            "messages": state["messages"] + [new_msg],
            "artifacts": {**state["artifacts"], talent["id"]: response},
        }

    return _node


def _validate_assignments(
    topology: SeedTopology,
    members: dict[str, TalentSeed],
    callers: dict[str, LLMCaller],
) -> None:
    for slot in topology.slots:
        if slot.label not in members:
            raise ValueError(
                f"no member assigned to slot {slot.label!r} in topology "
                f"{topology.name!r}"
            )
        talent = members[slot.label]
        if talent["id"] not in callers:
            raise ValueError(
                f"no LLM caller for talent {talent['id']!r} "
                f"(assigned to slot {slot.label!r})"
            )


def compile_linear_org(
    topology: SeedTopology,
    members: dict[str, TalentSeed],
    callers: dict[str, LLMCaller],
    *,
    checkpointer=None,
):
    """Compile a LINEAR topology into a runnable LangGraph.

    Slots are executed in the order they appear in `topology.slots`. All
    edges in a LINEAR topology must be `handoff` between consecutive slots.
    """
    if topology.name != "linear":
        raise ValueError(
            f"compile_linear_org only handles topology 'linear'; got "
            f"{topology.name!r}. Use the specialized compiler for "
            f"{topology.name!r}."
        )
    non_handoff = [e for e in topology.edges if e.pattern != "handoff"]
    if non_handoff:
        raise ValueError(
            f"LINEAR topology must have only handoff edges; found "
            f"{[(e.src, e.dst, e.pattern) for e in non_handoff]}"
        )
    _validate_assignments(topology, members, callers)

    graph = StateGraph(OrgState)

    for slot in topology.slots:
        talent = members[slot.label]
        caller = callers[talent["id"]]
        graph.add_node(slot.label, _make_talent_node(slot.label, talent, caller))

    graph.add_edge(START, topology.slots[0].label)
    for edge in topology.edges:
        graph.add_edge(edge.src, edge.dst)
    graph.add_edge(topology.slots[-1].label, END)

    return graph.compile(checkpointer=checkpointer)


def make_initial_state(task: str) -> OrgState:
    return OrgState(task=task, messages=[], artifacts={})


# ---------------------------------------------------------------------------
# HUB_AND_SPOKE compiler
# ---------------------------------------------------------------------------

_HUB_PLANNER_NODE_BRIEF = "planner_brief"
_HUB_PLANNER_NODE_INTEGRATE = "planner_integrate"


def _make_hub_planner_brief_node(
    talent: TalentSeed, caller: LLMCaller, spoke_labels: list[str]
):
    spokes = ", ".join(spoke_labels)

    def _node(state: HubOrgState) -> dict:
        prompt = (
            f"{talent['persona_prompt']}\n\n"
            f"TASK:\n{state['task']}\n\n"
            f"You are in the BRIEFING phase of a hub-and-spoke team. "
            f"The following spokes will run independently and report back to you for "
            f"integration: {spokes}.\n\n"
            f"Produce a short brief (3-6 lines) describing what each spoke should focus on. "
            f"Be concrete about scope. The spokes cannot see each other's outputs — only "
            f"this brief."
        )
        response = caller(prompt)
        return {
            "messages": [
                {
                    "talent_id": talent["id"],
                    "node_label": _HUB_PLANNER_NODE_BRIEF,
                    "content": response,
                }
            ],
            "artifacts": {talent["id"]: response},
            "planner_brief": response,
        }

    return _node


def _make_hub_spoke_node(node_label: str, talent: TalentSeed, caller: LLMCaller):
    def _node(state: HubOrgState) -> dict:
        brief = state.get("planner_brief") or "(no brief)"
        prompt = (
            f"{talent['persona_prompt']}\n\n"
            f"TASK:\n{state['task']}\n\n"
            f"PLANNER'S BRIEF (your scope):\n{brief}\n\n"
            f"Produce your output now."
        )
        response = caller(prompt)
        return {
            "messages": [
                {
                    "talent_id": talent["id"],
                    "node_label": node_label,
                    "content": response,
                }
            ],
            "artifacts": {talent["id"]: response},
        }

    return _node


def _make_hub_planner_integrate_node(talent: TalentSeed, caller: LLMCaller):
    def _node(state: HubOrgState) -> dict:
        spoke_msgs = [
            m for m in state["messages"] if m["node_label"] != _HUB_PLANNER_NODE_BRIEF
        ]
        spoke_section = "\n\n".join(
            f"--- {m['node_label']} ({m['talent_id']}) ---\n{m['content']}"
            for m in spoke_msgs
        ) or "(no spoke reports — investigate)"
        prompt = (
            f"{talent['persona_prompt']}\n\n"
            f"TASK:\n{state['task']}\n\n"
            f"You are in the INTEGRATE phase. The spokes have reported.\n\n"
            f"YOUR ORIGINAL BRIEF:\n{state.get('planner_brief', '(missing)')}\n\n"
            f"SPOKE REPORTS:\n{spoke_section}\n\n"
            f"Produce a final integrated summary and a verdict. Keep it under 10 lines."
        )
        response = caller(prompt)
        return {
            "messages": [
                {
                    "talent_id": talent["id"],
                    "node_label": _HUB_PLANNER_NODE_INTEGRATE,
                    "content": response,
                }
            ],
            "artifacts": {talent["id"]: response},
        }

    return _node


def compile_hub_and_spoke_org(
    topology: SeedTopology,
    members: dict[str, TalentSeed],
    callers: dict[str, LLMCaller],
    *,
    checkpointer=None,
):
    """Compile a HUB_AND_SPOKE topology into a runnable LangGraph.

    Execution: planner_brief -> [reader, proposer, runner, auditor] (parallel)
               -> planner_integrate -> END.

    The planner talent runs twice in one execution (brief + integrate). The
    org_nodes table has one row for the planner (one identity); performance
    history records one entry per slot, not per node.
    """
    if topology.name != "hub-and-spoke":
        raise ValueError(
            f"compile_hub_and_spoke_org only handles 'hub-and-spoke'; got "
            f"{topology.name!r}."
        )

    slot_labels = {s.label for s in topology.slots}
    if "planner" not in slot_labels:
        raise ValueError(
            f"hub-and-spoke topology must declare a 'planner' slot; got "
            f"slots={sorted(slot_labels)}"
        )
    _validate_assignments(topology, members, callers)

    planner_talent = members["planner"]
    planner_caller = callers[planner_talent["id"]]
    spoke_slots = [s for s in topology.slots if s.label != "planner"]
    spoke_labels = [s.label for s in spoke_slots]

    graph = StateGraph(HubOrgState)

    graph.add_node(
        _HUB_PLANNER_NODE_BRIEF,
        _make_hub_planner_brief_node(planner_talent, planner_caller, spoke_labels),
    )
    graph.add_node(
        _HUB_PLANNER_NODE_INTEGRATE,
        _make_hub_planner_integrate_node(planner_talent, planner_caller),
    )
    for slot in spoke_slots:
        talent = members[slot.label]
        graph.add_node(
            slot.label,
            _make_hub_spoke_node(slot.label, talent, callers[talent["id"]]),
        )

    # Sequential wiring: brief -> spoke1 -> spoke2 -> ... -> spokeN -> integrate.
    # Spokes remain independent of each other (their prompts only see the brief)
    # but they execute one at a time to respect OAuth rate limits.
    graph.add_edge(START, _HUB_PLANNER_NODE_BRIEF)
    prev_node = _HUB_PLANNER_NODE_BRIEF
    for slot in spoke_slots:
        graph.add_edge(prev_node, slot.label)
        prev_node = slot.label
    graph.add_edge(prev_node, _HUB_PLANNER_NODE_INTEGRATE)
    graph.add_edge(_HUB_PLANNER_NODE_INTEGRATE, END)

    return graph.compile(checkpointer=checkpointer)


def make_hub_initial_state(task: str) -> HubOrgState:
    return HubOrgState(
        task=task,
        messages=[],
        artifacts={},
        planner_brief="",
    )


# ---------------------------------------------------------------------------
# Dispatcher
# ---------------------------------------------------------------------------


def compile_org(
    topology: SeedTopology,
    members: dict[str, TalentSeed],
    callers: dict[str, LLMCaller],
    *,
    checkpointer=None,
):
    """Route to the right compiler by topology name. Raises on unknown shape."""
    if topology.name == "linear":
        return compile_linear_org(
            topology, members, callers, checkpointer=checkpointer
        )
    if topology.name == "hub-and-spoke":
        return compile_hub_and_spoke_org(
            topology, members, callers, checkpointer=checkpointer
        )
    raise ValueError(
        f"no compiler for topology {topology.name!r}; available: "
        f"linear, hub-and-spoke (debate is v0.2)"
    )


def make_initial_state_for(topology: SeedTopology, task: str):
    """Match the state shape the compiler expects."""
    if topology.name == "linear":
        return make_initial_state(task)
    if topology.name == "hub-and-spoke":
        return make_hub_initial_state(task)
    raise ValueError(f"no initial state factory for topology {topology.name!r}")
