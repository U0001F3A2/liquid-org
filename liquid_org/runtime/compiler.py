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
    # v0.4: when the orchestrator reused a parent graph, the parent's
    # trace excerpt (past patch + outcome + key messages) is dropped in
    # here so EVERY talent's prompt can reference it. Empty string when
    # retrieval was off or no match was found. Set once at init, never
    # written by node fns — no reducer needed.
    parent_trace: str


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
    # v0.4 parent_trace, same semantics as OrgState.parent_trace.
    parent_trace: str


class DagOrgState(TypedDict):
    """State for the DAG compiler.

    LINEAR/DEBATE use OrgState and accumulate manually (single writer per
    superstep). A DAG can FAN IN — several slots feeding one aggregator run
    in the same LangGraph superstep — so its message/artifact keys need
    REDUCERS, exactly like HubOrgState. Without them LangGraph raises
    `InvalidUpdateError` on a fan-in and silently DROPS every prior output on
    a sequential chain (each single-element node update replaces the key),
    which also starves an aggregator node's upstream context (it reads
    `state["messages"]`). No planner_brief (that is HUB-only).
    """
    task: str
    messages: Annotated[list[dict], add]
    artifacts: Annotated[dict[str, str], _merge_artifacts]
    parent_trace: str


def _format_prior(messages: list[dict]) -> str:
    if not messages:
        return "(none)"
    return "\n\n".join(
        f"--- {m['node_label']} ({m['talent_id']}) ---\n{m['content']}"
        for m in messages
    )


def _format_parent_trace(trace: str) -> str:
    """Render the parent-graph trace as a labeled prompt section.

    Empty `trace` (no retrieval, no match) returns an empty string so
    the section is invisible to talents — keeps the OFF-mode prompt
    identical to v0.3 prompts (regression-safe).
    """
    if not trace:
        return ""
    return (
        "PRIOR TEAM TRACE (a previous team handled a similar task — "
        "their full trace is below; learn from it, do NOT repeat their "
        "patch verbatim, and avoid any failure modes their outcome reveals):\n"
        f"{trace}\n\n"
    )


# v1.6 (agent-sdk live-smoke follow-up A): a tool-using talent acts on its
# persona's STANDALONE defaults unless the scaffolding anchors it to the
# composed task's scope. A live agent-sdk smoke caught a lint-auditor that
# went to lint the whole repo and a proposer that stopped to ask "which
# file?" — neither stayed on the one function the org was composed to handle.
# This clause is appended to EVERY worker talent's prompt. It is
# transport-agnostic: it rides the user prompt built here, so it reaches the
# narrator (api) path AND the tool-using (agent-sdk) path — where the persona
# is also the system prompt but the real per-task direction lives here. The
# no-question rule is load-bearing: an org runs UNATTENDED, so a talent that
# stops to ask a clarifying question gets no answer and stalls the pipeline.
_SCOPE_ANCHOR = (
    "SCOPE — stay on the composed task; do NOT broaden it:\n"
    "- Act ONLY on the concrete target named in TASK / PRIOR OUTPUTS (a "
    "file, function, class, or symbol). If the task is about one function, "
    "do not scan, lint, test, or modify the whole repository — restrict "
    "every tool call and every claim to that target and the file(s) it "
    "lives in.\n"
    "- If no concrete target is given in TASK or PRIOR OUTPUTS, state that "
    "one fact in a single sentence and stop. Do NOT ask a clarifying "
    "question and do NOT invent a target: this org runs unattended, so "
    "there is no human to answer."
)


def _make_talent_node(node_label: str, talent: TalentSeed, caller: LLMCaller):
    def _node(state: OrgState) -> dict:
        prompt = (
            f"{talent['persona_prompt']}\n\n"
            f"TASK:\n{state['task']}\n\n"
            f"{_format_parent_trace(state.get('parent_trace', ''))}"
            f"PRIOR OUTPUTS:\n{_format_prior(state['messages'])}\n\n"
            f"{_SCOPE_ANCHOR}"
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
    # Guard the empty topology up front (the DAG compiler already does):
    # slots[0]/slots[-1] below would otherwise IndexError on an empty slots
    # tuple, a confusing crash for what is a degenerate-topology input.
    if not topology.slots:
        raise ValueError(
            f"LINEAR compiler refuses empty topology {topology.name!r}"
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


def make_initial_state(task: str, parent_trace: str = "") -> OrgState:
    return OrgState(
        task=task, messages=[], artifacts={}, parent_trace=parent_trace
    )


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
            f"{_format_parent_trace(state.get('parent_trace', ''))}"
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
            f"{_format_parent_trace(state.get('parent_trace', ''))}"
            f"PLANNER'S BRIEF (your scope):\n{brief}\n\n"
            f"{_SCOPE_ANCHOR}\n\n"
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
            f"{_format_parent_trace(state.get('parent_trace', ''))}"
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


def make_hub_initial_state(task: str, parent_trace: str = "") -> HubOrgState:
    return HubOrgState(
        task=task,
        messages=[],
        artifacts={},
        planner_brief="",
        parent_trace=parent_trace,
    )


# ---------------------------------------------------------------------------
# DEBATE compiler (the v0.1-deferred "cyclic with adjudication" topology,
# finally given its own compiler).
#
# Why a dedicated compiler instead of the DAG fallback: in `compile_dag_org`
# the DEBATE seed's `debate`/`feedback` edges are prompt-context only, so
# every slot runs EXACTLY ONCE — the proposer states a position, the auditor
# rebuts, the planner adjudicates, and that's the whole "debate." The proposer
# never sees the auditor's rebuttal, so it can never defend or refine. That's
# a single review pass, not a debate.
#
# This compiler UNROLLS a fixed number of rounds into an ACYCLIC chain:
#
#     planner_brief
#       -> proposer_r1 -> auditor_r1
#       -> proposer_r2 -> auditor_r2      (rounds = DEBATE_DEFAULT_ROUNDS)
#       -> ...
#       -> planner_adjudicate -> END
#
# Each turn sees the FULL prior transcript, so round 2's proposer answers
# round 1's auditor, and the adjudicator sees every exchange. The planner
# speaks twice under ONE identity (brief + adjudicate) exactly like the HUB
# planner — one org_node per slot, several state-graph nodes.
#
# Termination is STRUCTURAL: the unrolled graph is acyclic and bounded by
# `rounds`, so an unattended debate can never loop forever (no langgraph
# recursion-limit plumbing needed — the default step budget covers the
# handful of nodes). This is the "explicit termination heuristic" the v0.1
# deferral note asked for: a hard, structural round cap.
# ---------------------------------------------------------------------------

DEBATE_DEFAULT_ROUNDS = 2

_DEBATE_BRIEF_NODE = "planner_brief"
_DEBATE_ADJUDICATE_NODE = "planner_adjudicate"

_DEBATE_PROPOSER_STANCE = (
    "Argue FOR the change: make the strongest concrete case that it should be "
    "done as the task specifies, and show the proposed change."
)
_DEBATE_AUDITOR_STANCE = (
    "Argue AGAINST it, or for tighter constraints: surface the risks, the "
    "regressions it could cause, and any simpler alternative."
)


def _debate_round_label(role: str, round_num: int) -> str:
    return f"{role}_r{round_num}"


def _format_debate_transcript(messages: list[dict]) -> str:
    if not messages:
        return "(the debate has not started yet)"
    return "\n\n".join(
        f"--- {m['node_label']} ({m['talent_id']}) ---\n{m['content']}"
        for m in messages
    )


def _make_debate_brief_node(talent: TalentSeed, caller: LLMCaller):
    def _node(state: OrgState) -> dict:
        prompt = (
            f"{talent['persona_prompt']}\n\n"
            f"TASK:\n{state['task']}\n\n"
            f"{_format_parent_trace(state.get('parent_trace', ''))}"
            "You are the FACILITATOR of a structured debate. A proposer will "
            "argue FOR a change and an auditor will argue AGAINST it (or for "
            "constraints); they exchange several rounds, then you adjudicate. "
            "Write a short brief (3-5 lines) framing exactly what is in scope, "
            "which tradeoffs the debate must resolve, and what you will judge "
            "the winner on. Name the concrete target.\n\n"
            f"{_SCOPE_ANCHOR}"
        )
        response = caller(prompt)
        new_msg = {
            "talent_id": talent["id"],
            "node_label": _DEBATE_BRIEF_NODE,
            "content": response,
        }
        return {
            "messages": state["messages"] + [new_msg],
            "artifacts": {**state["artifacts"], talent["id"]: response},
        }

    return _node


def _make_debate_turn_node(
    role: str, round_num: int, stance: str, talent: TalentSeed, caller: LLMCaller
):
    node_label = _debate_round_label(role, round_num)

    def _node(state: OrgState) -> dict:
        prompt = (
            f"{talent['persona_prompt']}\n\n"
            f"TASK:\n{state['task']}\n\n"
            f"{_format_parent_trace(state.get('parent_trace', ''))}"
            f"DEBATE SO FAR:\n{_format_debate_transcript(state['messages'])}\n\n"
            f"You are the {role.upper()} in round {round_num} of the debate. "
            f"{stance} Engage the OTHER side's latest points DIRECTLY — concede "
            f"what is correct, rebut what is not, and sharpen your position. Do "
            f"not merely repeat an earlier turn.\n\n"
            f"{_SCOPE_ANCHOR}"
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


def _make_debate_adjudicate_node(talent: TalentSeed, caller: LLMCaller):
    def _node(state: OrgState) -> dict:
        prompt = (
            f"{talent['persona_prompt']}\n\n"
            f"TASK:\n{state['task']}\n\n"
            f"{_format_parent_trace(state.get('parent_trace', ''))}"
            f"DEBATE TRANSCRIPT:\n{_format_debate_transcript(state['messages'])}\n\n"
            "You are the ADJUDICATOR; the debate is over. Render a verdict: "
            "which position prevails and WHY, the strongest point the losing "
            "side made (record it as a residual risk), and the concrete "
            "decision the team should act on. Keep it under 10 lines."
        )
        response = caller(prompt)
        new_msg = {
            "talent_id": talent["id"],
            "node_label": _DEBATE_ADJUDICATE_NODE,
            "content": response,
        }
        return {
            "messages": state["messages"] + [new_msg],
            "artifacts": {**state["artifacts"], talent["id"]: response},
        }

    return _node


def compile_debate_org(
    topology: SeedTopology,
    members: dict[str, TalentSeed],
    callers: dict[str, LLMCaller],
    *,
    checkpointer=None,
    rounds: int = DEBATE_DEFAULT_ROUNDS,
):
    """Compile the DEBATE topology into a bounded, multi-round debate graph.

    Execution: planner_brief -> (proposer -> auditor) x `rounds` ->
    planner_adjudicate -> END. The planner talent runs twice (brief +
    adjudicate) under one identity, like the HUB planner; the proposer and
    auditor each run once per round, every turn seeing the full transcript.

    `rounds` is a HARD structural cap (default DEBATE_DEFAULT_ROUNDS); the
    unrolled graph is acyclic, so the debate always terminates.
    """
    if topology.name != "debate":
        raise ValueError(
            f"compile_debate_org only handles topology 'debate'; got "
            f"{topology.name!r}. Use the specialized compiler for "
            f"{topology.name!r}."
        )
    required = {"proposer", "auditor", "planner"}
    have = {s.label for s in topology.slots}
    if not required.issubset(have):
        raise ValueError(
            f"debate topology must declare slots {sorted(required)}; got "
            f"{sorted(have)}"
        )
    if rounds < 1:
        raise ValueError(f"debate needs >= 1 round; got {rounds}")
    _validate_assignments(topology, members, callers)

    proposer_t = members["proposer"]
    auditor_t = members["auditor"]
    planner_t = members["planner"]
    planner_caller = callers[planner_t["id"]]

    graph = StateGraph(OrgState)
    graph.add_node(
        _DEBATE_BRIEF_NODE, _make_debate_brief_node(planner_t, planner_caller)
    )
    graph.add_node(
        _DEBATE_ADJUDICATE_NODE,
        _make_debate_adjudicate_node(planner_t, planner_caller),
    )
    for r in range(1, rounds + 1):
        graph.add_node(
            _debate_round_label("proposer", r),
            _make_debate_turn_node(
                "proposer", r, _DEBATE_PROPOSER_STANCE,
                proposer_t, callers[proposer_t["id"]],
            ),
        )
        graph.add_node(
            _debate_round_label("auditor", r),
            _make_debate_turn_node(
                "auditor", r, _DEBATE_AUDITOR_STANCE,
                auditor_t, callers[auditor_t["id"]],
            ),
        )

    # Fixed acyclic chain: brief -> (proposer_r -> auditor_r)* -> adjudicate.
    graph.add_edge(START, _DEBATE_BRIEF_NODE)
    prev = _DEBATE_BRIEF_NODE
    for r in range(1, rounds + 1):
        proposer_node = _debate_round_label("proposer", r)
        auditor_node = _debate_round_label("auditor", r)
        graph.add_edge(prev, proposer_node)
        graph.add_edge(proposer_node, auditor_node)
        prev = auditor_node
    graph.add_edge(prev, _DEBATE_ADJUDICATE_NODE)
    graph.add_edge(_DEBATE_ADJUDICATE_NODE, END)

    return graph.compile(checkpointer=checkpointer)


def make_debate_initial_state(task: str, parent_trace: str = "") -> OrgState:
    """DEBATE reuses the LINEAR OrgState (sequential, single-writer messages)."""
    return make_initial_state(task, parent_trace=parent_trace)


# ---------------------------------------------------------------------------
# Dispatcher
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# DAG compiler (v1.2 — handles company-template topologies + the v1.1
# analysis topologies parallel-fan-in / adversarial-triangle, which
# previously had no compiler and were inert when emitted by mutator
# topology_transplant).
# ---------------------------------------------------------------------------


def _topological_order(
    slot_labels: list[str],
    edges: list[tuple[str, str]],
) -> list[str] | None:
    """Kahn's algorithm. Returns slots in execution order; None if
    the edge set has a true cycle that breaks ordering.

    Cycles formed by `debate` / `feedback` edges are caller-broken
    BEFORE we get here — `compile_dag_org` strips them and uses only
    handoff + broadcast for ordering. So if THIS function sees a
    cycle, it's an actual ordering conflict, not a comm pattern.
    """
    indeg = {label: 0 for label in slot_labels}
    succ: dict[str, list[str]] = {label: [] for label in slot_labels}
    for src, dst in edges:
        if src not in indeg or dst not in indeg:
            return None
        indeg[dst] += 1
        succ[src].append(dst)
    ready = [label for label, n in indeg.items() if n == 0]
    out: list[str] = []
    while ready:
        # Stable order on ties (preserves slot-declaration order).
        ready.sort()
        node = ready.pop(0)
        out.append(node)
        for s in succ[node]:
            indeg[s] -= 1
            if indeg[s] == 0:
                ready.append(s)
    if len(out) != len(slot_labels):
        return None
    return out


def _make_dag_node(
    slot_label: str,
    talent: TalentSeed,
    caller: LLMCaller,
    inbound_labels: list[str],
):
    """Build the node fn for a DAG slot.

    The slot's prompt includes the outputs of any UPSTREAM slot
    (handoff/broadcast source) AND any DEBATE counterpart's prior
    output, AND any FEEDBACK source's prior output. The
    `inbound_labels` is the union of all those — order doesn't
    matter for the prompt.
    """

    def _node(state: DagOrgState) -> dict:
        prior_block = ""
        if inbound_labels:
            # Look up each upstream slot's last message by node_label
            # (the slot.label was registered as node name below).
            by_label = {m["node_label"]: m for m in state["messages"]}
            chunks = []
            for label in inbound_labels:
                msg = by_label.get(label)
                if msg is not None:
                    chunks.append(
                        f"--- {label} ({msg['talent_id']}) ---\n{msg['content']}"
                    )
            if chunks:
                prior_block = (
                    "UPSTREAM OUTPUTS (from slots feeding into yours):\n"
                    + "\n\n".join(chunks)
                    + "\n\n"
                )
        prompt = (
            f"{talent['persona_prompt']}\n\n"
            f"TASK:\n{state['task']}\n\n"
            f"{_format_parent_trace(state.get('parent_trace', ''))}"
            f"{prior_block}"
            f"{_SCOPE_ANCHOR}\n\n"
            f"Produce your output now."
        )
        response = caller(prompt)
        return {
            "messages": [
                {
                    "talent_id": talent["id"],
                    "node_label": slot_label,
                    "content": response,
                }
            ],
            "artifacts": {talent["id"]: response},
        }

    return _node


def compile_dag_org(
    topology: SeedTopology,
    members: dict[str, TalentSeed],
    callers: dict[str, LLMCaller],
    *,
    checkpointer=None,
):
    """Compile any DAG-shaped topology into a runnable LangGraph.

    Ordering: topological sort over `handoff` + `broadcast` edges
    (these define execution order). `debate` + `feedback` edges
    DON'T add to the ordering relation — they're caller-aware
    communication patterns that influence each downstream slot's
    prompt context (the slot sees the upstream slot's output as
    "UPSTREAM OUTPUTS") but they don't induce a cycle in the run
    schedule. This is a v1.2-m1.1 simplification: a future
    compiler (v1.3) can implement true debate rounds where slots
    re-run after seeing each other's first output. Today, debate
    semantically means "the second mover sees the first mover's
    output" — which is exactly what topological-sort already gives
    us when the debate edge is also paired with a handoff to a
    downstream judge.

    Used as the default fallback by `compile_org` when the topology
    name is not 'linear' or 'hub-and-spoke'.
    """
    if not topology.slots:
        raise ValueError(
            f"DAG compiler refuses empty topology {topology.name!r}"
        )
    _validate_assignments(topology, members, callers)

    slot_labels = [s.label for s in topology.slots]
    ordering_edges = [
        (e.src, e.dst)
        for e in topology.edges
        if e.pattern in ("handoff", "broadcast")
    ]
    order = _topological_order(slot_labels, ordering_edges)
    if order is None:
        raise ValueError(
            f"DAG compiler cannot order topology {topology.name!r}: "
            f"handoff/broadcast edges form a cycle"
        )

    # Inbound labels for prompt context: union over all edge kinds
    # (a debate-counterpart's output is shown to the other side even
    # though debate edges don't constrain execution order).
    inbound: dict[str, set[str]] = {label: set() for label in slot_labels}
    for edge in topology.edges:
        if edge.src in inbound and edge.dst in inbound:
            inbound[edge.dst].add(edge.src)

    # Count inbound ORDERING edges per slot (handoff/broadcast only).
    # A slot with >1 ordering inbound is a fan-in node: a node that
    # joins multiple upstream branches.
    ordering_indeg: dict[str, int] = {label: 0 for label in slot_labels}
    for _src, dst in ordering_edges:
        if dst in ordering_indeg:
            ordering_indeg[dst] += 1

    # DagOrgState (not OrgState): reducer-equipped messages/artifacts so
    # fan-in supersteps merge instead of raising InvalidUpdateError, and
    # sequential chains accumulate instead of replacing.
    graph = StateGraph(DagOrgState)
    for slot in topology.slots:
        talent = members[slot.label]
        caller = callers[talent["id"]]
        # `defer=True` on a fan-in node makes LangGraph hold it until no
        # other task is schedulable, then run it EXACTLY ONCE on the
        # fully-accumulated state. Without this, a fan-in whose upstream
        # branches finish in DIFFERENT supersteps (e.g. ADVERSARIAL_TRIANGLE's
        # judge: defender finishes one superstep before the debate second-
        # mover skeptic) fires once per arriving superstep — double-running
        # the join and letting its first run see incomplete upstream state.
        # LangGraph already fans in same-superstep branches once (e.g.
        # PARALLEL_FAN_IN's aggregator), so deferring those is a harmless
        # no-op; deferring is the topology-robust, edge-preserving join
        # barrier (no superstep math, no pruning of declared handoff edges,
        # so the debate fall-through ordering below is untouched).
        graph.add_node(
            slot.label,
            _make_dag_node(
                slot.label,
                talent,
                caller,
                sorted(inbound[slot.label]),  # sorted for prompt determinism
            ),
            defer=ordering_indeg[slot.label] > 1,
        )

    # Wire execution edges: every TRUE source gets START + the explicit
    # ordering_edges (so handoff/broadcast are respected) + a fall-
    # through chain for slots reachable only via debate/feedback.
    #
    # A "true source" is a slot with NO inbound edge of ANY kind
    # (`not inbound[label]`). Every one of them must start from START,
    # not just order[0]: when a topology has multiple independent
    # sources (e.g. reader AND proposer both handing off to runner),
    # giving only order[0] a START edge wrongly sequentializes the
    # other source after the previous topo node AND double-runs a
    # shared downstream (runner fires once per inbound chain).
    explicit_dsts = {dst for _, dst in ordering_edges}
    started: set[str] = set()
    for label in order:
        if not inbound[label]:
            graph.add_edge(START, label)
            started.add(label)
    # Entrypoint guarantee: a topology whose every slot has some inbound
    # edge (e.g. a mutual debate like ADVERSARIAL_TRIANGLE, where the two
    # debaters each cite the other) has NO true source, so the loop above
    # added no START edge. The topo head (`order[0]`) always has no inbound
    # ORDERING edge — it's a root of the execution DAG — so START it to
    # provide the entrypoint. The fall-through chain below then orders any
    # debate-only second mover after it, exactly as before this fix.
    if order[0] not in started:
        graph.add_edge(START, order[0])
    for src, dst in ordering_edges:
        graph.add_edge(src, dst)
    # Fall through any slot reachable ONLY via debate/feedback edges
    # (it has inbound edges, but none are ordering edges, so it's not
    # an explicit ordering dst and not a true source). Chain it after
    # the previous slot in topo order so a debate "second mover" still
    # runs after its counterpart and sees the prior output — preserving
    # debate/feedback semantics. True sources (handled above) and
    # explicit ordering dsts are skipped.
    for prev_label, label in zip(order, order[1:]):
        if label not in explicit_dsts and inbound[label]:
            graph.add_edge(prev_label, label)
    graph.add_edge(order[-1], END)

    return graph.compile(checkpointer=checkpointer)


def compile_org(
    topology: SeedTopology,
    members: dict[str, TalentSeed],
    callers: dict[str, LLMCaller],
    *,
    checkpointer=None,
    force_general: bool = False,
):
    """Route to the right compiler by topology name. Falls through
    to the v1.2 DAG compiler for any topology not matching the
    hand-coded LINEAR or HUB_AND_SPOKE shapes — that's how
    extracted company-template topologies (`company:*`) and the v1.1
    analysis topologies (`parallel-fan-in`, `adversarial-triangle`)
    run.

    `force_general` (v1.5 cycle 4): bypass the name special-casing and
    use the general DAG compiler regardless of name. This is the
    explicit affordance that replaces the v1.5-cycle-3 `~asis` rename
    hack — the empirical-apply gate runs a mutant (always DAG, novel
    name) against its base on the SAME compiler, so it forces the base
    onto the DAG path here rather than smuggling the intent through a
    derived name. `make_initial_state_for` takes the same flag so the
    state shape matches.
    """
    if not force_general:
        if topology.name == "linear":
            return compile_linear_org(
                topology, members, callers, checkpointer=checkpointer
            )
        if topology.name == "hub-and-spoke":
            return compile_hub_and_spoke_org(
                topology, members, callers, checkpointer=checkpointer
            )
        if topology.name == "debate":
            return compile_debate_org(
                topology, members, callers, checkpointer=checkpointer
            )
    return compile_dag_org(
        topology, members, callers, checkpointer=checkpointer
    )


def make_initial_state_for(
    topology: SeedTopology, task: str, parent_trace: str = "",
    *, force_general: bool = False,
):
    """Match the state shape the compiler expects.

    `force_general` (v1.5 cycle 4): must mirror `compile_org` — when the
    compiler is forced to the general DAG path, the state must be the
    DAG OrgState even for a hub-and-spoke-named topology, or the
    DAG-compiled graph would run with hub-shaped state.
    """
    if not force_general and topology.name == "hub-and-spoke":
        return make_hub_initial_state(task, parent_trace=parent_trace)
    # LINEAR + every DAG-shape (company-templates, parallel-fan-in,
    # adversarial-triangle) share OrgState.
    return make_initial_state(task, parent_trace=parent_trace)
