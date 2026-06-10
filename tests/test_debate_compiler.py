"""DEBATE compiler tests — bounded multi-round argue + adjudication.

The DEBATE topology used to collapse to a single DAG pass (each slot ran once,
debate edges were prompt-context only). `compile_debate_org` makes it a real,
BOUNDED debate: planner_brief -> (proposer -> auditor) x rounds ->
planner_adjudicate, every turn seeing the full transcript, terminating by
construction (acyclic unrolled graph).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pytest

from liquid_org.composition.llm import LLMCaller
from liquid_org.orgs.seeds import DEBATE, LINEAR, SeedSlot, SeedTopology
from liquid_org.runtime.compiler import (
    DEBATE_DEFAULT_ROUNDS,
    compile_debate_org,
    compile_org,
    make_debate_initial_state,
)
from liquid_org.talents.seeds import SEED_TALENTS


@dataclass
class RecordingLLM:
    """Fake LLMCaller that records prompts and returns a per-node canned reply."""

    canned: str
    prompts: list[str] = field(default_factory=list)

    def __call__(self, prompt: str, *, max_tokens: int = 2048, **kwargs) -> str:
        self.prompts.append(prompt)
        return self.canned


def _members_for(topology: SeedTopology) -> dict[str, dict]:
    by_role = {seed["id"].removeprefix("t-"): seed for seed in SEED_TALENTS}
    return {slot.label: by_role[slot.role_hint] for slot in topology.slots}


def _callers_for(members: dict[str, dict], canned: dict[str, str]) -> dict[str, LLMCaller]:
    # One caller PER TALENT. The planner talent backs both the brief and the
    # adjudicate node, so its caller records two prompts.
    return {
        talent["id"]: RecordingLLM(canned=canned.get(label, f"out:{label}"))
        for label, talent in members.items()
    }


# ---------------------------------------------------------------------------
# Round sequencing
# ---------------------------------------------------------------------------


def test_debate_runs_brief_then_rounds_then_adjudicate():
    members = _members_for(DEBATE)
    callers = _callers_for(members, {})
    app = compile_debate_org(DEBATE, members, callers, rounds=2)

    final = app.invoke(make_debate_initial_state("Refactor m.py::f"))

    # 6 messages: brief + (proposer, auditor) x 2 + adjudicate, in order.
    assert [m["node_label"] for m in final["messages"]] == [
        "planner_brief",
        "proposer_r1",
        "auditor_r1",
        "proposer_r2",
        "auditor_r2",
        "planner_adjudicate",
    ]


def test_debate_planner_runs_exactly_twice_under_one_identity():
    members = _members_for(DEBATE)
    callers = _callers_for(members, {})
    app = compile_debate_org(DEBATE, members, callers, rounds=2)
    app.invoke(make_debate_initial_state("x"))

    planner_caller = callers[members["planner"]["id"]]
    # Brief + adjudicate — the planner speaks twice (like the HUB planner).
    assert len(planner_caller.prompts) == 2
    proposer_caller = callers[members["proposer"]["id"]]
    auditor_caller = callers[members["auditor"]["id"]]
    assert len(proposer_caller.prompts) == 2  # one per round
    assert len(auditor_caller.prompts) == 2


def test_debate_rounds_are_configurable_and_bounded():
    members = _members_for(DEBATE)
    for rounds in (1, 3):
        callers = _callers_for(members, {})
        app = compile_debate_org(DEBATE, members, callers, rounds=rounds)
        final = app.invoke(make_debate_initial_state("x"))
        # brief + 2*rounds turns + adjudicate. Acyclic graph => always
        # terminates; the message count is the hard structural bound.
        assert len(final["messages"]) == 2 + 2 * rounds


# ---------------------------------------------------------------------------
# Transcript visibility (the whole point of a debate)
# ---------------------------------------------------------------------------


def test_each_turn_sees_the_prior_transcript():
    members = _members_for(DEBATE)
    canned = {
        "planner": "BRIEF_TEXT",
        "proposer": "PROPOSER_SAYS",
        "auditor": "AUDITOR_REBUTS",
    }
    callers = _callers_for(members, canned)
    app = compile_debate_org(DEBATE, members, callers, rounds=2)
    app.invoke(make_debate_initial_state("x"))

    proposer_caller = callers[members["proposer"]["id"]]
    auditor_caller = callers[members["auditor"]["id"]]

    # Auditor round 1 must SEE the proposer's round-1 argument (real rebuttal).
    assert "PROPOSER_SAYS" in auditor_caller.prompts[0]
    # Proposer round 2 must SEE the auditor's round-1 rebuttal (real defense).
    assert "AUDITOR_REBUTS" in proposer_caller.prompts[1]
    # The adjudicator (planner's 2nd turn) must see BOTH sides' arguments.
    adjudicate_prompt = callers[members["planner"]["id"]].prompts[1]
    assert "PROPOSER_SAYS" in adjudicate_prompt
    assert "AUDITOR_REBUTS" in adjudicate_prompt


def test_debate_parent_trace_reaches_every_node():
    members = _members_for(DEBATE)
    callers = _callers_for(members, {})
    app = compile_debate_org(DEBATE, members, callers, rounds=2)

    trace = "PARENT_DEBATE_PICKED_X"
    app.invoke(make_debate_initial_state("task", parent_trace=trace))

    for talent in members.values():
        for prompt in callers[talent["id"]].prompts:
            assert trace in prompt
            assert "PRIOR TEAM TRACE" in prompt


def test_debate_turns_carry_scope_anchor():
    """v1.6 follow-up A consistency: proposer/auditor are tool-using talents in
    debate too, so their turn prompts must carry the SCOPE anchor."""
    from liquid_org.runtime.compiler import _SCOPE_ANCHOR

    members = _members_for(DEBATE)
    callers = _callers_for(members, {})
    app = compile_debate_org(DEBATE, members, callers, rounds=1)
    app.invoke(make_debate_initial_state("Refactor m.py::f"))

    for role in ("proposer", "auditor"):
        assert _SCOPE_ANCHOR in callers[members[role]["id"]].prompts[0]


# ---------------------------------------------------------------------------
# Guards
# ---------------------------------------------------------------------------


def test_debate_compiler_rejects_wrong_topology():
    members = _members_for(LINEAR)
    callers = {t["id"]: RecordingLLM("") for t in members.values()}
    with pytest.raises(ValueError, match="only handles topology 'debate'"):
        compile_debate_org(LINEAR, members, callers)


def test_debate_compiler_requires_proposer_auditor_planner_slots():
    malformed = SeedTopology(
        name="debate",
        description="missing auditor",
        slots=(SeedSlot("proposer", "refactor-proposer"), SeedSlot("planner", "planner")),
        edges=(),
    )
    members = _members_for(malformed)
    callers = {t["id"]: RecordingLLM("") for t in members.values()}
    with pytest.raises(ValueError, match="must declare slots"):
        compile_debate_org(malformed, members, callers)


def test_debate_compiler_rejects_zero_rounds():
    members = _members_for(DEBATE)
    callers = {t["id"]: RecordingLLM("") for t in members.values()}
    with pytest.raises(ValueError, match=">= 1 round"):
        compile_debate_org(DEBATE, members, callers, rounds=0)


def test_default_rounds_constant_is_at_least_two():
    # A debate with < 2 rounds has no back-and-forth (proposer states, auditor
    # rebuts once, done). The default must give a real exchange.
    assert DEBATE_DEFAULT_ROUNDS >= 2


# ---------------------------------------------------------------------------
# Dispatcher + topology selection
# ---------------------------------------------------------------------------


def test_compile_org_routes_debate_to_debate_compiler():
    members = _members_for(DEBATE)
    callers = _callers_for(members, {})
    app = compile_org(DEBATE, members, callers)  # not force_general
    labels = [m["node_label"] for m in app.invoke(make_debate_initial_state("x"))["messages"]]
    # Debate-shaped node labels (multi-round), NOT a single DAG pass.
    assert "planner_brief" in labels
    assert "proposer_r1" in labels and "auditor_r1" in labels
    assert "planner_adjudicate" in labels


def test_compile_org_debate_force_general_uses_dag_fallback():
    # The empirical-apply gate forces the general DAG compiler regardless of
    # name; debate must still route to DAG there (single pass), not the debate
    # compiler.
    members = _members_for(DEBATE)
    callers = _callers_for(members, {})
    app = compile_org(DEBATE, members, callers, force_general=True)
    labels = [m["node_label"] for m in app.invoke(make_debate_initial_state("x"))["messages"]]
    # Routed to the DAG compiler (single pass): node labels are plain slot
    # labels, never the debate compiler's per-round labels. (The DAG compiler
    # uses OrgState without a messages reducer, so only the last node's message
    # survives — we assert on the LABEL SHAPE, not the count.)
    assert labels  # something ran
    assert not any("_r" in label for label in labels)  # no proposer_r1/auditor_r1
    assert set(labels).issubset({"proposer", "auditor", "planner"})


def test_pick_seed_topology_returns_debate_for_debate_depth():
    from liquid_org.orchestrator import _pick_seed_topology

    assert _pick_seed_topology({"decision_depth": "debate"}).name == "debate"
    assert _pick_seed_topology({"decision_depth": "one-shot"}).name == "linear"
    assert _pick_seed_topology({"decision_depth": "multi-step"}).name == "hub-and-spoke"
