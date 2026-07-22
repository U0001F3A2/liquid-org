"""HUB_AND_SPOKE compiler tests — parallel fan-out + fan-in with reducers."""

from __future__ import annotations

from dataclasses import dataclass, field

import pytest

from liquid_org.composition.llm import LLMCaller
from liquid_org.orgs.seeds import HUB_AND_SPOKE, LINEAR
from liquid_org.runtime.compiler import (
    compile_hub_and_spoke_org,
    compile_linear_org,
    compile_org,
    make_hub_initial_state,
    make_initial_state_for,
)
from liquid_org.talents.seeds import SEED_TALENTS


@dataclass
class RecordingLLM:
    canned: str
    prompts: list[str] = field(default_factory=list)

    def __call__(self, prompt: str, *, max_tokens: int = 2048, **kwargs) -> str:
        self.prompts.append(prompt)
        return self.canned


def _members_for_hub() -> dict[str, dict]:
    by_role = {seed["id"].removeprefix("t-"): seed for seed in SEED_TALENTS}
    return {slot.label: by_role[slot.role_hint] for slot in HUB_AND_SPOKE.slots}


def _callers_for(members: dict[str, dict], canned: dict[str, str]) -> dict[str, LLMCaller]:
    return {
        talent["id"]: RecordingLLM(canned=canned.get(node_label, f"output:{node_label}"))
        for node_label, talent in members.items()
    }


def test_hub_invokes_planner_twice_and_each_spoke_once():
    members = _members_for_hub()
    canned = {
        "planner": "PLANNER OUTPUT",
        "reader": "READER OUTPUT",
        "proposer": "PROPOSER OUTPUT",
        "runner": "RUNNER OUTPUT",
        "auditor": "AUDITOR OUTPUT",
    }
    callers = _callers_for(members, canned)
    app = compile_hub_and_spoke_org(HUB_AND_SPOKE, members, callers)

    final = app.invoke(make_hub_initial_state("Refactor auth"))

    # 6 messages total: 1 brief + 4 spokes + 1 integrate.
    labels = [m["node_label"] for m in final["messages"]]
    assert labels.count("planner_brief") == 1
    assert labels.count("planner_integrate") == 1
    for spoke in ("reader", "proposer", "runner", "auditor"):
        assert labels.count(spoke) == 1, f"{spoke} ran {labels.count(spoke)} times"
    assert len(labels) == 6

    # The planner caller was invoked exactly twice (brief + integrate).
    planner_caller = callers[members["planner"]["id"]]
    assert len(planner_caller.prompts) == 2


def test_hub_spokes_see_planner_brief_in_their_prompt():
    members = _members_for_hub()
    canned = {
        "planner": "BRIEF_TEXT_marker",
        "reader": "r",
        "proposer": "p",
        "runner": "ru",
        "auditor": "a",
    }
    callers = _callers_for(members, canned)
    app = compile_hub_and_spoke_org(HUB_AND_SPOKE, members, callers)
    app.invoke(make_hub_initial_state("x"))

    for spoke_label in ("reader", "proposer", "runner", "auditor"):
        talent_id = members[spoke_label]["id"]
        spoke_caller = callers[talent_id]
        # Each spoke runs exactly once.
        assert len(spoke_caller.prompts) == 1
        assert "BRIEF_TEXT_marker" in spoke_caller.prompts[0]


def test_hub_spokes_carry_scope_anchor():
    """v1.6 follow-up A: HUB spokes run the same tool-using talents as LINEAR
    (proposer, auditor, ...), so they must carry the SCOPE anchor too — the
    drift is a property of the talent, not the topology."""
    from liquid_org.runtime.compiler import _SCOPE_ANCHOR

    members = _members_for_hub()
    callers = _callers_for(members, {})
    app = compile_hub_and_spoke_org(HUB_AND_SPOKE, members, callers)
    app.invoke(make_hub_initial_state("Refactor m.py::f"))

    for spoke_label in ("reader", "proposer", "runner", "auditor"):
        prompt = callers[members[spoke_label]["id"]].prompts[0]
        assert _SCOPE_ANCHOR in prompt, f"{spoke_label} spoke missing SCOPE anchor"


def test_hub_integrate_sees_all_four_spoke_outputs():
    members = _members_for_hub()
    canned = {
        "planner": "BRIEF",
        "reader": "READER_OUT",
        "proposer": "PROPOSER_OUT",
        "runner": "RUNNER_OUT",
        "auditor": "AUDITOR_OUT",
    }
    callers = _callers_for(members, canned)
    app = compile_hub_and_spoke_org(HUB_AND_SPOKE, members, callers)
    app.invoke(make_hub_initial_state("x"))

    planner_caller = callers[members["planner"]["id"]]
    integrate_prompt = planner_caller.prompts[1]  # second call = integrate
    for out in ("READER_OUT", "PROPOSER_OUT", "RUNNER_OUT", "AUDITOR_OUT"):
        assert out in integrate_prompt, f"integrate missing {out!r}"


def test_hub_rejects_wrong_topology():
    members = {slot.label: SEED_TALENTS[0] for slot in LINEAR.slots}
    callers = {SEED_TALENTS[0]["id"]: RecordingLLM("")}
    with pytest.raises(ValueError, match="only handles 'hub-and-spoke'"):
        compile_hub_and_spoke_org(LINEAR, members, callers)


def test_compile_org_dispatches_to_right_compiler():
    linear_members = {
        slot.label: next(t for t in SEED_TALENTS if t["id"] == f"t-{slot.role_hint}")
        for slot in LINEAR.slots
    }
    linear_callers = {t["id"]: RecordingLLM("") for t in linear_members.values()}
    # No exception means the dispatcher routed correctly.
    compile_org(LINEAR, linear_members, linear_callers)
    compile_org(HUB_AND_SPOKE, _members_for_hub(), _callers_for(_members_for_hub(), {}))


def test_compile_org_falls_through_unknown_topology_to_dag_compiler():
    """v1.2-m1.1 behavior change: compile_org no longer RAISES on
    unknown topology names — it falls through to compile_dag_org.
    This is what makes company-template extractions (`company:*`)
    and the v1.1 analysis topologies (parallel-fan-in,
    adversarial-triangle) runnable. The pre-v1.2 raise meant those
    topologies were inert when emitted by mutator topology_transplant.
    """
    # PARALLEL_FAN_IN has no specialized compiler (unlike linear / hub-and-spoke
    # / debate), so it must fall through to the DAG compiler. (DEBATE is no
    # longer a valid stand-in here: as of v1.6 it has its own compiler.)
    from liquid_org.orgs.seeds import PARALLEL_FAN_IN

    by_role = {t["id"].removeprefix("t-"): t for t in SEED_TALENTS}
    members = {slot.label: by_role[slot.role_hint] for slot in PARALLEL_FAN_IN.slots}
    callers = {t["id"]: RecordingLLM("") for t in members.values()}
    # No raise: DAG compiler accepts PARALLEL_FAN_IN's broadcast/handoff edges.
    graph = compile_org(PARALLEL_FAN_IN, members, callers)
    assert graph is not None


def test_make_initial_state_for_returns_matching_shape():
    linear_state = make_initial_state_for(LINEAR, "task")
    hub_state = make_initial_state_for(HUB_AND_SPOKE, "task")
    assert linear_state["messages"] == []
    assert hub_state["messages"] == []
    assert "planner_brief" in hub_state  # HUB-specific field
    assert "planner_brief" not in linear_state
    # v0.4: both shapes carry parent_trace (default empty).
    assert linear_state["parent_trace"] == ""
    assert hub_state["parent_trace"] == ""


def test_hub_parent_trace_reaches_brief_spokes_and_integrate():
    """v0.4: HUB's planner_brief, every spoke, AND the integrate node must
    all see parent_trace when retrieval matched a parent graph."""
    members = _members_for_hub()
    canned = {label: f"{label.upper()}_OUT" for label in members}
    callers = _callers_for(members, canned)
    app = compile_hub_and_spoke_org(HUB_AND_SPOKE, members, callers)

    trace = "PARENT_HUB_TEAM_PICKED_BRIEF_Z"
    app.invoke(make_hub_initial_state("Refactor auth", parent_trace=trace))

    # Planner ran twice (brief + integrate); BOTH prompts should contain trace.
    planner_caller = callers[members["planner"]["id"]]
    assert len(planner_caller.prompts) == 2
    assert all(trace in p for p in planner_caller.prompts), (
        "planner brief + integrate must see parent_trace"
    )
    for spoke in ("reader", "proposer", "runner", "auditor"):
        spoke_caller = callers[members[spoke]["id"]]
        assert trace in spoke_caller.prompts[0], f"{spoke} prompt missing trace"


def test_compile_linear_still_works_alongside_hub():
    """Regression: adding HUB shouldn't break LINEAR."""
    members = {
        slot.label: next(t for t in SEED_TALENTS if t["id"] == f"t-{slot.role_hint}")
        for slot in LINEAR.slots
    }
    callers = {t["id"]: RecordingLLM(f"out:{t['id']}") for t in members.values()}
    app = compile_linear_org(LINEAR, members, callers)
    from liquid_org.runtime.compiler import make_initial_state

    final = app.invoke(make_initial_state("x"))
    assert len(final["messages"]) == 4
