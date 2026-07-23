"""Org compiler tests — LINEAR topology end-to-end with mocked LLMs."""

from __future__ import annotations

from dataclasses import dataclass, field

import pytest

from liquid_org.composition.llm import LLMCaller
from liquid_org.orgs.seeds import LINEAR, DEBATE, HUB_AND_SPOKE, SeedEdge, SeedTopology
from liquid_org.runtime.compiler import (
    compile_linear_org,
    make_initial_state,
)
from liquid_org.talents.seeds import SEED_TALENTS


@dataclass
class RecordingLLM:
    """Fake LLMCaller that records prompts and returns a canned response."""

    canned: str
    prompts: list[str] = field(default_factory=list)

    def __call__(self, prompt: str, *, max_tokens: int = 2048, **kwargs) -> str:
        self.prompts.append(prompt)
        return self.canned


def _members_for(topology: SeedTopology) -> dict[str, "dict"]:
    """Pick a real seed talent for each slot via role_hint."""
    by_role = {seed["id"].removeprefix("t-"): seed for seed in SEED_TALENTS}
    return {slot.label: by_role[slot.role_hint] for slot in topology.slots}


def _callers_for(members: dict[str, dict], canned: dict[str, str]) -> dict[str, LLMCaller]:
    return {
        talent["id"]: RecordingLLM(canned=canned[node_label])
        for node_label, talent in members.items()
    }


def test_linear_compile_and_invoke_runs_all_nodes_in_order():
    members = _members_for(LINEAR)
    canned = {
        "reader": "READER: file overview",
        "proposer": "PROPOSER: diff hunk",
        "runner": "RUNNER: 5 passed",
        "auditor": "AUDITOR: 0 ruff violations",
    }
    callers = _callers_for(members, canned)
    app = compile_linear_org(LINEAR, members, callers)

    out = app.invoke(make_initial_state("Refactor auth/login.py"))

    # All 4 talents ran, exactly once, in topology order.
    assert [m["node_label"] for m in out["messages"]] == [
        "reader",
        "proposer",
        "runner",
        "auditor",
    ]
    # Each emitted its canned content.
    assert [m["content"] for m in out["messages"]] == [
        canned["reader"],
        canned["proposer"],
        canned["runner"],
        canned["auditor"],
    ]
    # Artifacts dict has one entry per talent.
    assert set(out["artifacts"].values()) == set(canned.values())


def test_each_node_sees_prior_outputs_in_its_prompt():
    """Downstream talents must be able to read upstream's outputs."""
    members = _members_for(LINEAR)
    canned = {
        "reader": "READER_OUTPUT",
        "proposer": "PROPOSER_OUTPUT",
        "runner": "RUNNER_OUTPUT",
        "auditor": "AUDITOR_OUTPUT",
    }
    callers = _callers_for(members, canned)
    app = compile_linear_org(LINEAR, members, callers)

    app.invoke(make_initial_state("Refactor auth/login.py"))

    # The auditor's prompt should contain ALL three prior outputs.
    auditor_caller = callers[members["auditor"]["id"]]
    assert len(auditor_caller.prompts) == 1
    auditor_prompt = auditor_caller.prompts[0]
    assert "READER_OUTPUT" in auditor_prompt
    assert "PROPOSER_OUTPUT" in auditor_prompt
    assert "RUNNER_OUTPUT" in auditor_prompt
    # And NOT its own (it hasn't spoken yet).
    assert "AUDITOR_OUTPUT" not in auditor_prompt
    # The reader's prompt has no prior outputs.
    reader_caller = callers[members["reader"]["id"]]
    assert "(none)" in reader_caller.prompts[0]


def test_parent_trace_appears_in_every_talent_prompt():
    """v0.4: when retrieval matches a parent, all 4 LINEAR talents must see
    the trace excerpt — that's the mechanism gap from v0.3.2 (matcher saw
    traces, executor was blind)."""
    members = _members_for(LINEAR)
    canned = {label: f"{label.upper()}_OUT" for label in members}
    callers = _callers_for(members, canned)
    app = compile_linear_org(LINEAR, members, callers)

    trace = "PARENT_TEAM_DID_X_AND_FAILED_AT_Y"
    app.invoke(make_initial_state("Refactor module", parent_trace=trace))

    for label, talent in members.items():
        prompts = callers[talent["id"]].prompts
        assert len(prompts) == 1, f"{label} should run exactly once"
        assert trace in prompts[0], f"{label} prompt missing parent_trace"
        assert "PRIOR TEAM TRACE" in prompts[0], f"{label} missing section header"


def test_empty_parent_trace_omits_section_entirely():
    """OFF mode + ON-no-match: prompts must not gain an empty PRIOR TEAM
    TRACE section (regression-safety vs v0.3 prompts)."""
    members = _members_for(LINEAR)
    canned = {label: f"{label.upper()}_OUT" for label in members}
    callers = _callers_for(members, canned)
    app = compile_linear_org(LINEAR, members, callers)

    app.invoke(make_initial_state("Refactor module"))  # default parent_trace=""

    for label, talent in members.items():
        prompts = callers[talent["id"]].prompts
        assert "PRIOR TEAM TRACE" not in prompts[0], (
            f"{label} prompt gained an empty TRACE section"
        )


def test_scope_anchor_in_every_worker_prompt():
    """v1.6 follow-up A: every worker talent's prompt must carry the SCOPE
    anchor, so a tool-using talent stays on the composed task (does not lint
    the whole repo, does not stop to ask 'which file?'). Asserts the literal
    `_SCOPE_ANCHOR` is wired into each prompt — not a paraphrase that could
    drift from what talents actually receive."""
    from liquid_org.runtime.compiler import _SCOPE_ANCHOR

    members = _members_for(LINEAR)
    canned = {label: f"{label.upper()}_OUT" for label in members}
    callers = _callers_for(members, canned)
    app = compile_linear_org(LINEAR, members, callers)

    app.invoke(make_initial_state("Refactor auth/login.py::login"))

    for label, talent in members.items():
        prompt = callers[talent["id"]].prompts[0]
        assert _SCOPE_ANCHOR in prompt, f"{label} prompt missing SCOPE anchor"
        # The no-question, no-broadening intent must reach the talent verbatim.
        assert "runs unattended" in prompt
        assert "do not broaden" in prompt.lower()


def test_compile_rejects_non_linear_topology():
    members = _members_for(HUB_AND_SPOKE)
    callers = {t["id"]: RecordingLLM("") for t in members.values()}
    with pytest.raises(ValueError, match="only handles topology 'linear'"):
        compile_linear_org(HUB_AND_SPOKE, members, callers)
    with pytest.raises(ValueError, match="only handles topology 'linear'"):
        compile_linear_org(DEBATE, _members_for(DEBATE), {
            t["id"]: RecordingLLM("") for t in _members_for(DEBATE).values()
        })


def test_compile_rejects_empty_topology():
    """Regression: compile_linear_org indexed slots[0]/slots[-1] with no
    empty-slots guard, so an empty topology raised a confusing IndexError.
    It now refuses with a clear ValueError, matching the DAG compiler."""
    empty = SeedTopology(name="linear", description="empty", slots=(), edges=())
    with pytest.raises(ValueError, match="refuses empty topology"):
        compile_linear_org(empty, {}, {})


def test_compile_rejects_missing_member():
    members = _members_for(LINEAR)
    del members["proposer"]
    callers = {t["id"]: RecordingLLM("") for t in members.values()}
    with pytest.raises(ValueError, match="no member assigned to slot 'proposer'"):
        compile_linear_org(LINEAR, members, callers)


def test_compile_rejects_missing_caller():
    members = _members_for(LINEAR)
    callers = {
        t["id"]: RecordingLLM("") for t in members.values() if t["id"] != "t-refactor-proposer"
    }
    with pytest.raises(ValueError, match="no LLM caller for talent 't-refactor-proposer'"):
        compile_linear_org(LINEAR, members, callers)


def test_compile_rejects_topology_with_non_handoff_edge_called_linear():
    """A topology *named* linear but with a debate edge is malformed."""
    bad = SeedTopology(
        name="linear",
        description="malformed",
        slots=LINEAR.slots,
        edges=(SeedEdge("reader", "proposer", "debate"),) + LINEAR.edges[1:],
    )
    members = _members_for(bad)
    callers = {t["id"]: RecordingLLM("") for t in members.values()}
    with pytest.raises(ValueError, match="only handoff edges"):
        compile_linear_org(bad, members, callers)
