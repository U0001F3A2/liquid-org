"""Map a liquid-org OrgPlan onto CrewAI, AutoGen (AG2 / autogen-agentchat),
and the OpenAI Agents SDK.

UNIVERSAL RULE
    plan  →  (one agent per step, wired per edges)  →  record

`plan` is the MODEL-FREE OrgPlan from either the CLI

    $ liquid-org plan "<task>" --decision-depth multi-step \
          --output-modality code-patch --db "sqlite:///<your-copy>.db"

or the identical Python API (`compose_plan`, used below).

OrgPlan shape (verified against liquid_org/orchestrator.py::compose_plan):
    {"graph_id", "topology", "reused_from"|None,
     "signature": {"decision_depth", "output_modality"},
     "steps":  [{"ordinal","node_label","role_hint","talent_id",
                 "persona_prompt","model_preference"}],
     "edges":  [{"src","dst","pattern": handoff|broadcast|debate|feedback}]}

CrewAI / AutoGen / OpenAI-Agents are NOT dependencies of liquid-org, so the
three `to_*` mappers are import-gated reference code (not executed here). Only
the OrgPlan producer at the bottom runs — it's model-free.

Run (the producer half; copies the pool to a temp DB, never mutates ./liquid.db):
    uv run python examples/orgplan_to_crewai_autogen_openai.py
"""

from __future__ import annotations

import os
import shutil
import tempfile
from pathlib import Path
from typing import Any

from liquid_org.orchestrator import compose_plan
from liquid_org.store.db import make_engine

REPO = Path(__file__).resolve().parents[1]


def get_plan(task: str, db_url: str) -> dict[str, Any]:
    """The shared producer. Zero LLM calls."""
    return compose_plan(task, engine=make_engine(db_url),
                        decision_depth="multi-step",
                        output_modality="code-patch", prefer_reuse=True)


# ===========================================================================
# 1) CrewAI    docs: https://docs.crewai.com/en/learn/sequential-process
#    steps → Agent(role=role_hint, backstory=persona_prompt)
#    edges → Task ordering + context; Process.sequential|hierarchical
# ===========================================================================
def to_crewai(plan: dict[str, Any]):
    from crewai import Agent, Crew, Process, Task

    agents = {
        s["node_label"]: Agent(
            role=s["role_hint"],
            goal=f"Fulfil the '{s['node_label']}' slot of the org for this task.",
            backstory=s["persona_prompt"],          # the liquid-org persona
            verbose=True,
        )
        for s in plan["steps"]
    }
    incoming: dict[str, list[str]] = {}
    for e in plan["edges"]:
        incoming.setdefault(e["dst"], []).append(e["src"])

    tasks: dict[str, Task] = {}
    for s in sorted(plan["steps"], key=lambda x: x["ordinal"]):
        label = s["node_label"]
        tasks[label] = Task(
            description=f"[{s['role_hint']}] step of org graph {plan['graph_id']}.",
            expected_output=f"Output for the {label} slot.",
            agent=agents[label],
            context=[tasks[src] for src in incoming.get(label, []) if src in tasks],
        )
    process = Process.hierarchical if plan["topology"] == "star" else Process.sequential
    return Crew(
        agents=list(agents.values()),
        tasks=[tasks[s["node_label"]]
               for s in sorted(plan["steps"], key=lambda x: x["ordinal"])],
        process=process, verbose=True,
    )  # crew.kickoff() runs it → then call `liquid-org record`


# ===========================================================================
# 2) AutoGen / AG2 (autogen-agentchat >= 0.4)  docs: github.com/microsoft/autogen
#    steps → AssistantAgent(name=node_label, system_message=persona_prompt)
#    edges → handoffs graph / RoundRobinGroupChat over the run-ordered agents
# ===========================================================================
def to_autogen(plan: dict[str, Any]):
    from autogen_agentchat.agents import AssistantAgent
    from autogen_agentchat.conditions import MaxMessageTermination
    from autogen_agentchat.teams import RoundRobinGroupChat
    from autogen_ext.models.openai import OpenAIChatCompletionClient

    model_client = OpenAIChatCompletionClient(model="gpt-4o")
    outgoing: dict[str, list[str]] = {}
    for e in plan["edges"]:
        outgoing.setdefault(e["src"], []).append(e["dst"])

    agents = [
        AssistantAgent(
            name=s["node_label"], model_client=model_client,
            system_message=s["persona_prompt"],            # the liquid-org persona
            handoffs=outgoing.get(s["node_label"], []),    # edge-driven hand-off graph
        )
        for s in sorted(plan["steps"], key=lambda x: x["ordinal"])
    ]
    return RoundRobinGroupChat(
        agents, termination_condition=MaxMessageTermination(max_messages=len(agents) + 1),
    )  # await team.run(task=...) → then call `liquid-org record`


# ===========================================================================
# 3) OpenAI Agents SDK  docs: github.com/openai/openai-agents-python (handoffs)
#    steps → Agent(name=node_label, instructions=persona_prompt)
#    edges → handoffs=[...]; Runner.run(entry_agent, task)
# ===========================================================================
def to_openai_agents(plan: dict[str, Any]):
    from agents import Agent  # Runner used by the caller after this returns

    by_label = {s["node_label"]: s for s in plan["steps"]}
    outgoing: dict[str, list[str]] = {}
    for e in plan["edges"]:
        outgoing.setdefault(e["src"], []).append(e["dst"])

    built: dict[str, Any] = {}

    def build(label: str) -> Any:
        if label in built:
            return built[label]
        s = by_label[label]
        agent = Agent(
            name=label,
            instructions=s["persona_prompt"],                       # the persona
            handoffs=[build(d) for d in outgoing.get(label, [])],   # edge-driven handoffs
            model=s.get("model_preference"),
        )
        built[label] = agent
        return agent

    entry = min(plan["steps"], key=lambda x: x["ordinal"])["node_label"]
    return build(entry)  # await Runner.run(entry_agent, "<task>") → then `record`


if __name__ == "__main__":
    src = REPO / "liquid.db"
    fd, tmp = tempfile.mkstemp(prefix="liquid-integ-caos-", suffix=".db")
    os.close(fd)
    if src.exists():
        shutil.copy2(src, tmp)
    try:
        p = get_plan("Add input validation to the user signup REST endpoint",
                     f"sqlite:///{tmp}")
        print("graph_id    :", p["graph_id"])
        print("topology    :", p["topology"])
        print("reused_from :", p["reused_from"])
        print("steps       :", [s["node_label"] for s in p["steps"]])
        print("edges       :", [(e["src"], e["pattern"], e["dst"]) for e in p["edges"]])
        print("OK: OrgPlan produced model-free; the three to_* mappers are import-gated.")
    finally:
        for q in Path(tmp).parent.glob(Path(tmp).name + "*"):
            q.unlink(missing_ok=True)
