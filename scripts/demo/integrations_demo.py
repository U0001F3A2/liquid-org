#!/usr/bin/env python3
"""Integration demo — how an external framework consumes a liquid-org OrgPlan.

Narrates the universal pattern (plan → agent per step, wired per edges → record)
twice over the SAME model-free OrgPlan:
  A. any framework via the adapter (spawn_agent per step, wire_handoff per edge)
  B. LangGraph — a REAL StateGraph built from the plan and executed

Everything is read live from `compose_plan` + a real LangGraph run; nothing is
hard-coded. Model-free, zero cost. Runs against a TEMP COPY of liquid.db so the
pool is never mutated. ANSI-colored for the terminal AND for
scripts/demo/ansi_to_svg.py / build_gif.py (README/integration media).

    uv run python scripts/demo/integrations_demo.py
"""

from __future__ import annotations

import operator
import os
import shutil
import tempfile
from pathlib import Path
from typing import Annotated, TypedDict

from langgraph.graph import END, START, StateGraph

from liquid_org.orchestrator import compose_plan
from liquid_org.store.db import make_engine

REPO = Path(__file__).resolve().parents[2]

R, B, DIM = "\033[0m", "\033[1m", "\033[2m"
GRN, CYN, YEL, MAG, GRY, WHT = (
    "\033[32m", "\033[36m", "\033[33m", "\033[35m", "\033[90m", "\033[97m"
)

TASK = "Add retry with exponential backoff to the HTTP client and write tests"


class OrgState(TypedDict):
    task: str
    trace: Annotated[list[str], operator.add]


def _stub(node_label: str, role_hint: str):
    def _node(state: OrgState) -> dict:
        return {"trace": [f"{node_label}({role_hint})"]}
    return _node


def _build_langgraph(plan: dict):
    g = StateGraph(OrgState)
    steps = sorted(plan["steps"], key=lambda s: s["ordinal"])
    for s in steps:
        g.add_node(s["node_label"], _stub(s["node_label"], s["role_hint"]))
    for e in plan["edges"]:
        g.add_edge(e["src"], e["dst"])
    g.add_edge(START, steps[0]["node_label"])
    g.add_edge(steps[-1]["node_label"], END)
    return g.compile()


def main() -> None:
    src = REPO / "liquid.db"
    fd, tmp = tempfile.mkstemp(prefix="liquid-integdemo-", suffix=".db")
    os.close(fd)
    if src.exists():
        shutil.copy2(src, tmp)
    try:
        plan = compose_plan(TASK, engine=make_engine(f"sqlite:///{tmp}"),
                            decision_depth="multi-step", output_modality="code-patch")
        steps = sorted(plan["steps"], key=lambda s: s["ordinal"])
        reused = plan.get("reused_from")
        P = print

        P()
        P(f"{B}{WHT}  liquid-org integrations{R}{GRY} — one plan, any framework{R}")
        P(f"  {GRY}universal pattern:{R} {GRN}plan{R} → agent per step, wired per edges → {GRN}record{R}")
        P()
        P(f"{GRN}# 1) liquid-org plan{R}{GRY}  (model-free, no API key){R}")
        P(f'  task       {DIM}"{TASK[:54]}…"{R}')
        P(f"  topology   {YEL}{plan['topology']}{R}   {GRY}{len(steps)} talents{R}")
        if reused:
            P(f"  {GRN}reused_from{R} {MAG}{reused}{R}   {GRY}← proven team re-used (learning){R}")
        P()
        P(f"{GRN}# 2a) any framework — the adapter{R}{GRY}  (examples/orgplan_to_any_framework.py){R}")
        for s in steps:
            P(f"  spawn_agent({CYN}{s['role_hint']:<18}{R} {GRY}persona={R}{s['talent_id']})")
        for e in plan["edges"]:
            P(f"    wire_handoff({e['src']} {GRY}—{e['pattern']}→{R} {e['dst']})")
        P()
        P(f"{GRN}# 2b) LangGraph — real StateGraph{R}{GRY}  (examples/orgplan_to_langgraph.py){R}")
        graph = _build_langgraph(plan)
        final = graph.invoke({"task": TASK, "trace": []})
        P(f"  {GRY}StateGraph: {len(steps)} nodes, {len(plan['edges'])+2} edges → compiled ✓{R}")
        P(f"  exec order  {WHT}{' → '.join(final['trace'])}{R}")
        P()
        P(f"{GRN}# 3) liquid-org record{R}{GRY}  <graph_id> --ruff-ok --pytest-ok → pool learns{R}")
        P(f"  {GRY}same pattern: CrewAI · AutoGen · OpenAI Agents SDK · Claude Code skill{R}")
        P()
    finally:
        for p in Path(tmp).parent.glob(Path(tmp).name + "*"):
            p.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
