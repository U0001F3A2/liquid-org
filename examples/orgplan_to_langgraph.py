"""Map a liquid-org OrgPlan onto a LangGraph StateGraph (MODEL-FREE).

What this proves: liquid-org's `compose_plan(...)` produces a topology +
per-node personas (the OrgPlan), and that plan maps 1:1 onto LangGraph's
StateGraph primitives:

    OrgPlan.steps  → StateGraph nodes (one per step, in `ordinal` order)
    OrgPlan.edges  → StateGraph edges (LINEAR `handoff` → sequential chain)
    step[0]        → entry point   (START → first node)
    step[-1]       → finish point  (last node → END)

Both halves are MODEL-FREE:
  - compose_plan does ZERO LLM calls (deterministic compose-without-run);
  - each node body is a STUB that appends a trace line. Swapping a stub for a
    real LLM is a one-line change: replace the stub body with e.g.
        ChatAnthropic(model=step["model_preference"]).invoke(
            [SystemMessage(step["persona_prompt"]), HumanMessage(state["task"])])
    and write its content back into state.

Run (self-contained — copies the graded pool to a temp DB, never mutating
./liquid.db, then cleans up):
    uv run python examples/orgplan_to_langgraph.py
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

REPO = Path(__file__).resolve().parents[1]
SAMPLE_TASK = "Add retry logic to the HTTP client and write tests"


class OrgState(TypedDict):
    task: str
    # `trace` accumulates across nodes via the operator.add reducer.
    trace: Annotated[list[str], operator.add]


def _make_stub_node(node_label: str, role_hint: str):
    """A MODEL-FREE node body proving the WIRING (one trace line). Swapping in a
    real LLM is a one-line change — see the module docstring."""
    def _node(state: OrgState) -> dict:
        return {"trace": [f"<{node_label}: acted as {role_hint}>"]}
    return _node


def build_graph_from_orgplan(plan: dict):
    """Translate an OrgPlan dict into a compiled LangGraph StateGraph."""
    builder = StateGraph(OrgState)
    steps = sorted(plan["steps"], key=lambda s: s["ordinal"])
    for step in steps:  # OrgPlan.steps → nodes (names = node_labels)
        builder.add_node(step["node_label"],
                         _make_stub_node(step["node_label"], step["role_hint"]))
    for edge in plan["edges"]:  # OrgPlan.edges → StateGraph edges
        builder.add_edge(edge["src"], edge["dst"])
    builder.add_edge(START, steps[0]["node_label"])
    builder.add_edge(steps[-1]["node_label"], END)
    return builder.compile()


def main() -> None:
    # Temp COPY of the graded pool (carries the corpus so reused_from can be
    # non-null); the real ./liquid.db is never touched.
    src = REPO / "liquid.db"
    fd, tmp = tempfile.mkstemp(prefix="liquid-integ-lg-", suffix=".db")
    os.close(fd)
    if src.exists():
        shutil.copy2(src, tmp)
    try:
        plan = compose_plan(
            SAMPLE_TASK,
            engine=make_engine(f"sqlite:///{tmp}"),
            decision_depth="multi-step",
            output_modality="code-patch",
        )

        print("=== OrgPlan ===")
        print(f"graph_id    : {plan['graph_id']}")
        print(f"topology    : {plan['topology']}")
        print(f"reused_from : {plan['reused_from']}")
        print(f"signature   : {plan['signature']}")
        print("steps       :")
        for s in sorted(plan["steps"], key=lambda x: x["ordinal"]):
            print(f"  [{s['ordinal']}] {s['node_label']:<10} role={s['role_hint']:<16} "
                  f"model={s['model_preference']}")
        print("edges       :")
        for e in plan["edges"]:
            print(f"  {e['src']} --{e['pattern']}--> {e['dst']}")

        graph = build_graph_from_orgplan(plan)
        final_state = graph.invoke({"task": SAMPLE_TASK, "trace": []})

        print("\n=== LangGraph execution order (from shared state) ===")
        for i, line in enumerate(final_state["trace"]):
            print(f"  {i}. {line}")
    finally:
        for p in Path(tmp).parent.glob(Path(tmp).name + "*"):
            p.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
