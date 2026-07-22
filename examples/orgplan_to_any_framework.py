#!/usr/bin/env python3
"""liquid-org → ANY-framework adapter (language-agnostic CLI path).

A COMPLETE, dependency-free (stdlib only) consumer any agent framework can copy.
It treats `liquid-org plan` as a MODEL-FREE planner: shell out, parse the OrgPlan
JSON, wire the steps from the edges, and emit the EXACT agent spec a framework
would instantiate per step (role_hint, persona_prompt, model_preference) plus
which prior outputs feed it.

It does NOT run an LLM — it shows the WIRING only: OrgPlan JSON → "spawn agent +
wire handoffs" calls. Replace the `spawn_agent`/`wire_handoff` print stubs with
your framework's real calls (AutoGen ConversableAgent, CrewAI Agent+Task,
LangGraph node+edge, Claude Agent SDK subagent, …).

Edge-pattern semantics (grounded in liquid_org/orchestrator.py + orgs/seeds.py):
steps are returned in runtime order (Kahn topo-sort over handoff/broadcast edges;
debate/feedback are comm patterns, not ordering constraints). So:
  - handoff / broadcast (src→dst): src's output is an INPUT to dst.
  - feedback (spoke→planner): spoke result is fed BACK to the hub to integrate.
  - debate: peers exchange arguments before converging.

Run (self-contained; copies the graded pool to a temp DB so ./liquid.db is
never mutated, then cleans up):
    uv run python examples/orgplan_to_any_framework.py
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
DATAFLOW = ("handoff", "broadcast")  # an edge of this kind: src's output feeds dst


def _temp_db_url() -> tuple[str, str | None]:
    """A temp COPY of ./liquid.db (carries the graded corpus so reused_from can
    be non-null) — never the real pool. Returns (db_url, path_to_clean_up)."""
    src = REPO / "liquid.db"
    fd, name = tempfile.mkstemp(prefix="liquid-integ-", suffix=".db")
    os.close(fd)
    if src.exists():
        shutil.copy2(src, name)
    return f"sqlite:///{name}", name


def fetch_org_plan(task, db_url, *, decision_depth="multi-step",
                   output_modality="code-patch", no_reuse=False):
    """Shell `liquid-org plan ... --json` and parse the OrgPlan dict.

    MODEL-FREE: `plan` makes no LLM call and needs no API key. `no_reuse=True`
    forces fresh assembly (so reuse doesn't collapse every task onto the same
    top-graded team). CLI exit codes: 0 ok, 2 usage, 1 runtime failure.
    """
    cmd = ["uv", "run", "liquid-org", "plan", task,
           "--decision-depth", decision_depth,
           "--output-modality", output_modality,
           "--db", db_url, "--json"]
    if no_reuse:
        cmd.append("--no-reuse")
    proc = subprocess.run(cmd, cwd=REPO, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(
            f"liquid-org plan failed (exit {proc.returncode}):\n{proc.stderr}"
        )
    return json.loads(proc.stdout)


def inputs_by_step(plan):
    """node_label → incoming (src, pattern) data-flow feeds, plus feedback-into."""
    feeds = defaultdict(list)
    feedback_into = defaultdict(list)
    for e in plan["edges"]:
        if e["pattern"] in DATAFLOW:
            feeds[e["dst"]].append((e["src"], e["pattern"]))
        elif e["pattern"] == "feedback":
            feedback_into[e["dst"]].append(e["src"])
    return feeds, feedback_into


def adapt(plan):
    """Turn an OrgPlan into the spawn/wire calls any framework would make.

    Here the calls are print stubs. Swap them for your framework's primitives.
    """
    feeds, feedback_into = inputs_by_step(plan)

    print("=" * 72)
    print(f"OrgPlan  graph_id={plan['graph_id']}")
    print(f"  topology   : {plan['topology']}")
    sig = plan["signature"]
    print(f"  signature  : decision_depth={sig['decision_depth']} "
          f"output_modality={sig['output_modality']}")
    if plan["reused_from"]:
        print(f"  reused_from: {plan['reused_from']}  "
              f"← REUSED a previously top-graded team")
    else:
        print("  reused_from: None  ← freshly assembled team")
    print("=" * 72)

    for step in plan["steps"]:  # already in runtime order
        label = step["node_label"]
        incoming = feeds.get(label, [])
        print(f"\n[step {step['ordinal']}] spawn_agent(")
        print(f"    node_label       = {label!r}")
        print(f"    role_hint        = {step['role_hint']!r}")
        print(f"    talent_id        = {step['talent_id']!r}")
        print(f"    model_preference = {step['model_preference']!r}")
        persona = step["persona_prompt"]
        print(f"    persona_prompt   = {persona[:80]!r}…  ({len(persona)} chars)")
        print("  )")
        if not incoming:
            print(f"    inputs: task only (entry node; nothing feeds {label})")
        else:
            for src, pattern in incoming:
                print(f"    wire_handoff(from={src!r}, to={label!r}, pattern={pattern!r})"
                      f"  → {src}'s output is an INPUT to {label}")
        if feedback_into.get(label):
            spokes = ", ".join(feedback_into[label])
            print(f"    INTEGRATE: collects feedback from [{spokes}] (hub integrate phase)")

    print("\n" + "-" * 72)
    print("Wiring summary (edges):")
    for e in plan["edges"]:
        print(f"  {e['src']:>10}  --{e['pattern']:>9}-->  {e['dst']}")
    print("-" * 72)


def main():
    db_url, cleanup = _temp_db_url()
    try:
        scenarios = [
            # reuse ON → shows the "good teams get reused" signal (reused_from set)
            ("Add retry with exponential backoff to the HTTP client and cover it with tests",
             "multi-step", "code-patch", False),
            # reuse OFF → fresh assembly can yield a coordinator topology, exercising
            # the planner→spokes (handoff) + spokes→planner (feedback) wiring
            ("Build a planner that fans out subtasks to parallel workers then integrates results",
             "multi-step", "code-patch", True),
        ]
        for task, depth, modality, no_reuse in scenarios:
            print(f"\n### TASK: {task}")
            plan = fetch_org_plan(task, db_url, decision_depth=depth,
                                  output_modality=modality, no_reuse=no_reuse)
            adapt(plan)
    finally:
        if cleanup:
            for p in Path(cleanup).parent.glob(Path(cleanup).name + "*"):
                p.unlink(missing_ok=True)


if __name__ == "__main__":
    sys.exit(main())
