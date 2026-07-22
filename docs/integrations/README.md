# Using liquid-org from Claude Code & other agent frameworks

liquid-org is the **memory layer**, not another orchestrator. It decides *which
team to run* and remembers *which team worked*; your framework (or Claude Code)
*runs* that team. One universal pattern, three lines:

```
plan  →  (one agent per step, wired per edges)  →  record
```

- **`plan`** — `liquid-org plan` (CLI) or `compose_plan(...)` (Python). **Model-free,
  no API key.** Returns an OrgPlan: a topology + one persona per role, retrieved
  from the evolved pool (or freshly assembled).
- **run** — *your* framework instantiates one agent per `step` (using its
  `persona_prompt`) and wires them per the `edges`. liquid-org doesn't run the
  model; you do.
- **`record`** — `liquid-org record <graph_id> --ruff-ok --pytest-ok …` feeds the
  real grade back so good teams get reused next time.

![liquid-org integrations demo](./integration-demo.gif)

> One model-free OrgPlan consumed two ways — the language-agnostic adapter
> (`spawn_agent` per step, `wire_handoff` per edge) and a real LangGraph
> `StateGraph` compiled + executed from the plan. Static screenshot:
> [`integration-demo.svg`](./integration-demo.svg). Regenerate with
> `uv run python scripts/demo/build_gif.py --driver scripts/demo/integrations_demo.py …`.

```mermaid
flowchart LR
    T[task] --> P["liquid-org plan<br/>(model-free)"]
    POOL[(evolved pool<br/>graded orgs)] -. retrieve proven org .-> P
    P --> O["OrgPlan JSON<br/>topology · steps[persona] · edges"]
    O --> A{your runtime}
    A --> CC[Claude Code<br/>subagents]
    A --> LG[LangGraph]
    A --> CA[CrewAI]
    A --> AG[AutoGen]
    A --> OA[OpenAI Agents SDK]
    CC & LG & CA & AG & OA --> R["liquid-org record<br/>(real grade)"]
    R -. good teams get reused .-> POOL
```

## The OrgPlan contract

`plan`/`compose_plan` emit the same dict (verified against
`liquid_org/orchestrator.py::compose_plan`):

```json
{
  "graph_id": "g-…",
  "topology": "linear",
  "reused_from": "g-…" ,        // non-null = a past top-graded team was reused (learning!)
  "signature": {"decision_depth": "multi-step", "output_modality": "code-patch"},
  "steps": [{"ordinal": 0, "node_label": "reader", "role_hint": "code-reader",
             "talent_id": "t-code-reader", "persona_prompt": "…", "model_preference": "…"}],
  "edges": [{"src": "reader", "dst": "proposer", "pattern": "handoff"}]
}
```

`steps` arrive in runtime order. `edges.pattern` ∈ `handoff` · `broadcast` ·
`feedback` · `debate` (handoff/broadcast = src's output feeds dst; feedback =
spoke result returns to the hub to integrate; debate = peers argue then converge).
The adapter is always the same: **agent per `step`, wire per `edges`.**

## Runnable examples

All are model-free and self-contained — each copies the graded pool to a temp DB,
so `./liquid.db` is never mutated.

| Consumer | File | Status |
|---|---|---|
| **Any framework** (language-agnostic CLI) | [`examples/orgplan_to_any_framework.py`](../../examples/orgplan_to_any_framework.py) | runs ✓ — prints the exact `spawn_agent` / `wire_handoff` calls per step |
| **LangGraph** | [`examples/orgplan_to_langgraph.py`](../../examples/orgplan_to_langgraph.py) | runs ✓ — builds + invokes a real `StateGraph` from the OrgPlan |
| **CrewAI / AutoGen / OpenAI Agents SDK** | [`examples/orgplan_to_crewai_autogen_openai.py`](../../examples/orgplan_to_crewai_autogen_openai.py) | producer runs ✓; mappers are import-gated reference code (those deps aren't installed) |
| **Claude Code** (native skill) | [`skills/compose-org/SKILL.md`](../../skills/compose-org/SKILL.md) | the running Claude embodies the org — one subagent per talent |

```bash
uv run python examples/orgplan_to_any_framework.py    # CLI adapter — any framework
uv run python examples/orgplan_to_langgraph.py        # LangGraph StateGraph
uv run python examples/orgplan_to_crewai_autogen_openai.py
```

### 1 · Claude Code (native — no glue code)

Claude Code consumes liquid-org through the **compose-org skill**: the running
Claude classifies the task, calls `liquid-org plan`, then dispatches **one
subagent (Task tool) per talent** following `edges`, grades the result, and calls
`liquid-org record`. You don't write an adapter — the skill *is* the adapter. Full
protocol (scratchpad, per-subagent prompt template, the SCOPE anchor) in
[`skills/compose-org/SKILL.md`](../../skills/compose-org/SKILL.md).

### 2 · Any framework (CLI, language-agnostic)

Shell `liquid-org plan "<task>" --json`, parse the OrgPlan, and map it to your
framework's "spawn agent + wire handoffs" calls. `examples/orgplan_to_any_framework.py`
is the complete stdlib-only adapter — swap its `spawn_agent`/`wire_handoff` print
stubs for your real calls.

### 3 · LangGraph

`OrgPlan.steps → StateGraph nodes`, `OrgPlan.edges → add_edge`, `steps[0]/[-1] →
START/END`. `examples/orgplan_to_langgraph.py` compiles and invokes it with
model-free stub nodes; swapping a stub for a real `ChatAnthropic` node is a
one-line change (noted in the file).

### 4 · CrewAI / AutoGen / OpenAI Agents SDK

Same rule, their primitives:

| | agent per step | wire per edges | run |
|---|---|---|---|
| CrewAI | `Agent(role=role_hint, backstory=persona_prompt)` | `Task(context=[upstream])` + `Process.sequential\|hierarchical` | `crew.kickoff()` |
| AutoGen (AG2) | `AssistantAgent(name=node_label, system_message=persona_prompt)` | `handoffs=[…]` / `RoundRobinGroupChat` | `await team.run(...)` |
| OpenAI Agents SDK | `Agent(name, instructions=persona_prompt)` | `handoffs=[…]` | `await Runner.run(entry, task)` |

Then call `liquid-org record` with the real grade. Mapper code:
[`examples/orgplan_to_crewai_autogen_openai.py`](../../examples/orgplan_to_crewai_autogen_openai.py).

## Closing the loop

Whatever runtime you used, record the **measured** outcome so the pool evolves:

```bash
liquid-org record <graph_id> --db <same-db-as-plan> --ruff-ok --pytest-ok
#   --no-ruff-ok / --no-pytest-ok per the real checks · --ast-pass-rate F · --no-op
```

`plan` and `record` **must hit the same `--db`** — that DB is the cross-task
memory the whole system is built on.
