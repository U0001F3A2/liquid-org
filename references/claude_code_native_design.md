# Making liquid-org Claude Code Native — Design Doc

**Status:** DESIGN ONLY (not built). Decision pending. Drafted 2026-06-03 on main @ `4f7f31b`.
**Question answered:** "How would we make this Claude Code native?"
**Note:** the first draft of this doc was wrong in three load-bearing ways; an
adversarial architecture review (grounded in the code) corrected it. §9 records
what changed and why, so the reasoning is auditable. Read §0 then §6/§7.

---

## 0. TL;DR (corrected)

Two facts, both grounded in the actual code, set the whole answer:

1. **liquid-org's "topology wedge" mostly does not run today.** Only **LINEAR**
   and **HUB_AND_SPOKE** are real executing topologies. `debate` is remapped to
   HUB before it ever reaches a compiler (`orchestrator.py:916`,
   *"DEBATE compiler is v0.2; fallback for now"*), and the generic DAG compiler
   orders only `handoff`/`broadcast` edges (`compiler.py:506`) while DEBATE /
   ADVERSARIAL_TRIANGLE seeds use `debate`/`feedback` edges (`seeds.py:91-94`),
   so they collapse to a **single pass, no rounds** (`compiler.py:486-492` admits
   it). **Real DEBATE is net-new work on *any* substrate — it is not a wedge we
   currently have and could lose.**
2. **Claude Code's only programmable, headless multi-agent primitive is the Agent
   SDK coordinator + roster — depth-1 fan-out** (no agent↔agent messaging, no
   recursive delegation). It natively expresses HUB / PARALLEL_FAN_IN and cannot
   natively express multi-hop or cyclic topologies.

Because the topologies that CC *can't* do natively are also the ones liquid-org
*doesn't actually do yet*, the heavy "swap the runtime to the Agent SDK" plan is
**over-engineered and premature** (and the corpus it would prove out on is empty —
`liquid.db` has zero tables). The grounded recommendation:

- **Now — Citizen layer (S):** expose `compose_and_run` / matcher / org-store as
  an **MCP server**; add **hooks** for the self-evolution gates; package as a
  **plugin**. 90% of the visible "native" value, no runtime change.
- **Then, only if dogfooding shows it's the bottleneck — "A-lite" (M):** a
  **tools-enabled `ClaudeCodeCaller` variant** (talents get bash/file/MCP tools —
  just stop passing `--tools ""`, `llm.py:328`) + a **~150-line async
  orchestrator** sibling to `compile_org` that calls the existing callers in
  topology order. This is "native agents as nodes, liquid-org owns the graph"
  **without** the Agent SDK, a new `AgentRuntime` protocol, or server-side sessions.
- **Real DEBATE / TRIANGLE / cyclic DAG:** a separate, scoped, net-new task —
  build it once, on whichever substrate; it is not free on LangGraph today either.
- **Do NOT** build a heavy `ClaudeAgentRuntime` on the Agent SDK as the primary
  runtime: it's XL, premature (empty corpus), and its main justification (a
  six-topology wedge) is two-and-a-half single-pass topologies in the real code.

---

## 1. The two seams (corrected)

liquid-org was designed for a runtime swap: `contracts/02_org_graph.md` stores
`runtime_config = {"runtime":"langgraph"}`, leaving room for a future plug-in runtime.
Two plug-in points:

| Seam | Symbol (verified) | "Native" means | Status |
|---|---|---|---|
| **LLMCaller** — one model call per talent | `LLMCaller` Protocol (`composition/llm.py:29`, one-shot `(prompt)->text`); `LLMFactory` (`orchestrator.py:64`) | the talent's *model call* goes through Claude Code | ✅ **done** — `ClaudeCodeCaller` shells to `claude -p` (`llm.py:275`) |
| **runtime/compiler** — executes the *topology* | `compile_org` (`compiler.py:559`) builds the `StateGraph` **directly** and invokes with **`checkpointer=None`** (`orchestrator.py:~1216`, `compiler.py:150/296/476/564`) | the *topology executor* is Claude Code | ❌ open — LangGraph only |

**Two corrections vs the first draft:** (a) the `StateGraph` is built in
`compiler.py`, *not* via `runtime/langgraph_adapter.py` — that file is an **unused
40-line echo PoC** (the only `SqliteSaver` user; nothing imports it). (b) The live
path runs **with no checkpointer** (`store/db.py:3-5`: *"LangGraph's checkpointer
is… intentionally NOT used"*). So **there is no state-replay machinery in the live
path to lose** — a plain async loop is at persistence parity today. This *helps*
the lightweight option.

The unit that changes is still small: `_make_talent_node` (`compiler.py:104`)
wraps one `caller(prompt)` call.

---

## 2. The hard constraint (CC native capabilities, 2026)

From a current capability audit (Claude Agent SDK / managed-agents docs, via the
claude-code-guide — external facts, not yet repo-grounded, flagged as such):

| Mechanism | Topology | Programmable from Python? | Headless? | Runtime substrate? |
|---|---|---|---|---|
| **Subagents** (`.claude/agents/*.md`) | parent→child, depth-1 | No (CC invokes) | No | No |
| **Agent SDK multiagent** | coordinator + ≤20 roster, depth-1 | **Yes** | **Yes** | fan-out only |
| **Agent Teams** | lead + teammates w/ messaging | No (CLI-only) | No | No |
| **Plugins / MCP** | tools, not orchestration | partial | yes | No |
| **Hooks** | event gating | bash/validation | yes | No |

The only programmable, headless multi-agent primitive (Agent SDK coordinator) is
**depth-1 fan-out** — natively HUB / PARALLEL_FAN_IN, **not** multi-hop or cyclic.

---

## 3. Three depths of "native" — recalibrated

- **Depth 1 — Native transport (shipped):** `ClaudeCodeCaller` → `claude -p`. Floor, crossed.
- **Depth 2 — Native nodes, liquid-org orchestrates:** talents are native agents;
  liquid-org owns the graph. **BUT** (§4) this needs *no Agent SDK* — the shipped
  `ClaudeCodeCaller` + an async orchestrator gets ~80% of it; the genuinely-new
  bit (talents with tools) is a CLI flag, not a substrate. This is "A-lite."
- **Depth 3 — Native orchestration (CC coordinator runs the org):** natively
  HUB / PARALLEL_FAN_IN. It *cannot* do multi-hop/cyclic — but **neither does
  liquid-org today**, so Depth 3 loses far less than the first draft claimed. It
  remains a poor *primary* runtime because real DEBATE (when built) wouldn't fit,
  but it's a legitimate fast path for fan-out orgs.

---

## 4. "A-lite": native nodes without the Agent SDK (the real Depth-2)

The first draft proposed an `AgentRuntime`/`AgentSession` protocol + Agent SDK
adapter. That's ceremony: `LLMCaller` is one-shot and stateless, the blackboard
lives in `OrgState` threaded by **LangGraph reducers** (`compiler.py:42-76`), and
introducing per-agent server-side session state creates a *second* state store to
keep consistent with the blackboard. Don't. Instead:

1. **Tools-enabled caller variant.** `ClaudeCodeCaller` already shells to
   `claude -p` but passes `--tools ""` (`llm.py:328`), forcing narrator-only. A
   sibling caller that *enables* the tool harness (bash, file read/write/edit,
   structured output, MCP) turns each talent into a real tool-using agent. This is
   a **caller variant**, fully orthogonal to the runtime — and it closes the
   long-standing "talents are LLM-narrator-only" gap (CHANGELOG "Unreleased") on
   its own. Effort: **S**.
2. **Async orchestrator sibling to `compile_org`.** ~150 lines that walk the
   topology (reusing `compile_org`'s routing/validation) and call the existing
   callers in order, writing to a plain dict blackboard instead of a `StateGraph`.
   `runtime_config={"runtime":"async"}` selects it; LangGraph stays default.
   Effort: **M** (for LINEAR + HUB + single-pass DAG — i.e. parity with what runs
   today). No checkpointer to reimplement (§1).

Together these give "native tool-using agents as nodes, liquid-org owns the graph"
at a fraction of the heavy plan's cost — **no Agent SDK, no new protocol, no
session-state model**.

**Real DEBATE / TRIANGLE / cyclic DAG is a separate net-new task** (re-run slots
across rounds, adjudicate) — needed on LangGraph *or* async *or* SDK equally; it
was always deferred (`compiler.py:486`). Scope it on its own when a task actually
needs it; it is not part of "going native."

---

## 5. The native-citizen layer (ship first — highest value/cost)

Orthogonal to runtime, the native-citizen layer wraps existing entry points:

1. **MCP server** exposing `compose_and_run(task)`, `match_org(sig)`,
   `list_talents()`, `propose_mutation(...)` → any Claude Code session (or agent)
   drives liquid-org; bidirectionally, talents consume MCP tools as their `tools`
   (`contracts/01_talent.md:14`). Largely a thin adapter. **S–M.**
2. **Hooks** for the self-evolution gates. *Caveat (verify before relying):* a
   `PostToolUse(Edit/Write)` hook fires on **Claude Code's** tool use, which is
   not necessarily where liquid-org's internal auto-merge decision lives (the gate
   stack in `orchestration/self_mod.py` is quorum/diversity/rollback-ledger logic,
   not file-write interception). Confirm the hook fires at the gate before rating
   this beyond a spike. **S** if it lines up.
3. **Plugin packaging** (skills + the MCP server + agent defs). **S.**

---

## 6. Recommendation (corrected)

**B now, then A-lite if dogfooding justifies it — and never the heavy SDK runtime
as primary.**

1. **Citizen layer (§5)** — immediate, cheap, no runtime risk. Makes liquid-org a
   first-class CC ecosystem citizen.
2. **Dogfood the existing runtime to generate a corpus.** The acceptance gate for
   any runtime change is "proves out on a corpus," and there is none today
   (`liquid.db` empty). The current LangGraph + `ClaudeCodeCaller` path already
   produces corpus; run it.
3. **A-lite (§4)** *if* dogfooding shows talents-as-narrators is the real
   bottleneck: tools-enabled caller + thin async orchestrator.
4. **Real DEBATE/cyclic topologies** as their own scoped task, when a task needs
   them — substrate-independent.

**Rejected:** the heavy `ClaudeAgentRuntime`/Agent SDK runtime as the primary
substrate (XL, premature, justified by a wedge the code doesn't have).

---

## 7. Build sequence & effort (corrected)

| Step | Effort | Notes |
|---|---|---|
| MCP server over `compose_and_run`/matcher/org-store (§5.1) | **S–M** | immediate native-citizen value; no runtime change |
| Self-evo hooks (§5.2) | **S** | *verify the hook fires where the gate lives first* |
| Plugin packaging (§5.3) | **S** | bundles the above |
| — dogfood the current runtime to get a corpus — | — | gates everything below |
| Tools-enabled `ClaudeCodeCaller` variant (§4.1) | **S** | drop `--tools ""`; closes narrator-only gap; orthogonal |
| Async `compile_org` sibling for LINEAR/HUB/DAG-1pass (§4.2) | **M** | no checkpointer to reimplement; `runtime_config` flag-gated |
| Real DEBATE/TRIANGLE/cyclic rounds | **M–L** | net-new on ANY substrate; separate scoped task |
| ~~Heavy `ClaudeAgentRuntime` + `AgentSession` on Agent SDK~~ | ~~XL~~ | **not recommended** — over-engineered, premature |

Each lands as a small flag-gated PR with the flag-off-byte-identity +
baseline-no-regression discipline used for v1.5 and the registry/critic imports.

---

## 8. Why this shape (the trap)

The seductive move is "run liquid-org on Claude Code's multiagent." It fails twice:
it can't express the cyclic/multi-hop topologies that *would* be the differentiator
**and those don't run today anyway**, so you'd pay XL to port LINEAR+HUB to a
depth-1 substrate and *still* owe the real-DEBATE work. Native where it's cheap
(the tool harness, the MCP cockpit, distribution), liquid-org-owned where the value
is (the graph semantics, composition, evolution feedback). The external
AutoScientists system is the same *external* shape (native agents as nodes under an
orchestrator that owns the graph) — a directional sanity-check, **not** a
de-risking of this specific build (no such runtime exists in this repo).

---

## 9. Design corrections

First draft → corrected, each grounded:

- **"Six-topology wedge" → LINEAR + HUB (+ single-pass DAG).** DEBATE remapped to
  HUB and never selected (`orchestrator.py:916`); DEBATE/TRIANGLE edges don't
  induce ordering (`compiler.py:506`, `seeds.py:91`). The "wedge we'd lose"
  argument was defending topologies that don't execute.
- **"We'd lose LangGraph state-replay" → there is none in the live path.**
  `checkpointer=None` everywhere live; `SqliteSaver` only in the unused
  `langgraph_adapter.py` PoC. Removed the false cost; it helps A-lite.
- **"Generalize LLMCaller → AgentRuntime (S, pure refactor)" → not a pure
  refactor, and unnecessary.** It changes the state-ownership model (blackboard
  reducers vs session state). Replaced with the no-protocol A-lite.
- **"Validated by AutoScientists" → directional external analogy, not
  validation.** In-repo, "AutoScientists" is only the dead-end-registry import.
- **Heavy runtime "L" → XL and premature** (must *build* the deferred topologies;
  empty corpus). Demoted out of the recommendation.

The recommendation flipped from *"B-now-then-heavy-A"* to *"B-now,
dogfood-to-corpus, then A-lite, and build real DEBATE separately."*
