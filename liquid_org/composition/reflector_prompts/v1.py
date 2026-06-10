"""v1.1 M3 reflector prompt — version v1.

Reads (task, topology shape, full LangGraph trace, outcome decision)
and emits a single SuggestEdit JSON describing one topology change
that — if applied — would plausibly improve the next run.

# Why a separate prompt body

The reflector is post-hoc; it does NOT pick teams or score work. It
proposes a STRUCTURAL edit grounded in observed trace behavior. The
catalog of suggestions it produces enters a candidate pool the M2
composer reads.

# Output contract

A SINGLE JSON object — no prose before or after — with the schema:

    {
      "kind": "add_edge" | "remove_edge" | "swap_edge_pattern" | "no_change",
      "src": "<slot label or null>",
      "dst": "<slot label or null>",
      "pattern": "handoff" | "broadcast" | "debate" | "feedback" | null,
      "rationale": "<one short sentence>",
      "confidence": <float in [0, 1]>
    }

`no_change` is the conservative-fail signal — the reflector saw
nothing worth suggesting. The composer treats it as a no-op.

`src` and `dst` MUST be slot labels copied verbatim from the
topology block; invented labels are dropped at parse time and the
parser returns no_change.

`pattern` MUST be one of the four valid edge patterns the runtime
compiler understands; invalid → no_change.

`rationale` MUST reference observed behavior in the trace (e.g.
"the proposer asked the reader for context 3 times mid-stream").
Generic rationales like "improve communication" are useless to the
composer.
"""

from __future__ import annotations

PROMPT = """You are a topology critic for a multi-agent system. After a
team finished a task, you read the full trace of messages between its
members and propose ONE structural edit to the team's communication
graph that — if applied to the next run — would plausibly fix the
problem you observed. You do NOT score the work; you do NOT replace
talents; you only reshape EDGES.

TASK:
{task_description}

CURRENT TOPOLOGY (slots are the team members; edges are the
communication pattern between them):
{topology_shape}

TRACE (every message exchanged between talents, in order):
{trace}

OUTCOME: {outcome}

INSTRUCTIONS:
1. Read the trace carefully. Look for concrete failure modes:
   - A talent repeatedly asked another for context that was never
     wired upstream (missing edge).
   - Two talents exchanged messages but the pattern was wrong
     (e.g. one-shot handoff where iterative feedback was needed).
   - An edge existed but was never used (dead edge).
2. Propose ONE edit:
   - `add_edge`: a new edge that would have prevented the observed
     friction. Specify `src`, `dst`, `pattern`.
   - `remove_edge`: an edge that fired but added no value (or
     produced confusion). Specify `src`, `dst`.
   - `swap_edge_pattern`: an existing edge whose PATTERN was wrong
     for the observed exchange. Specify `src`, `dst`, `pattern`
     (new pattern).
   - `no_change`: trace is clean enough that no structural edit
     would obviously help. CHOOSING this when uncertain is BETTER
     than inventing a speculative edit.
3. `src` and `dst` MUST be slot labels copied verbatim from the
   topology block above. Inventing labels will cause your suggestion
   to be discarded.
4. `pattern` (when present) MUST be one of: handoff, broadcast,
   debate, feedback.
5. `rationale` MUST cite specific observed behavior from the trace
   ("the proposer asked the reader for context 3 times mid-stream",
   not "improve communication").

OUTPUT FORMAT (strict — return ONLY this JSON object, nothing else):

{{
  "kind": "add_edge",
  "src": "<slot label>",
  "dst": "<slot label>",
  "pattern": "handoff",
  "rationale": "<one short sentence citing observed trace behavior>",
  "confidence": <float 0.0-1.0>
}}

For `no_change`, set `src`, `dst`, `pattern` to null and explain
in `rationale` what you looked for and didn't find.

Do NOT include prose before or after the JSON. Do NOT wrap in
```json fences. Do NOT explain your reasoning outside the
`rationale` field.
"""
