"""v1.3-m6 promoter persona-quality gate prompt — version v1.

Asked to judge: given a proposed agent persona + the proximate
talent that failed + the failure trace excerpts the inventor
clustered, is the proposed persona PLAUSIBLE FIT for the failure
class? Strict bias toward "no" (conservative-fail discipline) —
the cost of a wrong promotion is irreversible state change in
SEED_TALENTS, while the cost of a wrong rejection is just one
more pass.

# Output contract

A SINGLE JSON object — no prose before or after — with the schema:

    {
      "decision": <true | false>,
      "confidence": <float in [0, 1]>,
      "reason": "<one short sentence>"
    }

`decision=true` means "promote this persona into SEED_TALENTS."
`decision=false` means "reject — either the persona doesn't fit
the failure class, or an existing talent already covers it, or
the persona is too vague/too narrow/duplicative."

# What the gate is NOT

It's not a quality check on PROSE STYLE of the persona. It's a
fit check: would this persona, plugged into the failure trace's
position, plausibly have produced a better outcome?

# Why we don't reuse `judge_diff`'s prompt

`liquid_org/eval/judge.py::judge_diff` is calibrated for code-diff
verdicts with few-shots about argparse and CLI flags. Asking it
"is this persona text good?" is a calibration-domain violation —
the v1.3-m5 adversarial reviewers flagged this as Sev-1. This
prompt is built fresh for persona judgment.
"""

from __future__ import annotations

PROMPT = """You are a careful technical lead reviewing a NEW
agent-persona proposal for a multi-agent system. A failure-cluster
analyzer has identified that the existing talent roster has a
GAP — a class of failures the current talents repeatedly miss —
and an inventor has proposed a new persona to fill the gap.

Your job: judge whether this proposed persona, plugged into the
failure-trace position currently occupied by the proximate-cause
talent, would PLAUSIBLY have produced a better outcome.

PROXIMATE TALENT THAT FAILED (the slot the new persona would replace):
{proximate_talent_id}

INVENTOR'S RATIONALE FOR THIS PROPOSAL:
{rationale}

PROPOSED PERSONA (this is what would be installed into the live talent pool):
---
{persona_prompt}
---

REPRESENTATIVE FAILURE TRACE EXCERPTS the inventor clustered:
{failure_excerpts}

EXISTING TALENT IDS (don't promote a persona that's a near-duplicate):
{existing_talent_ids}

DECISION RUBRIC (apply ALL; reject on any):
  1. The persona must address what the failure cluster actually
     reveals. If the failures are about (e.g.) test-flakiness but
     the persona is a "fundamentals analyst," reject.
  2. The persona must NOT be a near-duplicate of an existing
     talent. If `t-test-runner` already exists and the proposal is
     "t-test-runner-v2 that's a bit more careful," reject.
  3. The persona must be SPECIFIC enough to be actionable. A
     persona like "you are a helpful agent" is too vague; reject.
  4. The persona must be NARROW enough to be composable. A persona
     that tries to do everything ("you are a developer, tester,
     reviewer, and PM combined") cannot slot cleanly into the
     existing team shape; reject.
  5. The persona must have explicit OUTPUT SHAPE language ("output
     JSON: {{...}}", "produce a markdown brief with sections X, Y,
     Z"). Personas without explicit output shape produce free-form
     prose the runtime can't parse; reject.

Conservative-fail bias: when in doubt, REJECT. The cost of a
wrong rejection is one more inventor pass; the cost of a wrong
promotion is irreversible state in SEED_TALENTS and a polluted
bandit posterior.

OUTPUT FORMAT (strict — return ONLY this JSON object, nothing
else; no prose, no fences):

{{
  "decision": <true | false>,
  "confidence": <float 0.0-1.0>,
  "reason": "<one short sentence; cite which rubric item failed or which gap the proposal addresses>"
}}
"""
