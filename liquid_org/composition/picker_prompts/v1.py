"""v1.2-m2 template-picker prompt — version v1.

Asks the LLM to pick the top-K (template_name, task_type) extraction
hints best suited for a given task description, drawing from a
catalog summary the caller provides. The picker REPLACES the hand-
curated 1:1 task→template mapping; outputs are graded by downstream
gates (judge stack, bandit posteriors) so over time the picker's
prompt + model can be re-calibrated on what actually wins.

# Output contract

A SINGLE JSON object — no prose before or after — with the schema:

    {
      "picks": [
        {
          "template": "<template_name>",
          "task_type": "<task_type>",
          "confidence": <float in [0, 1]>,
          "reasoning": "<one short sentence>"
        },
        ...
      ]
    }

The list MUST be ranked by descending confidence and MUST contain at
most `top_k` entries (the caller specifies K). Empty `picks` is the
correct response when no catalog entry fits — conservative-fail
discipline (v0.9 precedent): the picker prefers "no fit" over
"forcing a wrong template."

`template` and `task_type` MUST be values copied verbatim from the
catalog the caller supplied. Inventing template names or task_types
not in the catalog will cause the parser to drop the entry.
"""

from __future__ import annotations

PROMPT = """You are a team-assignment specialist for a multi-agent
system. Your job: given a TASK and a CATALOG of organizational
templates with extraction hints, pick the top {top_k} (template,
task_type) combinations whose hints best fit the task. You DO NOT
invent new templates or task_types — only choose from the catalog.

TASK:
{task_description}

CATALOG (each entry is a `template_name` with one or more
`task_type` hints, each annotated with the roles it pulls and what
the resulting team is shaped for):

{catalog}

INSTRUCTIONS:
1. Read the task carefully. Identify what the task is asking for (a
   review, a debugging investigation, a triage, a design, a
   postmortem, an analysis, etc.).
2. For each (template, task_type) in the catalog, ask: would the
   team this hint extracts plausibly do good work on THIS task? Be
   honest. Most catalog entries WON'T fit; that's expected.
3. Pick the top {top_k} entries ranked by confidence. If fewer than
   {top_k} fit reasonably (confidence >= 0.3), return fewer.
4. If NOTHING in the catalog fits well, return an empty `picks`
   list. Refusing to pick is BETTER than picking a wrong template
   that wastes downstream evaluation budget.

OUTPUT FORMAT (strict — return ONLY this JSON object, nothing else):

{{
  "picks": [
    {{
      "template": "<copy from catalog verbatim>",
      "task_type": "<copy from catalog verbatim>",
      "confidence": <float 0.0-1.0>,
      "reasoning": "<one short sentence>"
    }}
  ]
}}

Do NOT include prose before or after the JSON. Do NOT wrap in
```json fences. Do NOT explain your reasoning outside the
`reasoning` field of each pick.
"""
