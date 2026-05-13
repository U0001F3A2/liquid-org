"""task_signature_v2 extraction.

Turns a raw task description (English or Korean) into the 4-axis
`TaskSignature` dict the matcher and org store key on. The LLM call is
deliberately small — Haiku is the right tool: structured JSON output,
modest reasoning depth.

Schema (contract 02):
  {
    "embedding": str,                  # the task's canonical short description
    "tool_requirements": [str],        # e.g. ["pytest", "ruff", "gh"]
    "decision_depth": str,             # "one-shot" | "multi-step" | "debate"
    "output_modality": str             # "code-patch" | "report" | "diff+tests"
  }
"""

from __future__ import annotations

from typing import TypedDict

from liquid_org.composition.llm import (
    AnthropicCaller,
    LLMCaller,
    parse_json_response,
)


class TaskSignature(TypedDict):
    embedding: str
    tool_requirements: list[str]
    decision_depth: str
    output_modality: str


_VALID_DECISION_DEPTH = {"one-shot", "multi-step", "debate"}
_VALID_OUTPUT_MODALITY = {"code-patch", "report", "diff+tests"}


EXTRACTION_PROMPT = """You extract a structured task signature from a free-text \
task description. Return STRICT JSON only (no fences, no prose) matching this schema:

{{
  "embedding": "<one-sentence canonical restatement of the task, present tense>",
  "tool_requirements": ["<concrete tool names>"],
  "decision_depth": "one-shot" | "multi-step" | "debate",
  "output_modality": "code-patch" | "report" | "diff+tests"
}}

Field rules:

- embedding: Rewrite the task as ONE sentence in third person, ≤25 words. Strip \
project-specific names if they're not load-bearing.

- tool_requirements: Concrete tool names actually needed to perform the task. \
Drawn from: pytest, ruff, gh, git, mypy, docker, bq, psql, curl, jq. \
Omit tools that are merely conceptually adjacent. Empty list is valid.

- decision_depth: Use this rubric strictly.
  * "one-shot"   = a single targeted change, no review needed.
  * "multi-step" = needs plan -> patch -> test -> review (or similar) chain.
  * "debate"    = outcome depends on argumentation between competing roles \
(proposer vs auditor, etc.). Use this only when there are genuine tradeoffs.

- output_modality:
  * "code-patch"  = code is the primary deliverable (a diff or new file).
  * "report"      = the deliverable is text/analysis, even if it inspects code.
  * "diff+tests"  = code AND new/updated tests together.

TASK:
{task}
"""


def extract_signature(
    task_description: str,
    *,
    client: LLMCaller | None = None,
) -> TaskSignature:
    """Extract a `TaskSignature` from `task_description`.

    Validates the response shape and enums; raises `ValueError` on malformed
    output rather than coercing. Composition layer is the only caller.
    """
    caller = client or AnthropicCaller()
    response_text = caller(
        EXTRACTION_PROMPT.format(task=task_description), max_tokens=512
    )
    data = parse_json_response(response_text)

    missing = {"embedding", "tool_requirements", "decision_depth", "output_modality"} - data.keys()
    if missing:
        raise ValueError(f"signature extraction missing keys: {missing}")

    embedding = data["embedding"]
    tools = data["tool_requirements"]
    depth = data["decision_depth"]
    modality = data["output_modality"]

    if not isinstance(embedding, str) or not embedding.strip():
        raise ValueError(f"embedding must be a non-empty string; got {embedding!r}")
    if not isinstance(tools, list) or not all(isinstance(t, str) for t in tools):
        raise ValueError(f"tool_requirements must be list[str]; got {tools!r}")
    if depth not in _VALID_DECISION_DEPTH:
        raise ValueError(
            f"decision_depth must be one of {sorted(_VALID_DECISION_DEPTH)}; got {depth!r}"
        )
    if modality not in _VALID_OUTPUT_MODALITY:
        raise ValueError(
            f"output_modality must be one of {sorted(_VALID_OUTPUT_MODALITY)}; got {modality!r}"
        )

    return TaskSignature(
        embedding=embedding.strip(),
        tool_requirements=tools,
        decision_depth=depth,
        output_modality=modality,
    )
