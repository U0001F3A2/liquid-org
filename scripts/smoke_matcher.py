"""End-to-end matcher smoke test.

Calls Anthropic for real with a tiny target task + 3 fake candidates. Prints
the ranked list with reasoning. Useful as a one-shot health check after
changing the matcher prompt or upgrading the SDK.

Prereq:
    export ANTHROPIC_AUTH_TOKEN="sk-ant-oat..."   # or ANTHROPIC_API_KEY

Run:
    uv run python scripts/smoke_matcher.py
"""

from __future__ import annotations

from liquid_org.composition.matcher import OrgGraphCandidate, match_signature
from liquid_org.composition.signature import TaskSignature


def main() -> None:
    target = TaskSignature(
        embedding="Refactor the authentication module for clarity.",
        tool_requirements=["pytest", "ruff"],
        decision_depth="multi-step",
        output_modality="code-patch",
    )

    candidates = [
        OrgGraphCandidate(
            graph_id="g-auth-refactor",
            signature=TaskSignature(
                embedding="Refactor the auth module to extract a session helper.",
                tool_requirements=["pytest", "ruff"],
                decision_depth="multi-step",
                output_modality="code-patch",
            ),
            outcome_z_score=1.2,
        ),
        OrgGraphCandidate(
            graph_id="g-db-rewrite",
            signature=TaskSignature(
                embedding="Rewrite the database layer to use sqlalchemy core.",
                tool_requirements=["pytest", "alembic"],
                decision_depth="multi-step",
                output_modality="code-patch",
            ),
            outcome_z_score=0.4,
        ),
        OrgGraphCandidate(
            graph_id="g-api-docs",
            signature=TaskSignature(
                embedding="Document the public REST API endpoints.",
                tool_requirements=[],
                decision_depth="one-shot",
                output_modality="report",
            ),
            outcome_z_score=-0.3,
        ),
    ]

    print(f"target: {target['embedding']!r}")
    print(f"candidates: {[c.graph_id for c in candidates]}")
    print()

    results = match_signature(target, candidates, k=3)
    print(f"matched {len(results)} candidate(s):")
    for i, m in enumerate(results, 1):
        print(f"  {i}. {m.graph_id}  score={m.score:.2f}")
        print(f"     {m.reasoning}")


if __name__ == "__main__":
    main()
