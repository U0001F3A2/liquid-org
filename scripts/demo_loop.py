"""End-to-end demo of the v0.1 loop with synthetic data.

No real LLMs, no real grader. Compose -> run -> grade (synthetic) -> record.
Use this to inspect what gets persisted without needing credentials.

Run:
    uv run python scripts/demo_loop.py

After running, peek at the DB:
    uv run python -c "
    import json, sqlalchemy as sa
    from liquid_org.store.db import make_engine, DEFAULT_DB_URL
    from liquid_org.orgs.schema import org_graphs
    engine = make_engine(DEFAULT_DB_URL)
    with engine.connect() as conn:
        for r in conn.execute(sa.select(org_graphs)).all():
            print(r.id, json.dumps(r.outcome_metrics_normalized))
    "
"""

from __future__ import annotations

import json

from liquid_org.eval.grader import GraderResult
from liquid_org.feedback.recorder import record_outcome_for_graph
from liquid_org.orchestrator import compose_and_run
from liquid_org.store.db import DEFAULT_DB_URL, create_all, make_engine
from liquid_org.talents.seeds import seed_talents_into


class FakeLLM:
    """Inline fake — keeps the script free of test-package imports."""

    def __init__(self, canned: str) -> None:
        self.canned = canned

    def __call__(self, prompt: str, *, max_tokens: int = 2048) -> str:
        return self.canned


def main() -> None:
    engine = make_engine(DEFAULT_DB_URL)
    create_all(engine)
    seed_talents_into(engine)

    signature_response = json.dumps(
        {
            "embedding": "Refactor the authentication module for clarity.",
            "tool_requirements": ["pytest", "ruff"],
            "decision_depth": "multi-step",
            "output_modality": "code-patch",
        }
    )

    def fake_factory(talent):
        return FakeLLM(canned=f"[demo output from {talent['id']}]")

    graph_id, state, signature = compose_and_run(
        "Refactor auth/login.py to extract a session helper",
        engine=engine,
        llm_factory=fake_factory,
        signature_client=FakeLLM(signature_response),
    )
    print(f"composed org: {graph_id}")
    print(f"  signature:  {dict(signature)}")
    print(f"  talents ran: {[m['talent_id'] for m in state['messages']]}")

    fake_grader = GraderResult(
        ruff_ok=True,
        pytest_ok=True,
        ast_validation={
            "auth.py": {
                "login": {
                    "function_preserved": True,
                    "signature_match": True,
                    "node_count_delta": 0,
                }
            }
        },
        raw={"ruff": "(synthetic)", "pytest": "(synthetic)"},
    )

    normalized = record_outcome_for_graph(
        graph_id,
        fake_grader,
        task_class="code_refactor",
        engine=engine,
    )
    print("recorded outcome (z-scores, first run -> zeros expected):")
    print(f"  {normalized}")
    print()
    print(f"DB: {DEFAULT_DB_URL}")
    print("Run again to accumulate priors; after 3 runs z-scores become non-zero.")


if __name__ == "__main__":
    main()
