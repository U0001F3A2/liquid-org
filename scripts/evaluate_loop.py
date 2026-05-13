"""Evaluation harness — exercises the v0.1 loop with varied synthetic outcomes.

Produces a small N=8 dogfood-shaped run with deliberately varied grader results
so the normalize.z_score function actually activates (n>=3 varied priors).
Reports what landed in the DB and surfaces the trajectory of normalized scores.

Run:
    uv run python scripts/evaluate_loop.py
"""

from __future__ import annotations

import json
from collections import Counter

import sqlalchemy as sa

from liquid_org.eval.grader import GraderResult
from liquid_org.feedback.recorder import record_outcome_for_graph
from liquid_org.orchestrator import compose_and_run
from liquid_org.orgs.schema import org_graphs, org_nodes
from liquid_org.store.db import DEFAULT_DB_URL, create_all, make_engine
from liquid_org.talents.schema import talents
from liquid_org.talents.seeds import seed_talents_into


class FakeLLM:
    def __init__(self, canned: str) -> None:
        self.canned = canned

    def __call__(self, prompt: str, *, max_tokens: int = 2048) -> str:
        return self.canned


# Eight synthetic outcomes spanning success → failure spectrum.
# A real dogfood would derive these from grade_refactor(); this gives the
# evaluation a deterministic, varied prior population.
SYNTHETIC_OUTCOMES = [
    # (label, ruff_ok, pytest_ok, ast_signature_match)
    ("perfect", True, True, True),
    ("perfect", True, True, True),
    ("lint-fail", False, True, True),
    ("test-fail", True, False, True),
    ("signature-drift", True, True, False),
    ("partial", True, False, False),
    ("perfect", True, True, True),
    ("broken", False, False, False),
]


def _grader_for(label: str, ruff_ok: bool, pytest_ok: bool, sig_match: bool) -> GraderResult:
    return GraderResult(
        ruff_ok=ruff_ok,
        pytest_ok=pytest_ok,
        ast_validation={
            "auth.py": {
                "login": {
                    "function_preserved": True,
                    "signature_match": sig_match,
                    "node_count_delta": 0 if sig_match else 5,
                }
            }
        },
        raw={"label": label},
    )


def _signature_response() -> str:
    return json.dumps(
        {
            "embedding": "Refactor a small Python module.",
            "tool_requirements": ["pytest", "ruff"],
            "decision_depth": "multi-step",
            "output_modality": "code-patch",
        }
    )


def _fake_factory(talent):
    return FakeLLM(canned=f"[synthetic output from {talent['id']}]")


def _matcher_response_for_trial(trial_idx: int, prior_graph_ids: list[str]) -> str:
    """Demonstrate axis-2 reuse on later trials by returning a high score
    against the first stored graph. Earlier trials get no-match so we build
    up the store first."""
    if trial_idx >= 5 and prior_graph_ids:
        return json.dumps(
            {
                "rankings": [
                    {
                        "graph_id": prior_graph_ids[0],
                        "score": 0.92,
                        "reasoning": "synthetic high-score for eval",
                    }
                ]
            }
        )
    return json.dumps({"rankings": []})


def main() -> None:
    engine = make_engine(DEFAULT_DB_URL)
    create_all(engine)
    seed_talents_into(engine)

    print(f"running {len(SYNTHETIC_OUTCOMES)} synthetic trials\n")
    print(
        f"{'trial':>5}  {'label':<18}  {'topology':<14}  "
        f"{'reused?':<8}  {'raw_composite':>14}  {'z_composite':>12}"
    )
    print("-" * 95)

    prior_graph_ids: list[str] = []
    for trial_idx, (label, ruff_ok, pytest_ok, sig_match) in enumerate(SYNTHETIC_OUTCOMES, 1):
        graph_id, _, _ = compose_and_run(
            f"trial {trial_idx} task",
            engine=engine,
            llm_factory=_fake_factory,
            signature_client=FakeLLM(_signature_response()),
            matcher_client=FakeLLM(
                _matcher_response_for_trial(trial_idx, prior_graph_ids)
            ),
        )
        prior_graph_ids.append(graph_id)
        normalized = record_outcome_for_graph(
            graph_id,
            _grader_for(label, ruff_ok, pytest_ok, sig_match),
            task_class="code_refactor",
            engine=engine,
        )
        with engine.connect() as conn:
            row = conn.execute(
                sa.select(org_graphs).where(org_graphs.c.id == graph_id)
            ).one()
        raw_composite = row.raw_outcome["axes"]["composite"]
        topology = row.runtime_config.get("topology", "?")
        reused = "yes ←" if row.parent_graph_id else ""
        print(
            f"  {trial_idx:>3}  {label:<18}  {topology:<14}  "
            f"{reused:<8}  {raw_composite:>14.3f}  {normalized['composite']:>12.3f}"
        )

    print()
    _report_final_state(engine)


def _report_final_state(engine) -> None:
    with engine.connect() as conn:
        graph_rows = conn.execute(
            sa.select(org_graphs.c.id, org_graphs.c.raw_outcome).order_by(
                org_graphs.c.created_at
            )
        ).all()
        node_rows = conn.execute(
            sa.select(org_nodes.c.talent_id, org_nodes.c.node_label)
        ).all()
        talent_rows = conn.execute(
            sa.select(talents.c.id, talents.c.performance_history, talents.c.tags).order_by(
                talents.c.id
            )
        ).all()

    print(f"=== org_graphs: {len(graph_rows)} rows ===")
    raw_composites = [r.raw_outcome["axes"]["composite"] for r in graph_rows]
    print(f"  composite distribution (raw): {[f'{c:.2f}' for c in raw_composites]}")
    print(f"  mean composite:               {sum(raw_composites) / len(raw_composites):.3f}")

    # Lineage: how many new graphs descended from a reused match?
    with engine.connect() as conn:
        reused_count = conn.execute(
            sa.select(sa.func.count()).select_from(org_graphs).where(
                org_graphs.c.parent_graph_id.is_not(None)
            )
        ).scalar()
    print(f"  reused (parent_graph_id set): {reused_count} / {len(graph_rows)}")
    print()

    print("=== pool usage (talent invocation counts across all graphs) ===")
    usage = Counter(r.talent_id for r in node_rows)
    for tid, count in sorted(usage.items()):
        bar = "█" * count
        print(f"  {tid:<25}  {count:>3}  {bar}")
    untapped = [r.id for r in talent_rows if r.id not in usage and "seed" in (r.tags or [])]
    if untapped:
        print(f"  (never invoked: {', '.join(untapped)})")
    print()

    print("=== performance_history depth per talent ===")
    for r in talent_rows:
        hist = r.performance_history or []
        if not hist:
            continue
        composite_zs = [e["composite_z"] for e in hist]
        last_3 = composite_zs[-3:]
        print(
            f"  {r.id:<25}  n={len(hist):>2}  "
            f"last 3 z: {[f'{z:.2f}' for z in last_3]}"
        )


if __name__ == "__main__":
    main()
