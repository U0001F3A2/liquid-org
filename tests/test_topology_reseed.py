"""v1.5 (self-dev) Cycle 5 — seed restoring force + monoculture metric.

Theme C from the adversarial review: the matcher reuses only persisted
graphs, so once mutants dominate a bucket the hand-designed seeds never
re-enter rotation. The reseed floor (`_should_reseed` + the
`reseed_probability` knob, default OFF) keeps seeds perennial;
`topology_corpus_stats` makes the monoculture observable.
"""

from __future__ import annotations

import json
import random

import sqlalchemy as sa

import liquid_org.orchestrator as orch
from liquid_org.feedback.auto_evolve import topology_corpus_stats
from liquid_org.orchestrator import _should_reseed, compose_and_run
from liquid_org.orgs.schema import org_graphs
from liquid_org.store.db import create_all, make_engine
from liquid_org.talents.seeds import seed_talents_into


# ---------------------------------------------------------------------------
# _should_reseed — pure decision
# ---------------------------------------------------------------------------


def test_should_reseed_off_by_default_never_fires(monkeypatch):
    # p=0.0 must NEVER reseed regardless of rng — preserves pre-v1.5
    # behavior exactly.
    monkeypatch.setattr(orch, "_rng", random.Random(0))
    assert all(_should_reseed(0.0) is False for _ in range(100))


def test_should_reseed_p1_always_fires():
    # random() is in [0,1) so < 1.0 always holds — p=1.0 always reseeds.
    assert all(_should_reseed(1.0) is True for _ in range(100))


def test_should_reseed_is_probabilistic_and_seeded(monkeypatch):
    monkeypatch.setattr(orch, "_rng", random.Random(42))
    fires = sum(_should_reseed(0.5) for _ in range(1000))
    # ~50% with a seeded RNG — deterministic band, not flaky.
    assert 430 < fires < 570


# ---------------------------------------------------------------------------
# topology_corpus_stats — observable monoculture
# ---------------------------------------------------------------------------


def _engine():
    e = make_engine("sqlite:///:memory:")
    create_all(e)
    return e


def _insert_graph(engine, gid, topology_name, composite, *, superseded_by=None):
    with engine.begin() as conn:
        conn.execute(
            org_graphs.insert().values(
                id=gid,
                task_signature_v2={"decision_depth": "one-shot"},
                runtime_config={"runtime": "langgraph", "topology": topology_name},
                # raw_outcome.axes.composite is the field the matcher
                # gate (and now topology_corpus_stats) reads — NOT the
                # z-scored outcome_metrics_normalized.composite.
                raw_outcome={"axes": {"composite": composite}},
                superseded_by=superseded_by,  # must be an existing graph id (self-FK)
            )
        )


def test_corpus_stats_counts_seed_vs_mutant():
    e = _engine()
    _insert_graph(e, "g1", "linear", 1.0)
    _insert_graph(e, "g2", "hub-and-spoke", 1.0)
    _insert_graph(e, "g3", "linear~swap:reader->proposer=broadcast", 1.0)
    _insert_graph(e, "g4", "linear~add:reader->auditor=broadcast", 1.0)
    stats = topology_corpus_stats(e)
    assert stats["seed"] == 2
    assert stats["mutant"] == 2
    assert stats["total"] == 4
    assert stats["mutant_ratio"] == 0.5
    assert stats["distinct_seeds"] == 2


def test_corpus_stats_excludes_below_threshold_and_superseded():
    e = _engine()
    _insert_graph(e, "g1", "linear", 1.0)
    _insert_graph(e, "g2", "linear", 0.4)  # below composite gate
    _insert_graph(e, "g3", "linear~swap:x", 1.0, superseded_by="g1")  # superseded
    stats = topology_corpus_stats(e)
    assert stats["seed"] == 1
    assert stats["mutant"] == 0
    assert stats["total"] == 1


def test_corpus_stats_empty_corpus():
    stats = topology_corpus_stats(_engine())
    assert stats == {
        "seed": 0, "mutant": 0, "total": 0,
        "mutant_ratio": 0.0, "distinct_seeds": 0,
    }


# ---------------------------------------------------------------------------
# Integration: reseed floor skips reuse even on a strong match
# ---------------------------------------------------------------------------


def _seeded_engine():
    e = make_engine("sqlite:///:memory:")
    create_all(e)
    seed_talents_into(e)
    return e


class _RecordingLLM:
    def __init__(self, canned):
        self.canned = canned

    def __call__(self, prompt, *, max_tokens=2048, **kwargs):
        return self.canned


def _signature_response(depth="multi-step"):
    return json.dumps({
        "embedding": "a task", "tool_requirements": ["pytest"],
        "decision_depth": depth, "output_modality": "code-patch",
    })


def _insert_completed_graph(engine, gid, topology_name, members):
    from liquid_org.composition.signature import SIGNATURE_PROMPT_VERSION
    from liquid_org.orgs.schema import org_nodes
    with engine.begin() as conn:
        conn.execute(
            org_graphs.insert().values(
                id=gid,
                task_signature_v2={
                    "embedding": "prior task", "tool_requirements": ["pytest"],
                    "decision_depth": "multi-step", "output_modality": "code-patch",
                },
                runtime_config={"runtime": "langgraph", "topology": topology_name},
                raw_outcome={"task_class": "code_refactor",
                             "axes": {"composite": 1.0}, "graded_at": "2026-05-28"},
                outcome_metrics_normalized={"composite": 1.0},
                # v1.5 DRIFT-2: stamp so the row passes
                # `_fetch_candidates`' cohort filter.
                signature_prompt_version=SIGNATURE_PROMPT_VERSION,
            )
        )
        for ordinal, (label, tid) in enumerate(members.items()):
            conn.execute(org_nodes.insert().values(
                graph_id=gid, talent_id=tid, node_label=label, ordinal=ordinal,
            ))


_HUB_MEMBERS = {
    "planner": "t-planner", "reader": "t-code-reader",
    "proposer": "t-refactor-proposer", "runner": "t-test-runner",
    "auditor": "t-lint-auditor",
}


def _factory(member):
    def caller(prompt, *, max_tokens=2048, **kwargs):
        return f"out:{member['id']}"
    caller.model = "stub"
    return caller


def test_reseed_p0_reuses_match():
    # Control: default reseed (0.0) reuses the strong match (lineage set).
    e = _seeded_engine()
    _insert_completed_graph(e, "g-prior", "hub-and-spoke", _HUB_MEMBERS)
    matcher = _RecordingLLM(json.dumps(
        {"rankings": [{"graph_id": "g-prior", "score": 0.95, "reasoning": "x"}]}
    ))
    gid, _, _ = compose_and_run(
        "similar task", engine=e, llm_factory=_factory,
        signature_client=_RecordingLLM(_signature_response()),
        matcher_client=matcher, retrieval_threshold=0.7,
        reseed_probability=0.0,
    )
    with e.connect() as conn:
        parent = conn.execute(
            sa.select(org_graphs.c.parent_graph_id).where(org_graphs.c.id == gid)
        ).scalar_one()
    assert parent == "g-prior"  # reused


def test_reseed_p1_skips_reuse_keeps_seed_in_rotation():
    # The restoring force: with reseed_probability=1.0, even a 0.95 match
    # is skipped and a fresh seed is composed (no lineage) — proving
    # seeds re-enter rotation regardless of corpus dominance.
    e = _seeded_engine()
    _insert_completed_graph(e, "g-prior", "hub-and-spoke", _HUB_MEMBERS)
    matcher = _RecordingLLM(json.dumps(
        {"rankings": [{"graph_id": "g-prior", "score": 0.95, "reasoning": "x"}]}
    ))
    gid, _, _ = compose_and_run(
        "similar task", engine=e, llm_factory=_factory,
        signature_client=_RecordingLLM(_signature_response()),
        matcher_client=matcher, retrieval_threshold=0.7,
        reseed_probability=1.0,
    )
    with e.connect() as conn:
        parent = conn.execute(
            sa.select(org_graphs.c.parent_graph_id).where(org_graphs.c.id == gid)
        ).scalar_one()
    assert parent is None  # did NOT reuse — fresh seed composed
