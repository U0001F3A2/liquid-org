"""End-to-end orchestrator tests with mocked LLMs.

Covers axes 1, 2, 3:
  axis 1 — member assignment from talent pool
  axis 2 — high-score matches reuse the matched graph's exact structure
  axis 3 — decision_depth selects LINEAR (one-shot) or HUB (multi-step)
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field

import sqlalchemy as sa

from liquid_org.orchestrator import _assign_members, _fetch_candidates, compose_and_run
from liquid_org.orgs.seeds import HUB_AND_SPOKE
from liquid_org.orgs.schema import org_edges, org_graphs, org_nodes
from liquid_org.store.db import create_all, make_engine
from liquid_org.talents.seeds import SEED_TALENTS, seed_talents_into


@dataclass
class RecordingLLM:
    canned: str
    prompts: list[str] = field(default_factory=list)

    def __call__(self, prompt: str, *, max_tokens: int = 2048, **kwargs) -> str:
        self.prompts.append(prompt)
        return self.canned


def _signature_response(decision_depth: str = "multi-step") -> str:
    return json.dumps(
        {
            "embedding": "Refactor the authentication module for clarity.",
            "tool_requirements": ["pytest", "ruff"],
            "decision_depth": decision_depth,
            "output_modality": "code-patch",
        }
    )


def _seeded_engine():
    engine = make_engine("sqlite:///:memory:")
    create_all(engine)
    inserted = seed_talents_into(engine)
    # v1.1 expanded SEED_TALENTS from 7 to 14 (added analysis personas).
    # The assertion is against `len(SEED_TALENTS)` rather than a hardcoded
    # number so future seed additions don't break this fixture.
    from liquid_org.talents.seeds import SEED_TALENTS
    assert inserted == len(SEED_TALENTS)
    return engine


def _factory_with_canned(canned_by_role: dict[str, str]):
    registry: dict[str, RecordingLLM] = {}

    def factory(talent):
        role = talent["id"].removeprefix("t-")
        rec = RecordingLLM(canned=canned_by_role.get(role, f"output:{role}"))
        registry[talent["id"]] = rec
        return rec

    return factory, registry


# ---------------------------------------------------------------------------
# Axis 3: decision_depth → topology
# ---------------------------------------------------------------------------


def test_one_shot_signature_picks_linear():
    engine = _seeded_engine()
    factory, _ = _factory_with_canned({})

    graph_id, state, _ = compose_and_run(
        "Tiny one-line tweak",
        engine=engine,
        llm_factory=factory,
        signature_client=RecordingLLM(_signature_response("one-shot")),
    )

    labels = [m["node_label"] for m in state["messages"]]
    assert labels == ["reader", "proposer", "runner", "auditor"]

    with engine.connect() as conn:
        graph = conn.execute(
            sa.select(org_graphs).where(org_graphs.c.id == graph_id)
        ).one()
    assert graph.runtime_config["topology"] == "linear"


def test_multi_step_signature_picks_hub():
    engine = _seeded_engine()
    factory, _ = _factory_with_canned({})

    graph_id, state, _ = compose_and_run(
        "Coordinate refactor across files",
        engine=engine,
        llm_factory=factory,
        signature_client=RecordingLLM(_signature_response("multi-step")),
    )

    labels = [m["node_label"] for m in state["messages"]]
    # HUB: brief, 4 spokes (any order across parallel), integrate.
    assert labels.count("planner_brief") == 1
    assert labels.count("planner_integrate") == 1
    for spoke in ("reader", "proposer", "runner", "auditor"):
        assert labels.count(spoke) == 1

    with engine.connect() as conn:
        graph = conn.execute(
            sa.select(org_graphs).where(org_graphs.c.id == graph_id)
        ).one()
        nodes = conn.execute(
            sa.select(org_nodes).where(org_nodes.c.graph_id == graph_id)
        ).all()
    assert graph.runtime_config["topology"] == "hub-and-spoke"
    # HUB has 5 slots (planner + 4 spokes), one row each.
    assert {n.node_label for n in nodes} == {"planner", "reader", "proposer", "runner", "auditor"}


# ---------------------------------------------------------------------------
# Axis 2: high-score match reuses graph; low-score falls through
# ---------------------------------------------------------------------------


def _insert_completed_graph(
    engine,
    graph_id: str,
    topology_name: str,
    members: dict[str, str],  # node_label -> talent_id
    edges: list[tuple[str, str, str]] | None = None,
    composite: float = 1.0,  # v0.5 quality gate: default to perfect parent
):
    """Insert a graph that looks 'reusable' — has nodes, a clear topology,
    and a successful raw_outcome (so it passes the v0.5 quality gate in
    `_fetch_candidates`). Tests that need to exercise the filter on
    imperfect parents should pass `composite < 1.0` explicitly.
    """
    from liquid_org.composition.signature import SIGNATURE_PROMPT_VERSION
    with engine.begin() as conn:
        conn.execute(
            org_graphs.insert().values(
                id=graph_id,
                task_signature_v2={
                    "embedding": "prior task",
                    "tool_requirements": ["pytest"],
                    "decision_depth": "multi-step",
                    "output_modality": "code-patch",
                },
                runtime_config={"runtime": "langgraph", "topology": topology_name},
                raw_outcome={
                    "task_class": "code_refactor",
                    "axes": {
                        "composite": composite,
                        "ruff": composite,
                        "pytest": composite,
                        "ast": composite,
                    },
                    "change_applied": composite > 0,
                    "graded_at": "2026-05-14",
                },
                outcome_metrics_normalized={"composite": composite},
                # v1.5 DRIFT-2: pass `_fetch_candidates`' cohort filter.
                signature_prompt_version=SIGNATURE_PROMPT_VERSION,
            )
        )
        for ordinal, (label, talent_id) in enumerate(members.items()):
            conn.execute(
                org_nodes.insert().values(
                    graph_id=graph_id,
                    talent_id=talent_id,
                    node_label=label,
                    ordinal=ordinal,
                )
            )
        for src, dst, pattern in edges or []:
            conn.execute(
                org_edges.insert().values(
                    graph_id=graph_id,
                    src_node_label=src,
                    dst_node_label=dst,
                    comm_pattern=pattern,
                )
            )


def test_high_score_match_reuses_graph_and_sets_parent_id():
    engine = _seeded_engine()
    _insert_completed_graph(
        engine,
        "g-prior",
        topology_name="hub-and-spoke",
        members={
            "planner": "t-planner",
            "reader": "t-code-reader",
            "proposer": "t-refactor-proposer",
            "runner": "t-test-runner",
            "auditor": "t-lint-auditor",
        },
    )
    matcher_response = json.dumps(
        {"rankings": [{"graph_id": "g-prior", "score": 0.95, "reasoning": "very similar"}]}
    )
    factory, _ = _factory_with_canned({})

    graph_id, _, _ = compose_and_run(
        "Similar to a past one",
        engine=engine,
        llm_factory=factory,
        signature_client=RecordingLLM(_signature_response("multi-step")),
        matcher_client=RecordingLLM(matcher_response),
        retrieval_threshold=0.7,
    )

    with engine.connect() as conn:
        new = conn.execute(
            sa.select(org_graphs).where(org_graphs.c.id == graph_id)
        ).one()
    # New graph is distinct from the matched one but lineage points back.
    assert graph_id != "g-prior"
    assert new.parent_graph_id == "g-prior"
    # Reused the EXACT topology of the matched graph.
    assert new.runtime_config["topology"] == "hub-and-spoke"


def test_reuse_passes_parent_trace_to_all_talents(monkeypatch):
    """v0.4: when retrieval reuses a parent graph, the parent's trace
    excerpt must reach every talent's prompt. This is the mechanism gap
    diagnosed in v0.3.2 — without this, retrieval is a topology+members
    swap invisible to the executor."""
    engine = _seeded_engine()
    _insert_completed_graph(
        engine,
        "g-prior",
        topology_name="linear",
        members={
            "reader": "t-code-reader",
            "proposer": "t-refactor-proposer",
            "runner": "t-test-runner",
            "auditor": "t-lint-auditor",
        },
    )
    matcher_response = json.dumps(
        {"rankings": [{"graph_id": "g-prior", "score": 0.95, "reasoning": "similar"}]}
    )
    factory, registry = _factory_with_canned({})

    # Stub build_parent_trace_for_reuse so it returns a known marker for
    # g-prior. The on-disk artifacts dir is per-test (conftest tmp_path),
    # so the real builder would return "" — we want to force a non-empty
    # value. v0.6.2: this is now the function the orchestrator calls for
    # the talent-facing parent_trace; the matcher's build_trace_excerpt
    # is a separate path and isn't exercised here.
    import liquid_org.orchestrator as orch_mod

    TRACE_MARKER = "PARENT_TRACE_MARKER_xyz_PRIOR_FAILED_ON_Y"
    monkeypatch.setattr(
        orch_mod,
        "build_parent_trace_for_reuse",
        lambda gid: TRACE_MARKER if gid == "g-prior" else "",
    )

    compose_and_run(
        "Similar to a past one",
        engine=engine,
        llm_factory=factory,
        signature_client=RecordingLLM(_signature_response("one-shot")),
        matcher_client=RecordingLLM(matcher_response),
        retrieval_threshold=0.7,
    )

    # All 4 LINEAR talents' prompts must contain the marker.
    for talent_id in (
        "t-code-reader",
        "t-refactor-proposer",
        "t-test-runner",
        "t-lint-auditor",
    ):
        assert talent_id in registry, f"factory missed {talent_id}"
        prompts = registry[talent_id].prompts
        assert len(prompts) == 1
        assert TRACE_MARKER in prompts[0], (
            f"{talent_id} did not receive parent trace in prompt"
        )


def test_no_match_does_not_inject_parent_trace_section(monkeypatch):
    """OFF-mode regression: when no parent is reused, prompts must NOT
    gain an empty PRIOR TEAM TRACE section."""
    engine = _seeded_engine()
    factory, registry = _factory_with_canned({})

    import liquid_org.orchestrator as orch_mod

    # If anything calls build_trace_excerpt without a reused_from, it's a bug.
    def _should_not_be_called(gid):  # pragma: no cover
        raise AssertionError(f"build_trace_excerpt called for {gid} but no reuse")

    monkeypatch.setattr(orch_mod, "build_trace_excerpt", _should_not_be_called)

    compose_and_run(
        "fresh task",
        engine=engine,
        llm_factory=factory,
        signature_client=RecordingLLM(_signature_response("one-shot")),
        retrieval_threshold=0.7,  # disables matcher (no candidates, no client)
    )

    for talent_id, recorder in registry.items():
        for p in recorder.prompts:
            assert "PRIOR TEAM TRACE" not in p, (
                f"{talent_id} prompt has TRACE section when no match was made"
            )


def test_low_score_match_falls_through_to_seed_no_parent():
    engine = _seeded_engine()
    _insert_completed_graph(
        engine,
        "g-prior",
        topology_name="linear",
        members={
            "reader": "t-code-reader",
            "proposer": "t-refactor-proposer",
            "runner": "t-test-runner",
            "auditor": "t-lint-auditor",
        },
    )
    matcher_response = json.dumps(
        {"rankings": [{"graph_id": "g-prior", "score": 0.4, "reasoning": "weak"}]}
    )
    factory, _ = _factory_with_canned({})

    graph_id, _, _ = compose_and_run(
        "Different task",
        engine=engine,
        llm_factory=factory,
        signature_client=RecordingLLM(_signature_response("one-shot")),
        matcher_client=RecordingLLM(matcher_response),
        retrieval_threshold=0.7,
    )

    with engine.connect() as conn:
        new = conn.execute(
            sa.select(org_graphs).where(org_graphs.c.id == graph_id)
        ).one()
    # Fresh seed, no lineage.
    assert new.parent_graph_id is None
    # Used the seed for one-shot (LINEAR), not the matched graph's topology
    # (which was also linear here, but the choice path is different).
    assert new.runtime_config["topology"] == "linear"


def test_reuse_falls_through_when_matched_topology_is_unknown():
    """A matched graph that is resolvable ONLY by name — a legacy row with no
    `topology_struct` — and whose name is absent from the `_TOPOLOGY_BY_NAME`
    map cannot be reconstructed, so reuse falls through to a fresh seed.

    (NOTE: 'debate' is no longer such a case — as of v1.6 it has its own
    compiler and freshly composed debate graphs persist `topology_struct`, so
    they DO reuse. We use an unresolvable 'company:*' legacy name here.)
    """
    engine = _seeded_engine()
    _insert_completed_graph(
        engine,
        "g-legacy-unknown",
        topology_name="company:legacy-unknown",  # not in _TOPOLOGY_BY_NAME; no struct
        members={
            "planner": "t-planner",
            "proposer": "t-refactor-proposer",
            "auditor": "t-lint-auditor",
        },
    )
    matcher_response = json.dumps(
        {"rankings": [{"graph_id": "g-legacy-unknown", "score": 0.99, "reasoning": "match"}]}
    )
    factory, _ = _factory_with_canned({})

    graph_id, _, _ = compose_and_run(
        "x",
        engine=engine,
        llm_factory=factory,
        signature_client=RecordingLLM(_signature_response("multi-step")),
        matcher_client=RecordingLLM(matcher_response),
        retrieval_threshold=0.7,
    )

    with engine.connect() as conn:
        new = conn.execute(
            sa.select(org_graphs).where(org_graphs.c.id == graph_id)
        ).one()
    # No parent — reuse failed, fell through to seed.
    assert new.parent_graph_id is None
    assert new.runtime_config["topology"] in ("hub-and-spoke", "linear")


# ---------------------------------------------------------------------------
# Misc invariants
# ---------------------------------------------------------------------------


def _insert_graph_with_sig_and_score(
    engine,
    graph_id: str,
    decision_depth: str,
    output_modality: str,
    composite: float,
    *,
    created_at=None,
    raw_composite: float | None = None,
    signature_prompt_version: str | None = None,
):
    """Helper: insert a graph with explicit signature axes + a graded outcome.

    `composite` sets the z-scored `outcome_metrics_normalized.composite`
    (used by Pareto top-scorer selection). `raw_composite` sets
    `raw_outcome.axes.composite` (used by the v0.5 quality gate). When
    `raw_composite` is None, it mirrors `composite` (pre-v0.5 default
    behavior). Tests that want to exercise the Pareto bucket logic on
    differently-ranked but uniformly-perfect parents should pass
    `raw_composite=1.0` explicitly.

    SQLite's `func.now()` resolves to seconds, so consecutive inserts in a
    test tie on `created_at`. Tests that depend on recency MUST pass
    explicit `created_at` datetimes (e.g. via incrementing microseconds).

    `signature_prompt_version` (v1.5 DRIFT-2): defaults to the running
    `SIGNATURE_PROMPT_VERSION` so the test row passes `_fetch_candidates`'
    cohort filter. Tests that want to exercise the stale-cohort path
    pass a different value explicitly (e.g. the legacy sentinel, or a
    known-different future hash). Pass the literal "__NULL__" to insert
    a real SQL NULL stamp (the R1 grandfather path for rows predating
    the column entirely).
    """
    from liquid_org.composition.signature import SIGNATURE_PROMPT_VERSION
    if raw_composite is None:
        raw_composite = composite
    if signature_prompt_version is None:
        signature_prompt_version = SIGNATURE_PROMPT_VERSION
    elif signature_prompt_version == "__NULL__":
        signature_prompt_version = None
    values = {
        "id": graph_id,
        "task_signature_v2": {
            "embedding": "x",
            "tool_requirements": [],
            "decision_depth": decision_depth,
            "output_modality": output_modality,
        },
        "runtime_config": {"runtime": "langgraph", "topology": "linear"},
        "raw_outcome": {
            "task_class": "code_refactor",
            "axes": {"composite": raw_composite, "ruff": 1.0, "pytest": 1.0, "ast": 1.0},
            "change_applied": True,
            "graded_at": "2026-05-14",
        },
        "outcome_metrics_normalized": {"composite": composite},
        "signature_prompt_version": signature_prompt_version,
    }
    if created_at is not None:
        values["created_at"] = created_at
        values["updated_at"] = created_at
    with engine.begin() as conn:
        conn.execute(org_graphs.insert().values(**values))
        conn.execute(
            org_nodes.insert().values(
                graph_id=graph_id,
                talent_id="t-code-reader",
                node_label="reader",
                ordinal=0,
            )
        )


def test_fetch_candidates_picks_top_scorer_and_thompson_sample_per_bucket():
    """v0.6-C: per (decision_depth × output_modality) bucket, _fetch_candidates
    returns the highest-composite graph AND one Beta-Bernoulli Thompson-
    sampled graph. The v0.3 recency tiebreaker is gone — replaced by
    Thompson sampling, which is calibrated exploration rather than a
    hardcoded "most-recent" slot.

    With a seeded RNG the Thompson pick is deterministic. Invariants:
      1. Top-scorer always appears (exploitation, unchanged from v0.3).
      2. Buckets with a single graph still contribute that one row.
      3. A bucket's Thompson pick and top-scorer may collide — total
         candidate count per bucket is 1 or 2.
    """
    import random as _random
    from datetime import datetime, timezone

    from liquid_org.orchestrator import _fetch_candidates

    engine = _seeded_engine()
    base = datetime(2026, 5, 14, 12, 0, 0, tzinfo=timezone.utc)

    def _at(offset_secs: int):
        from datetime import timedelta
        return base + timedelta(seconds=offset_secs)

    # Bucket A: (one-shot, code-patch). g-A1 is the z-top-scorer.
    # raw_composite=1.0 so all three pass the v0.5 quality gate; `composite`
    # is the z-score the exploitation slot ranks on.
    _insert_graph_with_sig_and_score(engine, "g-A1", "one-shot", "code-patch", composite=1.0, raw_composite=1.0, created_at=_at(0))
    _insert_graph_with_sig_and_score(engine, "g-A2", "one-shot", "code-patch", composite=0.3, raw_composite=1.0, created_at=_at(1))
    _insert_graph_with_sig_and_score(engine, "g-A3", "one-shot", "code-patch", composite=0.6, raw_composite=1.0, created_at=_at(2))
    # Bucket B: (multi-step, code-patch). Only one graph — should still appear.
    _insert_graph_with_sig_and_score(engine, "g-B1", "multi-step", "code-patch", composite=0.5, raw_composite=1.0, created_at=_at(3))

    candidates = _fetch_candidates(engine, rng=_random.Random(42))
    ids = {c.graph_id for c in candidates}

    # Bucket A's top-scorer must appear (exploitation guarantee).
    assert "g-A1" in ids, f"top-scorer missing; got {ids}"
    # Bucket B's only graph appears (top-scorer AND Thompson pick collide).
    assert "g-B1" in ids
    # At least one row from bucket A made it.
    bucket_a_picks = {"g-A1", "g-A2", "g-A3"} & ids
    assert len(bucket_a_picks) >= 1
    # Total: 1-2 per bucket; 2 buckets → 2-3 candidates total.
    assert len(candidates) in (2, 3), (
        f"bucket count gone wrong; got {len(candidates)} candidates: {ids}"
    )


def test_fetch_candidates_drops_imperfect_parents():
    """v0.5 quality gate: graphs with raw composite < 1.0 (partial-pass or
    fail) must NOT appear as candidates. This is the direct fix for the
    v0.4 csv-quote-handling -0.133 regression where the proposer faithfully
    imitated a lint-flagging idiom from a partial-pass parent."""
    from datetime import datetime, timezone

    from liquid_org.orchestrator import _fetch_candidates

    engine = _seeded_engine()
    base = datetime(2026, 5, 14, 12, 0, 0, tzinfo=timezone.utc)

    def _at(offset_secs: int):
        from datetime import timedelta
        return base + timedelta(seconds=offset_secs)

    # Perfect parent — qualifies.
    _insert_graph_with_sig_and_score(
        engine, "g-perfect", "one-shot", "code-patch",
        composite=1.0, raw_composite=1.0, created_at=_at(0),
    )
    # Partial-pass parent (e.g. pytest+AST pass, ruff fail = 0.67).
    _insert_graph_with_sig_and_score(
        engine, "g-partial", "one-shot", "code-patch",
        composite=0.67, raw_composite=0.67, created_at=_at(1),
    )
    # Full failure parent.
    _insert_graph_with_sig_and_score(
        engine, "g-failed", "one-shot", "code-patch",
        composite=0.0, raw_composite=0.0, created_at=_at(2),
    )

    candidates = _fetch_candidates(engine)
    ids = {c.graph_id for c in candidates}
    assert ids == {"g-perfect"}, (
        f"only perfect parent should survive the v0.5 quality gate; got {ids}"
    )


def test_fetch_candidates_excludes_ungraded_graphs():
    """v0.5: a graph that was persisted but has no raw_outcome yet (e.g.
    grader crashed mid-run) cannot be trusted as a parent — exclude it."""
    import sqlalchemy as sa

    from liquid_org.orchestrator import _fetch_candidates
    from liquid_org.orgs.schema import org_graphs

    engine = _seeded_engine()
    with engine.begin() as conn:
        conn.execute(
            org_graphs.insert().values(
                id="g-ungraded",
                task_signature_v2={
                    "embedding": "x",
                    "tool_requirements": [],
                    "decision_depth": "one-shot",
                    "output_modality": "code-patch",
                },
                runtime_config={"runtime": "langgraph", "topology": "linear"},
                # No raw_outcome set.
            )
        )
        # Sanity: the row IS in the DB.
        n = conn.execute(sa.select(sa.func.count()).select_from(org_graphs)).scalar_one()
        assert n == 1

    assert _fetch_candidates(engine) == []


def test_fetch_candidates_respects_hard_cap():
    """Even with many buckets, CANDIDATE_LIMIT caps the candidate count."""
    from liquid_org.orchestrator import CANDIDATE_LIMIT, _fetch_candidates

    engine = _seeded_engine()
    # Create enough unique (depth × modality) buckets to exceed the cap.
    depths = ["one-shot", "multi-step", "debate"]
    modalities = ["code-patch", "report", "diff+tests"]
    i = 0
    for d in depths:
        for m in modalities:
            # Multiple graphs per bucket so each contributes 2 candidates.
            _insert_graph_with_sig_and_score(engine, f"g-{i:02d}-top", d, m, composite=1.0)
            _insert_graph_with_sig_and_score(engine, f"g-{i:02d}-mid", d, m, composite=0.5)
            _insert_graph_with_sig_and_score(engine, f"g-{i:02d}-new", d, m, composite=0.3)
            i += 1
    # 9 buckets × 2 candidates each = 18 selected, > CANDIDATE_LIMIT (12).

    candidates = _fetch_candidates(engine)
    assert len(candidates) <= CANDIDATE_LIMIT


def test_matcher_called_exactly_once_when_candidates_exist():
    engine = _seeded_engine()
    _insert_completed_graph(
        engine,
        "g-prior",
        topology_name="linear",
        members={
            "reader": "t-code-reader",
            "proposer": "t-refactor-proposer",
            "runner": "t-test-runner",
            "auditor": "t-lint-auditor",
        },
    )
    matcher_response = json.dumps({"rankings": []})  # no match
    matcher_client = RecordingLLM(canned=matcher_response)
    factory, _ = _factory_with_canned({})

    compose_and_run(
        "x",
        engine=engine,
        llm_factory=factory,
        signature_client=RecordingLLM(_signature_response("one-shot")),
        matcher_client=matcher_client,
    )

    assert len(matcher_client.prompts) == 1
    assert "g-prior" in matcher_client.prompts[0]


def test_orchestrator_fails_loudly_when_pool_missing_a_role():
    """A LINEAR-shaped task (one-shot) requires lint-auditor in the pool."""
    engine = make_engine("sqlite:///:memory:")
    create_all(engine)
    from liquid_org.talents.schema import talents

    partial_seeds = [s for s in SEED_TALENTS if s["id"] != "t-lint-auditor"]
    with engine.begin() as conn:
        for s in partial_seeds:
            conn.execute(
                talents.insert().values(
                    id=s["id"],
                    persona_prompt=s["persona_prompt"],
                    tools=s["tools"],
                    model_preference=s["model_preference"],
                    performance_history=[],
                    tags=s["tags"],
                )
            )

    factory, _ = _factory_with_canned({})
    try:
        compose_and_run(
            "x",
            engine=engine,
            llm_factory=factory,
            signature_client=RecordingLLM(_signature_response("one-shot")),
        )
    except ValueError as e:
        assert "lint-auditor" in str(e)
    else:
        raise AssertionError("expected ValueError for missing role")


def test_seed_talents_into_is_idempotent():
    engine = _seeded_engine()
    second = seed_talents_into(engine)
    assert second == 0


def test_random_baseline_is_seeded_unique_and_persists_artifact_provenance(
    monkeypatch,
):
    engine = _seeded_engine()
    factory, _ = _factory_with_canned({})
    captured: dict = {}

    def capture_artifact(graph_id, *, signature, runtime_config, messages, members):
        captured.update(
            graph_id=graph_id,
            runtime_config=runtime_config,
            signature=signature,
            messages=messages,
            members=members,
        )

    import liquid_org.orchestrator as orch

    monkeypatch.setattr(orch, "write_compose_artifacts", capture_artifact)
    graph_id, _, _ = compose_and_run(
        "x",
        engine=engine,
        llm_factory=factory,
        signature_client=RecordingLLM(_signature_response("one-shot")),
        retrieval_enabled=False,
        random_baseline=True,
        random_seed=17,
        trial_metadata={"execution_index": 3, "warmup_corpus_id": "warm-a"},
    )

    with engine.connect() as conn:
        graph = conn.execute(
            sa.select(org_graphs).where(org_graphs.c.id == graph_id)
        ).one()
        nodes = conn.execute(
            sa.select(org_nodes.c.node_label, org_nodes.c.talent_id)
            .where(org_nodes.c.graph_id == graph_id)
            .order_by(org_nodes.c.ordinal)
        ).all()

    assert graph.runtime_config["topology"] in {"linear", "hub-and-spoke"}
    assert len({node.talent_id for node in nodes}) == len(nodes)
    expected = {
        "selection": "random-baseline",
        "random_seed": 17,
        "trial": {"execution_index": 3, "warmup_corpus_id": "warm-a"},
    }
    assert graph.runtime_config["composition"] == expected
    assert captured["runtime_config"]["composition"] == expected


def test_random_baseline_requires_disabled_retrieval_and_seed():
    engine = _seeded_engine()
    factory, _ = _factory_with_canned({})
    base = {
        "engine": engine,
        "llm_factory": factory,
        "signature_client": RecordingLLM(_signature_response("one-shot")),
        "random_baseline": True,
    }
    import pytest

    with pytest.raises(ValueError, match="retrieval_enabled=False"):
        compose_and_run("x", **base)
    base["retrieval_enabled"] = False
    with pytest.raises(ValueError, match="random_seed"):
        compose_and_run("x", **base)


def test_direct_warmup_run_marks_db_and_compose_artifact(monkeypatch):
    engine = _seeded_engine()
    factory, _ = _factory_with_canned({})
    artifact_runtime: dict = {}

    def capture_artifact(graph_id, *, signature, runtime_config, messages, members):
        artifact_runtime.update(runtime_config)

    import liquid_org.orchestrator as orch

    monkeypatch.setattr(orch, "write_compose_artifacts", capture_artifact)
    graph_id, _, _ = compose_and_run(
        "provision warmup",
        engine=engine,
        llm_factory=factory,
        signature_client=RecordingLLM(_signature_response("one-shot")),
        retrieval_enabled=False,
        warmup_corpus_id="warm-a",
    )
    with engine.connect() as conn:
        runtime_config = conn.execute(
            sa.select(org_graphs.c.runtime_config).where(org_graphs.c.id == graph_id)
        ).scalar_one()

    expected = {"role": "warmup", "id": "warm-a"}
    assert runtime_config["composition"]["corpus"] == expected
    assert artifact_runtime["composition"]["corpus"] == expected
    assert runtime_config["composition"]["trial"] == {}


def test_seeded_member_assignment_is_independent_of_pool_order():
    import random

    forward = _assign_members(HUB_AND_SPOKE, list(SEED_TALENTS), rng=random.Random(31))
    reverse = _assign_members(
        HUB_AND_SPOKE, list(reversed(SEED_TALENTS)), rng=random.Random(31)
    )
    assert forward == reverse


def test_frozen_candidate_ids_bound_the_existing_retrieval_cascade():
    engine = _seeded_engine()
    members = {
        "reader": "t-code-reader",
        "proposer": "t-refactor-proposer",
        "runner": "t-test-runner",
        "auditor": "t-lint-auditor",
    }
    _insert_completed_graph(engine, "g-warmup", "linear", members)
    frozen = frozenset({"g-warmup"})
    _insert_completed_graph(engine, "g-experiment", "linear", members)

    assert {
        candidate.graph_id
        for candidate in _fetch_candidates(
            engine,
            candidate_graph_ids=frozen,
        )
    } == {"g-warmup"}
    assert _fetch_candidates(engine, candidate_graph_ids=frozenset()) == []


def test_default_llm_factory_reuses_caller_for_same_chain():
    """v0.3.1: the factory must return the SAME ModelFallbackCaller for the
    same fallback chain on repeated calls. Without this, the per-instance
    429 cache (added in v0.3) doesn't survive across talent/trial
    boundaries and the latency tax we measured (~10s/trial) persists.

    Conftest autouse fixture resets the cache between tests; within a
    single test the cache should accumulate.
    """
    # Patch out the constructor's credential check — we never invoke the
    # caller, just check identity.
    import liquid_org.orchestrator as orch_mod
    from liquid_org.composition.llm import ModelFallbackCaller

    sentinel_calls = {"n": 0}

    def _fake_factory(_model: str):
        sentinel_calls["n"] += 1
        # Return any non-None callable; ModelFallbackCaller never invokes it
        # until __call__, which we don't trigger here.
        return lambda *a, **kw: "fake"

    # Monkey-patch the inner AnthropicCaller construction by injecting our
    # fake factory into ModelFallbackCaller. We don't go through the
    # default factory's lambda (which builds AnthropicCaller from env).
    orig_factory = orch_mod.ModelFallbackCaller

    def cached_construct(chain):
        return ModelFallbackCaller(chain, caller_factory=_fake_factory)

    orch_mod.ModelFallbackCaller = cached_construct
    try:
        sonnet_talent = {"model_preference": "claude-sonnet-4-6"}
        opus_talent = {"model_preference": "claude-opus-4-7"}

        # Same talent twice → same instance.
        a = orch_mod.default_llm_factory(sonnet_talent)
        b = orch_mod.default_llm_factory(sonnet_talent)
        assert a is b

        # Different chain → different instance.
        c = orch_mod.default_llm_factory(opus_talent)
        assert c is not a

        # Same chain again → still the cached instance.
        d = orch_mod.default_llm_factory(opus_talent)
        assert d is c
    finally:
        orch_mod.ModelFallbackCaller = orig_factory


def test_retrieval_disabled_skips_matcher_even_with_candidates():
    engine = _seeded_engine()
    _insert_completed_graph(
        engine,
        "g-prior",
        topology_name="linear",
        members={
            "reader": "t-code-reader",
            "proposer": "t-refactor-proposer",
            "runner": "t-test-runner",
            "auditor": "t-lint-auditor",
        },
    )
    matcher_client = RecordingLLM(
        canned=json.dumps(
            {"rankings": [{"graph_id": "g-prior", "score": 0.99, "reasoning": "x"}]}
        )
    )
    factory, _ = _factory_with_canned({})

    graph_id, _, _ = compose_and_run(
        "x",
        engine=engine,
        llm_factory=factory,
        signature_client=RecordingLLM(_signature_response("one-shot")),
        matcher_client=matcher_client,
        retrieval_enabled=False,
    )

    # Matcher was NEVER invoked — retrieval is off.
    assert len(matcher_client.prompts) == 0
    # New graph has no parent (no reuse possible without matcher).
    with engine.connect() as conn:
        new = conn.execute(
            sa.select(org_graphs).where(org_graphs.c.id == graph_id)
        ).one()
    assert new.parent_graph_id is None


# ---------------------------------------------------------------------------
# v0.6-B Revise filter
# ---------------------------------------------------------------------------


def test_fetch_candidates_excludes_superseded_graphs():
    """v0.6-B: a graph with `superseded_by` set is no longer a valid parent.
    The Revise step in the recorder marks it; `_fetch_candidates` must skip
    it so retrieval never re-surfaces a parent already improved upon."""
    from datetime import datetime, timezone

    from liquid_org.orchestrator import _fetch_candidates

    engine = _seeded_engine()
    base = datetime(2026, 5, 14, 12, 0, 0, tzinfo=timezone.utc)

    def _at(offset_secs: int):
        from datetime import timedelta
        return base + timedelta(seconds=offset_secs)

    _insert_graph_with_sig_and_score(
        engine, "g-superseded", "one-shot", "code-patch",
        composite=1.0, raw_composite=1.0, created_at=_at(0),
    )
    _insert_graph_with_sig_and_score(
        engine, "g-current", "one-shot", "code-patch",
        composite=1.0, raw_composite=1.0, created_at=_at(1),
    )
    with engine.begin() as conn:
        conn.execute(
            sa.update(org_graphs)
            .where(org_graphs.c.id == "g-superseded")
            .values(
                superseded_by="g-current",
                revise_reason="superseded by g-current: 1.00 > 1.00",
            )
        )

    candidates = _fetch_candidates(engine)
    ids = {c.graph_id for c in candidates}
    assert "g-superseded" not in ids
    assert ids == {"g-current"}


# ---------------------------------------------------------------------------
# v0.6-C Thompson sampling
# ---------------------------------------------------------------------------


def test_fetch_candidates_thompson_favors_high_alpha_parent():
    """v0.6-C: Thompson sampling should favor a parent with strong
    child-success counters (α=10, β=1) over one with weak counters
    (α=1, β=10). Closed-form P(Beta(10,1) > Beta(1,10)) ≈ 0.9999; we
    assert >80% across 100 seeded trials to leave slack for unlucky runs."""
    import random as _random

    from liquid_org.orchestrator import _fetch_candidates

    engine = _seeded_engine()
    _insert_graph_with_sig_and_score(
        engine, "g-X-high-alpha", "one-shot", "code-patch",
        composite=0.0, raw_composite=1.0,
    )
    _insert_graph_with_sig_and_score(
        engine, "g-Y-high-beta", "one-shot", "code-patch",
        composite=0.0, raw_composite=1.0,
    )
    with engine.begin() as conn:
        conn.execute(
            sa.update(org_graphs)
            .where(org_graphs.c.id == "g-X-high-alpha")
            .values(alpha=10, beta=1)
        )
        conn.execute(
            sa.update(org_graphs)
            .where(org_graphs.c.id == "g-Y-high-beta")
            .values(alpha=1, beta=10)
        )

    trials = 100
    x_wins = 0
    for seed in range(trials):
        candidates = _fetch_candidates(engine, rng=_random.Random(seed))
        ids = {c.graph_id for c in candidates}
        if "g-X-high-alpha" in ids:
            x_wins += 1

    assert x_wins > 80, (
        f"high-alpha parent only won {x_wins}/{trials} times — "
        f"Thompson sampling not biasing toward high-α"
    )


def test_fetch_candidates_thompson_is_deterministic_with_seeded_rng():
    """v0.6-C: same seeded RNG must produce the same Thompson pick."""
    import random as _random

    from liquid_org.orchestrator import _fetch_candidates

    engine = _seeded_engine()
    for gid, a, b in [("g-1", 5, 5), ("g-2", 3, 7), ("g-3", 7, 3)]:
        _insert_graph_with_sig_and_score(
            engine, gid, "one-shot", "code-patch",
            composite=0.0, raw_composite=1.0,
        )
        with engine.begin() as conn:
            conn.execute(
                sa.update(org_graphs)
                .where(org_graphs.c.id == gid)
                .values(alpha=a, beta=b)
            )

    first = _fetch_candidates(engine, rng=_random.Random(123))
    second = _fetch_candidates(engine, rng=_random.Random(123))
    assert sorted(c.graph_id for c in first) == sorted(c.graph_id for c in second)


def test_fetch_candidates_thompson_falls_back_to_module_rng_when_not_passed():
    """v0.6-C: callers that don't pass `rng` use the module-level `_rng`.
    Tests monkeypatch it; production callers don't pass the kwarg."""
    import random as _random

    import liquid_org.orchestrator as orch_mod
    from liquid_org.orchestrator import _fetch_candidates

    engine = _seeded_engine()
    for gid, a, b in [("g-1", 9, 1), ("g-2", 1, 9)]:
        _insert_graph_with_sig_and_score(
            engine, gid, "one-shot", "code-patch",
            composite=0.0, raw_composite=1.0,
        )
        with engine.begin() as conn:
            conn.execute(
                sa.update(org_graphs)
                .where(org_graphs.c.id == gid)
                .values(alpha=a, beta=b)
            )

    saved = orch_mod._rng
    try:
        orch_mod._rng = _random.Random(0)
        ids_a = sorted(c.graph_id for c in _fetch_candidates(engine))
        orch_mod._rng = _random.Random(0)
        ids_b = sorted(c.graph_id for c in _fetch_candidates(engine))
    finally:
        orch_mod._rng = saved

    assert ids_a == ids_b


# ---------------------------------------------------------------------------
# v0.6-A BM25 cascade (narrowing, no short-circuit)
# ---------------------------------------------------------------------------


def _insert_graph_with_embedding(
    engine,
    graph_id: str,
    decision_depth: str,
    output_modality: str,
    embedding: str,
    composite: float = 1.0,
    *,
    created_at=None,
    raw_composite: float = 1.0,
):
    """v0.6-A test helper: insert a graph AND index its embedding in FTS5."""
    from liquid_org.composition.signature import SIGNATURE_PROMPT_VERSION
    from liquid_org.store.fts_index import index_graph_signature

    values = {
        "id": graph_id,
        "task_signature_v2": {
            "embedding": embedding,
            "tool_requirements": [],
            "decision_depth": decision_depth,
            "output_modality": output_modality,
        },
        "runtime_config": {"runtime": "langgraph", "topology": "linear"},
        "raw_outcome": {
            "task_class": "code_refactor",
            "axes": {
                "composite": raw_composite,
                "ruff": 1.0,
                "pytest": 1.0,
                "ast": 1.0,
            },
            "change_applied": True,
            "graded_at": "2026-05-14",
        },
        "outcome_metrics_normalized": {"composite": composite},
        # v1.5 DRIFT-2: pass `_fetch_candidates`' cohort filter.
        "signature_prompt_version": SIGNATURE_PROMPT_VERSION,
    }
    if created_at is not None:
        values["created_at"] = created_at
        values["updated_at"] = created_at
    with engine.begin() as conn:
        conn.execute(org_graphs.insert().values(**values))
        conn.execute(
            org_nodes.insert().values(
                graph_id=graph_id,
                talent_id="t-code-reader",
                node_label="reader",
                ordinal=0,
            )
        )
    index_graph_signature(engine, graph_id, embedding)


def test_bm25_cascade_narrows_bucket_to_lexically_similar_candidates():
    """v0.6-A: when a `query_signature` is supplied, BM25 narrows each
    bucket to the top-K most lexically similar graphs BEFORE Pareto +
    Thompson picks run. Unrelated high-composite parents in the same
    bucket must NOT survive when they share no tokens with the query.

    Validates BOTH layers:
      - `bm25_top_k` directly — returns the 3 lexically overlapping graphs.
      - the full cascade — survivors are picked from the BM25-narrowed
        set, and unrelated "far" graphs do not appear.
    """
    import random as _random
    from datetime import datetime, timedelta, timezone

    from liquid_org.composition.signature import TaskSignature
    from liquid_org.orchestrator import _fetch_candidates
    from liquid_org.store.fts_index import bm25_top_k

    engine = _seeded_engine()
    base = datetime(2026, 5, 14, 12, 0, 0, tzinfo=timezone.utc)

    def _at(offset_secs):
        return base + timedelta(seconds=offset_secs)

    # All 5 in the same (one-shot, code-patch) bucket; embeddings vary
    # from "very similar to query" (g-near*) to "no overlap" (g-far*).
    _insert_graph_with_embedding(
        engine, "g-near1", "one-shot", "code-patch",
        embedding="Refactor authentication module clarity error handling",
        composite=1.0, created_at=_at(0),
    )
    _insert_graph_with_embedding(
        engine, "g-near2", "one-shot", "code-patch",
        embedding="Refactor authentication module clarity logging update",
        composite=0.5, created_at=_at(1),
    )
    _insert_graph_with_embedding(
        engine, "g-mid", "one-shot", "code-patch",
        embedding="Rename authentication helper variables",
        composite=0.3, created_at=_at(-2),
    )
    _insert_graph_with_embedding(
        engine, "g-far1", "one-shot", "code-patch",
        embedding="Generate report tables from warehouse",
        composite=0.9, created_at=_at(3),
    )
    _insert_graph_with_embedding(
        engine, "g-far2", "one-shot", "code-patch",
        embedding="Compile pdf documentation from markdown",
        composite=0.9, created_at=_at(4),
    )

    query: TaskSignature = {
        "embedding": "Refactor the authentication module for clarity.",
        "tool_requirements": ["pytest", "ruff"],
        "decision_depth": "one-shot",
        "output_modality": "code-patch",
    }

    bm25_ids = bm25_top_k(engine, query["embedding"], k=3)
    assert set(bm25_ids) == {"g-near1", "g-near2", "g-mid"}, (
        f"BM25 top-3 should be the 3 lexically overlapping graphs; got {bm25_ids}"
    )

    # End-to-end cascade: BM25 narrows to {near1, near2, mid}; the
    # Pareto-and-Thompson stage runs over THAT set. The unrelated high-
    # composite g-far1/g-far2 must NOT appear despite their composites
    # being competitive in the un-narrowed bucket.
    candidates = _fetch_candidates(
        engine, query_signature=query, rng=_random.Random(0)
    )
    ids = {c.graph_id for c in candidates}

    assert "g-near1" in ids, f"top-scorer missing after cascade; got {ids}"
    assert "g-far1" not in ids, (
        f"BM25 did not filter unrelated high-score g-far1; got {ids}"
    )
    assert "g-far2" not in ids, (
        f"BM25 did not filter unrelated high-score g-far2; got {ids}"
    )
    # All survivors must be from the BM25-narrowed set.
    assert ids.issubset({"g-near1", "g-near2", "g-mid"}), (
        f"candidate leaked from outside BM25 narrowing; got {ids}"
    )


# ---------------------------------------------------------------------------
# v0.8.1 task_class stratification: Thompson buckets keyed by task_class
# ---------------------------------------------------------------------------


def _insert_graph_with_task_class(
    engine,
    graph_id: str,
    decision_depth: str,
    output_modality: str,
    *,
    task_class: str,
    composite: float = 1.0,
    raw_composite: float = 1.0,
    alpha: int = 1,
    beta: int = 1,
    created_at=None,
):
    """v0.8.1 test helper: insert a graph with explicit task_class.

    The existing `_insert_graph_with_sig_and_score` helper hard-codes
    `task_class="code_refactor"` in the raw_outcome blob. v0.8.1 keys
    the Thompson bucket by `(decision_depth, output_modality, task_class)`
    so we need a helper that lets the test author choose task_class.
    """
    from liquid_org.composition.signature import SIGNATURE_PROMPT_VERSION
    values = {
        "id": graph_id,
        "task_signature_v2": {
            "embedding": "x",
            "tool_requirements": [],
            "decision_depth": decision_depth,
            "output_modality": output_modality,
        },
        "runtime_config": {"runtime": "langgraph", "topology": "linear"},
        "raw_outcome": {
            "task_class": task_class,
            "axes": {
                "composite": raw_composite,
                "ruff": 1.0,
                "pytest": 1.0,
                "ast": 1.0,
            },
            "change_applied": True,
            "graded_at": "2026-05-14",
        },
        "outcome_metrics_normalized": {"composite": composite},
        "alpha": alpha,
        "beta": beta,
        # v1.5 DRIFT-2: pass `_fetch_candidates`' cohort filter.
        "signature_prompt_version": SIGNATURE_PROMPT_VERSION,
    }
    if created_at is not None:
        values["created_at"] = created_at
        values["updated_at"] = created_at
    with engine.begin() as conn:
        conn.execute(org_graphs.insert().values(**values))
        conn.execute(
            org_nodes.insert().values(
                graph_id=graph_id,
                talent_id="t-code-reader",
                node_label="reader",
                ordinal=0,
            )
        )


def test_fetch_candidates_stratifies_buckets_by_task_class():
    """v0.8.1: self-mod parents and code_refactor parents that share
    (decision_depth, output_modality) MUST live in separate Thompson
    buckets. Without this, a self-mod monoculture (5 graphs with α=3
    each after only 5 cycles) deterministically wins the Thompson pick
    for every (one-shot, code-patch) match — including incoming
    code_refactor tasks — within ~20 more cycles. Reviewer's words:
    'self-mod and code_refactor become non-fungible at retrieval time.'

    This test inserts 5 self_mod graphs in the (one-shot, code-patch)
    bucket with crushingly high alpha (10) and one code_refactor graph
    in the SAME (one-shot, code-patch) signature space with weak counts
    (α=1, β=1). Pre-v0.8.1, the self-mod graphs would dominate the
    Thompson exploration pick AND the code_refactor graph could lose
    the top-scorer slot to a self-mod. Post-v0.8.1, the code_refactor
    graph is alone in its (one-shot, code-patch, code_refactor) bucket
    and must always appear.
    """
    import random as _random

    from liquid_org.orchestrator import _fetch_candidates

    engine = _seeded_engine()
    # 5 self-mod parents with high alpha (the "monoculture poisoning"
    # shape — every recent self-mod cycle was a success, no failures).
    for i in range(5):
        _insert_graph_with_task_class(
            engine,
            f"g-self-mod-{i}",
            decision_depth="one-shot",
            output_modality="code-patch",
            task_class="self_mod",
            composite=1.0,
            raw_composite=1.0,
            alpha=10,
            beta=1,
        )
    # 1 code_refactor parent with vanilla Beta(1,1).
    _insert_graph_with_task_class(
        engine,
        "g-code-refactor",
        decision_depth="one-shot",
        output_modality="code-patch",
        task_class="code_refactor",
        composite=1.0,
        raw_composite=1.0,
        alpha=1,
        beta=1,
    )

    # Run the cascade across many seeds; under stratification the
    # code_refactor graph appears in EVERY result (it's alone in its
    # bucket and contributes both the top-scorer and the Thompson pick).
    # Under the old (depth, modality)-only bucketing, the high-alpha
    # self-mod graphs would dominate Thompson sampling and the
    # code_refactor parent's top-scorer slot would be the only
    # guarantee — and even that could be challenged by a self_mod with
    # higher z-score composite.
    appearances = 0
    trials = 30
    for seed in range(trials):
        candidates = _fetch_candidates(engine, rng=_random.Random(seed))
        ids = {c.graph_id for c in candidates}
        if "g-code-refactor" in ids:
            appearances += 1
    assert appearances == trials, (
        f"v0.8.1 stratification broken: code_refactor parent only "
        f"appeared {appearances}/{trials} times; expected {trials}/{trials} "
        f"(it should be alone in its (one-shot, code-patch, code_refactor) "
        f"bucket and contribute every cycle)."
    )


def test_fetch_candidates_back_compat_for_single_task_class_corpus():
    """v0.8.1: when every graph in the store shares the same task_class
    (today's reality on `liquid.db` — every recorded outcome is
    `code_refactor`), the new key `(decision_depth, output_modality,
    task_class)` collapses to the same set of buckets as the v0.6
    key `(decision_depth, output_modality)` — byte-identical behavior.

    This is the load-bearing back-compat invariant: the stratification
    change must not perturb retrieval on any existing corpus that
    hasn't started recording self_mod outcomes yet.
    """
    import random as _random

    from liquid_org.orchestrator import _fetch_candidates

    engine = _seeded_engine()
    # Several graphs across two (depth, modality) buckets, all in the
    # same task_class — mirrors today's liquid.db shape.
    for i, (depth, modality) in enumerate([
        ("one-shot", "code-patch"),
        ("one-shot", "code-patch"),
        ("multi-step", "code-patch"),
        ("multi-step", "code-patch"),
    ]):
        _insert_graph_with_task_class(
            engine,
            f"g-cr-{i}",
            decision_depth=depth,
            output_modality=modality,
            task_class="code_refactor",
            composite=0.5 + 0.1 * i,
            raw_composite=1.0,
        )
    candidates = _fetch_candidates(engine, rng=_random.Random(42))
    ids = {c.graph_id for c in candidates}

    # Two buckets, each with two graphs → top-scorer per bucket survives.
    # Bucket 1 (one-shot): g-cr-1 has the higher composite (0.6 vs 0.5).
    # Bucket 2 (multi-step): g-cr-3 has the higher composite (0.8 vs 0.7).
    assert "g-cr-1" in ids, f"top-scorer of bucket 1 missing; got {ids}"
    assert "g-cr-3" in ids, f"top-scorer of bucket 2 missing; got {ids}"


def test_fetch_candidates_missing_task_class_goes_to_none_bucket():
    """v0.8.1: graphs whose `raw_outcome.task_class` field is absent
    (hand-inserted rows, legacy artifacts, etc.) fall into a `None`
    bucket key. They DO contribute candidates — they just don't
    cross-pollinate with labelled rows. This keeps the v0.5 quality
    gate's surviving rows reachable even when task_class metadata
    happens to be missing.
    """
    import random as _random

    from liquid_org.orchestrator import _fetch_candidates

    engine = _seeded_engine()
    # One graph with task_class set, one without — same (depth, modality).
    _insert_graph_with_task_class(
        engine,
        "g-labelled",
        decision_depth="one-shot",
        output_modality="code-patch",
        task_class="code_refactor",
        composite=1.0,
        raw_composite=1.0,
    )
    from liquid_org.composition.signature import SIGNATURE_PROMPT_VERSION
    with engine.begin() as conn:
        conn.execute(org_graphs.insert().values(
            id="g-unlabelled",
            task_signature_v2={
                "embedding": "x",
                "tool_requirements": [],
                "decision_depth": "one-shot",
                "output_modality": "code-patch",
            },
            runtime_config={"runtime": "langgraph", "topology": "linear"},
            raw_outcome={
                # Deliberately NO `task_class` key.
                "axes": {
                    "composite": 1.0, "ruff": 1.0, "pytest": 1.0, "ast": 1.0,
                },
                "change_applied": True,
                "graded_at": "2026-05-14",
            },
            outcome_metrics_normalized={"composite": 1.0},
            # v1.5 DRIFT-2: pass `_fetch_candidates`' cohort filter.
            signature_prompt_version=SIGNATURE_PROMPT_VERSION,
        ))
        conn.execute(
            org_nodes.insert().values(
                graph_id="g-unlabelled",
                talent_id="t-code-reader",
                node_label="reader",
                ordinal=0,
            )
        )

    candidates = _fetch_candidates(engine, rng=_random.Random(0))
    ids = {c.graph_id for c in candidates}
    # Both survive the quality gate (raw composite == 1.0). They sit in
    # different (depth, modality, task_class) buckets so both appear.
    assert ids == {"g-labelled", "g-unlabelled"}, (
        f"missing-task_class row was either filtered out or merged with "
        f"the labelled bucket; got {ids}"
    )


# ---------------------------------------------------------------------------
# v1.5 DRIFT-2: signature_prompt_version cohort filter
# ---------------------------------------------------------------------------


def test_fetch_candidates_filters_stale_prompt_version(monkeypatch):
    """v1.5 DRIFT-2 / R1 (grandfather): the cohort filter EXCLUDES only
    rows stamped with a KNOWN-DIFFERENT, non-legacy
    `signature_prompt_version`. It GRANDFATHERS unknown-provenance rows:
      - the running `SIGNATURE_PROMPT_VERSION` (current cohort) → kept
      - the legacy sentinel "legacy-pre-v1.5" (back-filled by the v15001
        migration onto pre-v1.5 rows) → kept
      - NULL / missing (rows predating the stamp) → kept

    Rationale: rows predating versioning have unknown — NOT
    proven-different — provenance. Nuking the entire legacy corpus by
    default (the old strict `== SIGNATURE_PROMPT_VERSION` filter) caused
    total loss of retrieval/reuse/lineage on any populated legacy DB,
    with no error. Only a genuinely-different FUTURE prompt cohort
    (e.g. "deadbeef1234") is excluded.

    Also verifies the `LIQUID_ALLOW_LEGACY_SIGNATURES=1` escape hatch
    still re-admits even known-different future cohorts.
    """
    # Default: no env override.
    monkeypatch.delenv("LIQUID_ALLOW_LEGACY_SIGNATURES", raising=False)

    from liquid_org.orchestrator import _fetch_candidates

    engine = _seeded_engine()

    # Use distinct buckets so each row has its own deterministic
    # top-scorer slot — the test asserts cohort filtering, not
    # bucket-level selection competition.
    # Row stamped with the running prompt version — kept.
    _insert_graph_with_sig_and_score(
        engine,
        "g-current",
        "one-shot",
        "code-patch",
        composite=1.0,
        raw_composite=1.0,
    )
    # Row stamped with the legacy sentinel — GRANDFATHERED (kept) by
    # default. This is the R1 fix: pre-v1.5 rows the migration
    # back-filled must NOT be silently nuked.
    _insert_graph_with_sig_and_score(
        engine,
        "g-legacy",
        "multi-step",
        "code-patch",
        composite=1.0,
        raw_composite=1.0,
        signature_prompt_version="legacy-pre-v1.5",
    )
    # Row with a NULL/missing stamp — also GRANDFATHERED (kept). Same
    # unknown-provenance class as the sentinel.
    _insert_graph_with_sig_and_score(
        engine,
        "g-null",
        "branching",
        "code-patch",
        composite=1.0,
        raw_composite=1.0,
        signature_prompt_version="__NULL__",
    )
    # Row stamped with a KNOWN-DIFFERENT, non-legacy hash — a genuinely
    # different future cohort. EXCLUDED by default.
    _insert_graph_with_sig_and_score(
        engine,
        "g-future",
        "one-shot",
        "diagnosis",
        composite=1.0,
        raw_composite=1.0,
        signature_prompt_version="deadbeef1234",
    )

    candidates = _fetch_candidates(engine)
    ids = {c.graph_id for c in candidates}
    assert ids == {"g-current", "g-legacy", "g-null"}, (
        f"grandfather filter should keep current + legacy-sentinel + "
        f"NULL rows and drop only the known-different future cohort; "
        f"got {ids}"
    )
    assert "g-future" not in ids, (
        "a row stamped with a known-different non-legacy version must "
        "still be excluded by default"
    )

    # Escape hatch: with the env override set, even the known-different
    # future cohort is re-admitted (full drift tolerance).
    monkeypatch.setenv("LIQUID_ALLOW_LEGACY_SIGNATURES", "1")
    candidates_with_override = _fetch_candidates(engine)
    ids_override = {c.graph_id for c in candidates_with_override}
    assert ids_override == {"g-current", "g-legacy", "g-null", "g-future"}, (
        f"LIQUID_ALLOW_LEGACY_SIGNATURES=1 should re-admit even the "
        f"known-different future cohort; got {ids_override}"
    )


def test_fetch_candidates_keeps_legacy_corpus_by_default(monkeypatch):
    """v1.5 DRIFT-2 / R1: a real legacy corpus (every row stamped with
    the "legacy-pre-v1.5" sentinel the v15001 migration back-fills)
    returns NON-ZERO candidates by default — no env override needed.

    This pins the core regression R1 closes: post-migration, the strict
    `== SIGNATURE_PROMPT_VERSION` filter excluded EVERY legacy row (the
    sentinel never equals the sha256 hash) → the matcher silently
    returned zero candidates → total loss of retrieval/reuse/lineage of
    the historical corpus.
    """
    monkeypatch.delenv("LIQUID_ALLOW_LEGACY_SIGNATURES", raising=False)

    from liquid_org.orchestrator import _fetch_candidates

    engine = _seeded_engine()

    # An entirely legacy corpus — 3 rows in distinct buckets, all
    # back-filled to the sentinel (the post-migration shape of a
    # populated pre-v1.5 DB).
    for gid, depth in (
        ("g-leg-1", "one-shot"),
        ("g-leg-2", "multi-step"),
        ("g-leg-3", "branching"),
    ):
        _insert_graph_with_sig_and_score(
            engine,
            gid,
            depth,
            "code-patch",
            composite=1.0,
            raw_composite=1.0,
            signature_prompt_version="legacy-pre-v1.5",
        )

    candidates = _fetch_candidates(engine)
    ids = {c.graph_id for c in candidates}
    assert ids, (
        "a fully-legacy corpus must return non-zero candidates by "
        "default — the grandfather filter preserves the historical "
        "corpus instead of nuking it post-migration"
    )
    assert ids == {"g-leg-1", "g-leg-2", "g-leg-3"}, (
        f"all legacy-sentinel rows should be grandfathered in; got {ids}"
    )


def test_persist_new_graph_stamps_prompt_version(monkeypatch):
    """v1.5 DRIFT-2: every row written by `_persist_new_graph` (the
    end-to-end `compose_and_run` happy path) carries the current
    `SIGNATURE_PROMPT_VERSION`. Without the stamp, future
    `_fetch_candidates` calls — and the lifecycle's active-counts
    grouping — would mix this row's cohort with arbitrary other
    cohorts.
    """
    from liquid_org.composition.signature import SIGNATURE_PROMPT_VERSION

    monkeypatch.delenv("LIQUID_ALLOW_LEGACY_SIGNATURES", raising=False)
    engine = _seeded_engine()
    factory, _ = _factory_with_canned({})

    graph_id, _, _ = compose_and_run(
        "Tiny one-line tweak",
        engine=engine,
        llm_factory=factory,
        signature_client=RecordingLLM(_signature_response("one-shot")),
    )

    with engine.connect() as conn:
        row = conn.execute(
            sa.select(org_graphs.c.signature_prompt_version).where(
                org_graphs.c.id == graph_id
            )
        ).one()
    assert row.signature_prompt_version == SIGNATURE_PROMPT_VERSION, (
        f"new graph row missing the running prompt-version stamp; "
        f"got {row.signature_prompt_version!r}, expected "
        f"{SIGNATURE_PROMPT_VERSION!r}"
    )


# ---------------------------------------------------------------------------
# v1.5 GOODHART-2: matcher candidate pool refuses ungated self_mod rows
# ---------------------------------------------------------------------------


def _insert_self_mod_graph_with_gate(
    engine,
    graph_id: str,
    *,
    gated_by: str | None,
    decision_depth: str = "one-shot",
    output_modality: str = "code-patch",
    composite: float = 1.0,
    raw_composite: float = 1.0,
):
    """v1.5 GOODHART-2 test helper: insert a self_mod graph row with
    an explicit recorder-side gate-provenance stamp. When `gated_by`
    is None, NO stamp is written (legacy-row shape — the matcher
    must accept these).
    """
    from liquid_org.composition.signature import SIGNATURE_PROMPT_VERSION
    raw_outcome = {
        "task_class": "self_mod",
        "axes": {
            "composite": raw_composite,
            "ruff": 1.0,
            "pytest": 1.0,
            "ast": 1.0,
        },
        "change_applied": True,
        "graded_at": "2026-05-14",
    }
    if gated_by is not None:
        raw_outcome["gated_by"] = gated_by
    values = {
        "id": graph_id,
        "task_signature_v2": {
            "embedding": "x",
            "tool_requirements": [],
            "decision_depth": decision_depth,
            "output_modality": output_modality,
        },
        "runtime_config": {"runtime": "langgraph", "topology": "linear"},
        "raw_outcome": raw_outcome,
        "outcome_metrics_normalized": {"composite": composite},
        "alpha": 1,
        "beta": 1,
        "signature_prompt_version": SIGNATURE_PROMPT_VERSION,
    }
    with engine.begin() as conn:
        conn.execute(org_graphs.insert().values(**values))
        conn.execute(
            org_nodes.insert().values(
                graph_id=graph_id,
                talent_id="t-code-reader",
                node_label="reader",
                ordinal=0,
            )
        )


def test_fetch_candidates_excludes_ungated_self_mod_rows(monkeypatch):
    """v1.5 GOODHART-2: rows whose `raw_outcome.gated_by == "ungated"`
    were persisted by a debug path that bypassed both production gates
    (judge + coverage). The matcher candidate pool must NOT learn to
    reuse them — the filter sits next to the existing
    `_passed_all_axes` quality gate. Gated self_mod rows are still
    eligible.
    """
    import random as _random

    from liquid_org.orchestrator import _fetch_candidates

    monkeypatch.delenv("LIQUID_ALLOW_UNGATED_SELF_MOD", raising=False)
    engine = _seeded_engine()

    _insert_self_mod_graph_with_gate(
        engine, "g-self-ungated", gated_by="ungated"
    )
    _insert_self_mod_graph_with_gate(
        engine, "g-self-gated", gated_by="full"
    )

    candidates = _fetch_candidates(engine, rng=_random.Random(0))
    ids = {c.graph_id for c in candidates}
    assert "g-self-gated" in ids, (
        f"gated self_mod row missing from candidate pool; got {ids}"
    )
    assert "g-self-ungated" not in ids, (
        f"ungated self_mod row leaked into candidate pool; got {ids}"
    )


def test_fetch_candidates_env_escape_accepts_ungated(monkeypatch):
    """v1.5 GOODHART-2 escape hatch: when
    LIQUID_ALLOW_UNGATED_SELF_MOD=1 the orchestrator re-admits rows
    flagged `gated_by="ungated"`. Use case: operator hit candidate
    pool starvation after drift-2 + goodhart-1 stratification and
    accepts some gate-honesty drift in exchange for a non-empty
    matcher pool.
    """
    import random as _random

    from liquid_org.orchestrator import _fetch_candidates

    monkeypatch.setenv("LIQUID_ALLOW_UNGATED_SELF_MOD", "1")
    engine = _seeded_engine()

    _insert_self_mod_graph_with_gate(
        engine, "g-self-ungated-env", gated_by="ungated"
    )

    candidates = _fetch_candidates(engine, rng=_random.Random(0))
    ids = {c.graph_id for c in candidates}
    assert "g-self-ungated-env" in ids, (
        f"escape hatch did not re-admit the ungated self_mod row; "
        f"got {ids}"
    )


def test_fetch_candidates_accepts_legacy_unstamped_self_mod_rows(monkeypatch):
    """v1.5 GOODHART-2 back-compat: rows persisted BEFORE the
    `gated_by` stamp existed (no key at all in `raw_outcome`) are
    treated as legacy and accepted. Only rows the recorder has
    AFFIRMATIVELY flagged `gated_by="ungated"` are excluded. This
    keeps the live DB usable across the rollout boundary.
    """
    import random as _random

    from liquid_org.orchestrator import _fetch_candidates

    monkeypatch.delenv("LIQUID_ALLOW_UNGATED_SELF_MOD", raising=False)
    engine = _seeded_engine()

    _insert_self_mod_graph_with_gate(
        engine, "g-self-legacy", gated_by=None  # no stamp at all
    )

    candidates = _fetch_candidates(engine, rng=_random.Random(0))
    ids = {c.graph_id for c in candidates}
    assert "g-self-legacy" in ids, (
        f"legacy unstamped self_mod row was incorrectly filtered; "
        f"got {ids}"
    )


# ---------------------------------------------------------------------------
# v1.5 GOODHART-1: _passed_all_axes refuses composite=None rows
# ---------------------------------------------------------------------------


def _insert_graph_with_composite(
    engine,
    graph_id: str,
    *,
    composite,
    task_class: str = "self_mod",
    decision_depth: str = "one-shot",
    output_modality: str = "code-patch",
):
    """v1.5 GOODHART-1 helper: insert a graph with an arbitrary
    `axes.composite` value (including None) so the orchestrator's
    parent-quality filter can be exercised directly.
    """
    from liquid_org.composition.signature import SIGNATURE_PROMPT_VERSION
    raw_outcome = {
        "task_class": task_class,
        "axes": {
            "composite": composite,
            "ruff": 1.0,
            "pytest": 1.0,
            # `ast` mirrors composite here — the goodhart-1 carve-out
            # has both fields None for the self_mod / no-AST-signal
            # shape, and both filled for other task_classes.
            "ast": composite,
        },
        "change_applied": True,
        "graded_at": "2026-05-14",
        "gated_by": "full",  # so the goodhart-2 filter doesn't bite
    }
    values = {
        "id": graph_id,
        "task_signature_v2": {
            "embedding": "x",
            "tool_requirements": [],
            "decision_depth": decision_depth,
            "output_modality": output_modality,
        },
        "runtime_config": {"runtime": "langgraph", "topology": "linear"},
        "raw_outcome": raw_outcome,
        "outcome_metrics_normalized": (
            {"composite": composite}
            if composite is not None
            else {"composite": None}
        ),
        "alpha": 1,
        "beta": 1,
        "signature_prompt_version": SIGNATURE_PROMPT_VERSION,
    }
    with engine.begin() as conn:
        conn.execute(org_graphs.insert().values(**values))
        conn.execute(
            org_nodes.insert().values(
                graph_id=graph_id,
                talent_id="t-code-reader",
                node_label="reader",
                ordinal=0,
            )
        )


def test_passed_all_axes_refuses_none_composite():
    """v1.5 GOODHART-1: `_passed_all_axes` returns False when the
    row's `raw_outcome.axes.composite` is None. None means "no
    signal" — the recorder explicitly refused to invent a
    structural 1.0 for the self_mod / empty-ast_validation case —
    and a no-signal row must not become an eligible parent.
    Numeric composites at or above the per-class threshold still
    pass, preserving v0.5 semantics for every other task_class.
    """
    from types import SimpleNamespace

    from liquid_org.orchestrator import _passed_all_axes

    # None composite — refused regardless of task_class.
    sm_none = SimpleNamespace(raw_outcome={
        "task_class": "self_mod",
        "axes": {"composite": None},
    })
    assert _passed_all_axes(sm_none) is False
    cr_none = SimpleNamespace(raw_outcome={
        "task_class": "code_refactor",
        "axes": {"composite": None},
    })
    assert _passed_all_axes(cr_none) is False
    # Numeric 1.0 — accepted for both classes (legacy v0.5 floor).
    sm_pass = SimpleNamespace(raw_outcome={
        "task_class": "self_mod",
        "axes": {"composite": 1.0},
    })
    assert _passed_all_axes(sm_pass) is True
    cr_pass = SimpleNamespace(raw_outcome={
        "task_class": "code_refactor",
        "axes": {"composite": 1.0},
    })
    assert _passed_all_axes(cr_pass) is True
    # Numeric below 1.0 — refused (v0.5 behaviour unchanged).
    cr_partial = SimpleNamespace(raw_outcome={
        "task_class": "code_refactor",
        "axes": {"composite": 0.67},
    })
    assert _passed_all_axes(cr_partial) is False
    # Missing raw_outcome entirely — refused (v0.5 behaviour).
    bare = SimpleNamespace(raw_outcome=None)
    assert _passed_all_axes(bare) is False


def test_fetch_candidates_excludes_none_composite_self_mod_rows(monkeypatch):
    """v1.5 GOODHART-1: a self_mod row with `axes.composite=None`
    (the goodhart-1 no-AST-signal case) is NOT eligible as a
    candidate parent. The orchestrator's quality filter sits ahead
    of bucketing, so the row never reaches Thompson sampling or the
    Pareto top-scorer either. A code_refactor row with composite=1.0
    still surfaces — back-compat for the legacy task_class is
    preserved.
    """
    import random as _random

    from liquid_org.orchestrator import _fetch_candidates

    monkeypatch.delenv("LIQUID_ALLOW_UNGATED_SELF_MOD", raising=False)
    engine = _seeded_engine()

    _insert_graph_with_composite(
        engine, "g-sm-none", composite=None, task_class="self_mod"
    )
    _insert_graph_with_composite(
        engine, "g-sm-pass", composite=1.0, task_class="self_mod"
    )
    _insert_graph_with_composite(
        engine, "g-cr-pass", composite=1.0, task_class="code_refactor"
    )

    candidates = _fetch_candidates(engine, rng=_random.Random(0))
    ids = {c.graph_id for c in candidates}
    assert "g-sm-none" not in ids, (
        f"composite=None self_mod row leaked into candidate pool; got {ids}"
    )
    assert "g-sm-pass" in ids, (
        f"numeric-composite self_mod row missing from pool; got {ids}"
    )
    assert "g-cr-pass" in ids, (
        f"code_refactor row excluded — back-compat broken; got {ids}"
    )


def test_min_parent_composite_per_class_dict():
    """v1.5 GOODHART-1 regression: `_MIN_PARENT_COMPOSITE` is a dict
    keyed by task_class with a `_default` fallback. The module-level
    `MIN_PARENT_COMPOSITE` constant stays at 1.0 for legacy importers
    (and is the value `_passed_all_axes` resolves to for unknown
    task_classes via the `_default` key). Pre-promotion, the
    constant was a single float and the self_mod path silently
    inherited code_refactor's threshold — fine until a future
    operator wants to tighten one class without moving the other.
    """
    from liquid_org.orchestrator import (
        _MIN_PARENT_COMPOSITE,
        MIN_PARENT_COMPOSITE,
    )

    assert MIN_PARENT_COMPOSITE == 1.0
    # Required keys present.
    assert "self_mod" in _MIN_PARENT_COMPOSITE
    assert "_default" in _MIN_PARENT_COMPOSITE
    # Same numerical floor for both today — the dict shape is the
    # forward-compatibility carrier, not a behavior change.
    assert _MIN_PARENT_COMPOSITE["self_mod"] == 1.0
    assert _MIN_PARENT_COMPOSITE["_default"] == 1.0


# ---------------------------------------------------------------------------
# v1.5 ANTI-OVERFIT-2 — diversity floor + cross-shard reach-out
# ---------------------------------------------------------------------------


def _insert_typed_graph(
    engine,
    graph_id: str,
    *,
    task_class: str,
    embedding: str,
    decision_depth: str = "one-shot",
    output_modality: str = "code-patch",
    composite: float = 1.0,
    created_at=None,
    reverted: bool | None = None,
):
    """v1.5 ANTI-OVERFIT-2 helper: insert a graph with controlled
    task_class + embedding so the diversity floor and cross-shard
    neighbor logic can be exercised directly.
    """
    from liquid_org.composition.signature import SIGNATURE_PROMPT_VERSION

    values = {
        "id": graph_id,
        "task_signature_v2": {
            "embedding": embedding,
            "tool_requirements": [],
            "decision_depth": decision_depth,
            "output_modality": output_modality,
        },
        "runtime_config": {"runtime": "langgraph", "topology": "linear"},
        "raw_outcome": {
            "task_class": task_class,
            "axes": {
                "composite": composite,
                "ruff": 1.0,
                "pytest": 1.0,
                "ast": composite,
            },
            "change_applied": True,
            "graded_at": "2026-05-14",
            "gated_by": "full",  # avoid the goodhart-2 filter
        },
        "outcome_metrics_normalized": {"composite": composite},
        "alpha": 1,
        "beta": 1,
        "signature_prompt_version": SIGNATURE_PROMPT_VERSION,
    }
    if reverted is not None:
        # v1.5 ROLLBACK-1: exercise the reverted-exclusion filter.
        values["reverted"] = reverted
    if created_at is not None:
        values["created_at"] = created_at
        values["updated_at"] = created_at
    with engine.begin() as conn:
        conn.execute(org_graphs.insert().values(**values))
        conn.execute(
            org_nodes.insert().values(
                graph_id=graph_id,
                talent_id="t-code-reader",
                node_label="reader",
                ordinal=0,
            )
        )


def test_fetch_candidates_diversity_floor_triggers_cross_shard_reach_out():
    """v1.5 ANTI-OVERFIT-2: when the home (one-shot, code-patch, self_mod)
    bucket is monoculture (5 rows clustered tight on embedding cosine),
    `_fetch_candidates` injects at least one candidate from an adjacent
    bucket and annotates it `cross_shard_pick=True` with a non-zero
    `shard_distance`.
    """
    import random as _random
    from datetime import datetime, timedelta, timezone

    from liquid_org.orchestrator import _fetch_candidates

    engine = _seeded_engine()
    base = datetime(2026, 5, 14, 12, 0, 0, tzinfo=timezone.utc)

    # 5 self_mod rows with near-identical embeddings — the CLI-flag
    # template the reviewer observed. Embeddings share enough tokens
    # that the bag-of-words pairwise cosine sits above the 0.92 floor.
    shared = (
        "Add an optional CLI flag for reproducible Thompson sampling "
        "pinning the orchestrator RNG to scripts run_multi_trial.py via"
    )
    for i, name in enumerate(("foo", "bar", "baz", "qux", "quux")):
        _insert_typed_graph(
            engine,
            f"g-sm-{i}",
            task_class="self_mod",
            embedding=f"{shared} --{name}",
            created_at=base + timedelta(seconds=i),
        )

    # One code_refactor row in the SAME (depth, modality) bucket — the
    # cross-shard neighbor `_fetch_candidates` should reach into.
    _insert_typed_graph(
        engine,
        "g-cr-neighbor",
        task_class="code_refactor",
        embedding="Refactor csv handling to honor quoted commas",
        created_at=base + timedelta(seconds=10),
    )

    candidates = _fetch_candidates(engine, rng=_random.Random(0))

    cross_picks = [c for c in candidates if c.cross_shard_pick]
    assert cross_picks, (
        f"diversity floor did NOT trigger cross-shard reach-out; "
        f"got {[(c.graph_id, c.cross_shard_pick) for c in candidates]}"
    )
    # At least one cross-shard candidate must come from the neighbor
    # bucket — i.e. its task_signature_v2 task_class is not self_mod
    # (we infer task_class from `signature` is impossible because
    # task_class isn't a signature axis; assert the graph_id instead).
    cross_ids = {c.graph_id for c in cross_picks}
    assert "g-cr-neighbor" in cross_ids, (
        f"cross-shard pick should resolve to the code_refactor neighbor; "
        f"got cross_picks={cross_ids}"
    )
    # Shard distance is non-zero on the injected candidate (the neighbor
    # differs on the task_class axis).
    for pick in cross_picks:
        assert pick.shard_distance >= 1, (
            f"cross_shard_pick must have shard_distance >= 1; "
            f"got {pick.shard_distance} for {pick.graph_id}"
        )


def test_fetch_candidates_diversity_floor_quiet_on_unsaturated_bucket():
    """v1.5 ANTI-OVERFIT-2 negative case: 5 self_mod rows whose
    embeddings span distinct shapes (median pairwise cosine < threshold)
    do NOT trigger cross-shard reach-out. Healthy bucket = no
    annotation, business as usual.
    """
    import random as _random
    from datetime import datetime, timedelta, timezone

    from liquid_org.orchestrator import _fetch_candidates

    engine = _seeded_engine()
    base = datetime(2026, 5, 14, 12, 0, 0, tzinfo=timezone.utc)

    # 5 self_mod rows with deliberately diverse embeddings (no shared
    # token template beyond stop-words). Median pairwise cosine sits
    # well under 0.92.
    diverse_embeddings = [
        "Add observability metrics endpoint serving prometheus format.",
        "Migrate sqlite schema to add gated_by stamp column.",
        "Tighten judge prompt to reject vacuous AST collapses harder.",
        "Improve test coverage of inventor recursion provenance trail.",
        "Refactor candidate buffer to drop superseded rows lazily.",
    ]
    for i, emb in enumerate(diverse_embeddings):
        _insert_typed_graph(
            engine,
            f"g-sm-{i}",
            task_class="self_mod",
            embedding=emb,
            created_at=base + timedelta(seconds=i),
        )

    # Add a code_refactor neighbor so the test would HAVE a row to inject
    # into if the saturation check fired. Its presence proves the negative
    # (no cross_shard_pick) is not a "no neighbor" artifact.
    _insert_typed_graph(
        engine,
        "g-cr-neighbor",
        task_class="code_refactor",
        embedding="A neighbor row that should not be injected.",
        created_at=base + timedelta(seconds=10),
    )

    candidates = _fetch_candidates(engine, rng=_random.Random(0))

    cross_picks = [c for c in candidates if c.cross_shard_pick]
    assert not cross_picks, (
        f"diverse bucket should NOT trigger cross-shard reach-out; "
        f"got {[(c.graph_id, c.cross_shard_pick) for c in candidates]}"
    )
    # All returned candidates land at shard_distance=0 (home shard).
    for c in candidates:
        assert c.shard_distance == 0, (
            f"unsaturated home bucket should keep shard_distance=0; "
            f"got {c.shard_distance} for {c.graph_id}"
        )


def test_fetch_candidates_cross_shard_fails_gracefully_on_single_class_corpus():
    """v1.5 ANTI-OVERFIT-2 key risk: cross-shard reach-out depends on
    a HEALTHY multi-task pool. When the pool is single-task-class
    (no neighbor shard exists), the cross-shard logic MUST fail
    gracefully — return the home-shard candidates unchanged with no
    annotations.
    """
    import random as _random
    from datetime import datetime, timedelta, timezone

    from liquid_org.orchestrator import _fetch_candidates

    engine = _seeded_engine()
    base = datetime(2026, 5, 14, 12, 0, 0, tzinfo=timezone.utc)

    # 5 monoculture self_mod rows + NO other task_class anywhere.
    shared = (
        "Add an optional CLI flag for reproducible Thompson sampling "
        "pinning the orchestrator RNG to scripts run_multi_trial.py via"
    )
    for i, name in enumerate(("foo", "bar", "baz", "qux", "quux")):
        _insert_typed_graph(
            engine,
            f"g-sm-{i}",
            task_class="self_mod",
            embedding=f"{shared} --{name}",
            created_at=base + timedelta(seconds=i),
        )

    # Should NOT raise; returns home-shard candidates only.
    candidates = _fetch_candidates(engine, rng=_random.Random(0))
    assert candidates, "expected home-shard candidates back; got empty"
    for c in candidates:
        assert c.cross_shard_pick is False
        assert c.shard_distance == 0


def test_shape_monoculture_bounded_cost_on_large_bucket(monkeypatch):
    """v1.5 ANTI-OVERFIT-2 / R3: the pairwise-cosine monoculture test
    must be bounded to the most-recent _DIVERSITY_RECENT_WINDOW (W)
    rows of a bucket — NOT the full K*(K-1)/2 scan that blows up
    superlinearly as the self_mod bucket grows.

    Seed a ~200-row near-identical self_mod bucket (well past W). Assert:
      1. monoculture is STILL detected — a cross_shard_pick is injected
         from the adjacent code_refactor bucket (detection semantics
         unchanged), AND
      2. the cosine loop is BOUNDED — `_is_shape_monoculture` is fed at
         most W embeddings for the saturated self_mod bucket (so the
         O(K^2) cost is O(W^2) = O(1) in bucket size).
    """
    import random as _random
    from datetime import datetime, timedelta, timezone

    import liquid_org.orchestrator as orch
    from liquid_org.orchestrator import (
        _DIVERSITY_RECENT_WINDOW,
        _fetch_candidates,
    )

    engine = _seeded_engine()
    base = datetime(2026, 5, 14, 12, 0, 0, tzinfo=timezone.utc)

    # ~200 near-identical self_mod rows — the worst-case shape the naive
    # full-scan choked on (measured ~29x slower at 200 vs a 40-row
    # baseline). Shared template + a per-row token so the bag-of-words
    # pairwise cosine sits above the 0.92 floor.
    shared = (
        "Add an optional CLI flag for reproducible Thompson sampling "
        "pinning the orchestrator RNG to scripts run_multi_trial.py via"
    )
    n_rows = 200
    for i in range(n_rows):
        _insert_typed_graph(
            engine,
            f"g-sm-{i}",
            task_class="self_mod",
            embedding=f"{shared} --row{i % 5}",
            created_at=base + timedelta(seconds=i),
        )

    # A code_refactor neighbor in the same (depth, modality) bucket — the
    # cross-shard reach-out target proving detection still fires.
    _insert_typed_graph(
        engine,
        "g-cr-neighbor",
        task_class="code_refactor",
        embedding="Refactor csv handling to honor quoted commas",
        created_at=base + timedelta(seconds=n_rows + 10),
    )

    # Spy on the cosine entry point: record the size of every embedding
    # list it is handed so we can assert the input set is bounded.
    fed_sizes: list[int] = []
    real_is_shape_monoculture = orch._is_shape_monoculture

    def _spy(embeddings, **kwargs):
        fed_sizes.append(len(embeddings))
        return real_is_shape_monoculture(embeddings, **kwargs)

    monkeypatch.setattr(orch, "_is_shape_monoculture", _spy)

    candidates = _fetch_candidates(engine, rng=_random.Random(0))

    # (1) Detection semantics unchanged: monoculture detected → a
    # cross-shard pick from the code_refactor neighbor is injected.
    cross_ids = {c.graph_id for c in candidates if c.cross_shard_pick}
    assert "g-cr-neighbor" in cross_ids, (
        f"R3 must not weaken detection: a 200-row monoculture bucket "
        f"should still trigger cross-shard reach-out to the neighbor; "
        f"got cross picks={cross_ids}"
    )

    # (2) Cost bounded: the saturated self_mod bucket fed the cosine
    # test at most W embeddings — NOT all 200. (The code_refactor
    # neighbor bucket has 1 row, below _DIVERSITY_MIN_BUCKET_SIZE, so it
    # never reaches the cosine test at all.)
    assert fed_sizes, "expected _is_shape_monoculture to be called"
    assert max(fed_sizes) <= _DIVERSITY_RECENT_WINDOW, (
        f"R3 regression: the cosine loop was fed {max(fed_sizes)} "
        f"embeddings (> window {_DIVERSITY_RECENT_WINDOW}); the "
        f"pairwise-cosine cost is unbounded in bucket size again."
    )


def test_fetch_candidates_excludes_reverted_rows():
    """v1.5 ROLLBACK-1: a self_mod graph flagged reverted=True (rolled
    back via scripts/tools/self_mod_revert.py) must NOT resurface in the
    candidate pool, while a non-reverted sibling survives. NULL/False
    rows are treated as not-reverted (only affirmative True is excluded).
    """
    import random as _random
    from datetime import datetime, timedelta, timezone

    from liquid_org.orchestrator import _fetch_candidates

    engine = _seeded_engine()
    base = datetime(2026, 5, 14, 12, 0, 0, tzinfo=timezone.utc)

    # Two self_mod rows in the same bucket: one reverted, one not.
    _insert_typed_graph(
        engine, "g-kept", task_class="self_mod",
        embedding="reproducible thompson seed flag run_multi_trial",
        created_at=base, reverted=False,
    )
    _insert_typed_graph(
        engine, "g-reverted", task_class="self_mod",
        embedding="reproducible thompson seed flag run_multi_trial",
        created_at=base + timedelta(seconds=1), reverted=True,
    )

    ids = {c.graph_id for c in _fetch_candidates(engine, rng=_random.Random(0))}
    assert "g-kept" in ids
    assert "g-reverted" not in ids
