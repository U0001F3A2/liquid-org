"""v1.3-m6.2 — Tests for auto_evolve (reflector + inventor wiring).

Coverage:
  - autoevolve_enabled: env-var gate honored (truthy/falsy/missing)
  - reflect_and_buffer:
    - feature flag OFF → returns None without calling reflector
    - happy path with a flag ON + stub reflector → buffer row inserted
    - reflector returns no_change → buffer row NOT inserted
    - reflector raises → swallowed, returns None
    - buffer write raises → swallowed, returns None
  - cluster_recent_failures:
    - no rows → empty list
    - mix of pass/fail rows → only failures clustered
    - clusters below min_size dropped
    - sorted by cluster size DESC
    - lookback cutoff respected
  - invent_and_buffer:
    - happy path → buffered
    - no_change → skipped
    - inventor raises → swallowed
  - run_inventor_pass: end-to-end with stubs
  - InventorPassResult frozen
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import patch

import pytest
import sqlalchemy as sa

from liquid_org.composition.reflector import TopologySuggestion
from liquid_org.feedback.auto_evolve import (
    InventorPassResult,
    autoevolve_enabled,
    cluster_recent_failures,
    invent_and_buffer,
    reflect_and_buffer,
    run_inventor_pass,
)
from liquid_org.feedback.candidate_buffer import (
    count_by_status_talent,
    count_by_status_topology,
)
from liquid_org.orgs.schema import org_graphs, org_nodes
from liquid_org.talents.schema import talents as talents_table
from liquid_org.orgs.seeds import LINEAR
from liquid_org.store.db import create_all, make_engine
from liquid_org.talents.inventor import FailureCluster, TalentProposal


@pytest.fixture
def engine(tmp_path: Path):
    db_path = tmp_path / "test.db"
    e = make_engine(f"sqlite:///{db_path}")
    create_all(e)
    return e


@pytest.fixture
def enable_flag(monkeypatch):
    monkeypatch.setenv("LIQUID_V1_3_M6_2_AUTOEVOLVE_ENABLED", "1")


@pytest.fixture
def disable_flag(monkeypatch):
    monkeypatch.delenv("LIQUID_V1_3_M6_2_AUTOEVOLVE_ENABLED", raising=False)


# ---------------------------------------------------------------------------
# autoevolve_enabled
# ---------------------------------------------------------------------------


def test_autoevolve_disabled_by_default(disable_flag):
    assert autoevolve_enabled() is False


@pytest.mark.parametrize("truthy", ["1", "true", "TRUE", "yes", "on", " 1 "])
def test_autoevolve_enabled_on_truthy(monkeypatch, truthy):
    monkeypatch.setenv("LIQUID_V1_3_M6_2_AUTOEVOLVE_ENABLED", truthy)
    assert autoevolve_enabled() is True


@pytest.mark.parametrize("falsy", ["0", "false", "no", "off", "", "garbage"])
def test_autoevolve_disabled_on_falsy_or_garbage(monkeypatch, falsy):
    monkeypatch.setenv("LIQUID_V1_3_M6_2_AUTOEVOLVE_ENABLED", falsy)
    assert autoevolve_enabled() is False


# ---------------------------------------------------------------------------
# reflect_and_buffer
# ---------------------------------------------------------------------------


def _good_suggestion() -> TopologySuggestion:
    # Use LINEAR's actual slot labels so the reflector parser
    # (which the stub bypasses anyway) would have accepted them.
    return TopologySuggestion(
        kind="add_edge",
        src="reader",
        dst="proposer",
        pattern="feedback",
        rationale="proposer asked reader for context mid-stream",
        confidence=0.8,
    )


def test_load_topology_for_graph_returns_none_when_engine_is_none():
    # v1.3-m6.2 hook call sites (esp. self_mod test harness) may pass
    # engine=None. Conservative-fail: no engine → no candidate buffer
    # → silent no-op, not AttributeError.
    from liquid_org.feedback.auto_evolve import load_topology_for_graph

    assert load_topology_for_graph(None, "graph-does-not-exist") is None


def test_reflect_and_buffer_returns_none_when_flag_off(engine, disable_flag):
    with patch(
        "liquid_org.feedback.auto_evolve.reflect"
    ) as mock_reflect:
        result = reflect_and_buffer(
            engine,
            run_id="r1",
            source_graph_id="g1",
            task_description="refactor foo",
            topology=LINEAR,
            trace_messages=[{"talent_id": "t-x", "node_label": "n", "content": "..."}],
            outcome_decision=True,
        )
    assert result is None
    mock_reflect.assert_not_called()


def test_reflect_and_buffer_inserts_when_flag_on(engine, enable_flag):
    with patch(
        "liquid_org.feedback.auto_evolve.reflect",
        return_value=_good_suggestion(),
    ):
        row_id = reflect_and_buffer(
            engine,
            run_id="r1",
            source_graph_id="g1",
            task_description="refactor foo",
            topology=LINEAR,
            trace_messages=[
                {"talent_id": "t-x", "node_label": "n", "content": "..."}
            ],
            outcome_decision=False,
        )
    assert isinstance(row_id, int)
    counts = count_by_status_topology(engine)
    assert counts.get("pending") == 1


def test_reflect_and_buffer_skips_no_change(engine, enable_flag):
    no_change = TopologySuggestion(
        kind="no_change",
        src=None,
        dst=None,
        pattern=None,
        rationale="nothing notable",
        confidence=0.0,
    )
    with patch(
        "liquid_org.feedback.auto_evolve.reflect", return_value=no_change
    ):
        row_id = reflect_and_buffer(
            engine,
            run_id="r1",
            source_graph_id="g1",
            task_description="x",
            topology=LINEAR,
            trace_messages=[
                {"talent_id": "t", "node_label": "n", "content": "c"}
            ],
            outcome_decision=True,
        )
    assert row_id is None
    counts = count_by_status_topology(engine)
    assert counts.get("pending", 0) == 0


def test_reflect_and_buffer_swallows_reflector_exception(engine, enable_flag):
    with patch(
        "liquid_org.feedback.auto_evolve.reflect",
        side_effect=RuntimeError("simulated upstream error"),
    ):
        # Must NOT raise to the caller — trial loop must keep moving.
        row_id = reflect_and_buffer(
            engine,
            run_id="r1",
            source_graph_id="g1",
            task_description="x",
            topology=LINEAR,
            trace_messages=[
                {"talent_id": "t", "node_label": "n", "content": "c"}
            ],
            outcome_decision=True,
        )
    assert row_id is None


def test_reflect_and_buffer_swallows_buffer_exception(engine, enable_flag):
    with patch(
        "liquid_org.feedback.auto_evolve.reflect",
        return_value=_good_suggestion(),
    ), patch(
        "liquid_org.feedback.auto_evolve.put_topology_suggestion",
        side_effect=RuntimeError("simulated DB error"),
    ):
        row_id = reflect_and_buffer(
            engine,
            run_id="r1",
            source_graph_id="g1",
            task_description="x",
            topology=LINEAR,
            trace_messages=[
                {"talent_id": "t", "node_label": "n", "content": "c"}
            ],
            outcome_decision=True,
        )
    assert row_id is None


# ---------------------------------------------------------------------------
# cluster_recent_failures
# ---------------------------------------------------------------------------


def _ensure_talent(conn, talent_id: str, *, tags: list | None = None) -> None:
    """Insert a stub talent row if absent (FK constraint on org_nodes).

    `tags` lets a test mark a talent as inventor-promoted (pass
    ["v1.1-invented"]) so the v1.3-m6.3 recursion-guard filter can
    be exercised."""
    existing = conn.execute(
        sa.select(talents_table.c.id).where(talents_table.c.id == talent_id)
    ).first()
    if existing is None:
        conn.execute(
            talents_table.insert().values(
                id=talent_id,
                persona_prompt="stub",
                tools=[],
                model_preference="claude-opus-4-7",
                performance_history=[],
                tags=tags or [],
                archived=False,
            )
        )


def _insert_graph(
    engine,
    *,
    graph_id: str,
    composite: float,
    judge_decision: bool | None = None,
    members: dict | None = None,
    invented_talents: set | None = None,
    task_class: str = "self_mod",
    created_at: datetime | None = None,
):
    """Helper: insert one org_graphs row using the SAME shape the
    real recorder writes (axes.composite, org_nodes for members).

    v1.3-m6.2.1: prior fixture wrote `composite` + `members` to
    `raw_outcome` directly, which masked the broken data contract
    `cluster_recent_failures` was reading from. This helper now
    writes the real recorder shape so the tests exercise the
    actual production path."""
    raw_outcome = {
        "task_class": task_class,
        "axes": {"composite": composite},
    }
    if judge_decision is not None:
        raw_outcome["judge_verdict"] = {"decision": judge_decision}
    now = created_at or datetime.now(UTC).replace(tzinfo=None)
    with engine.begin() as conn:
        conn.execute(
            org_graphs.insert().values(
                id=graph_id,
                task_signature_v2={"decision_depth": "one-shot"},
                runtime_config={"runtime": "langgraph", "topology": "linear"},
                outcome_metrics_normalized=None,
                raw_outcome=raw_outcome,
                created_at=now,
            )
        )
        if members:
            invented = invented_talents or set()
            for ordinal, (slot_label, talent_id) in enumerate(members.items()):
                tags = ["v1.1-invented"] if talent_id in invented else []
                _ensure_talent(conn, talent_id, tags=tags)
                conn.execute(
                    org_nodes.insert().values(
                        graph_id=graph_id,
                        talent_id=talent_id,
                        node_label=slot_label,
                        ordinal=ordinal,
                    )
                )


def test_cluster_recent_failures_empty_db(engine):
    assert cluster_recent_failures(engine) == []


def test_cluster_recent_failures_filters_passes(engine):
    # 4 successes — should produce zero clusters
    for i in range(4):
        _insert_graph(
            engine,
            graph_id=f"g-pass-{i}",
            composite=0.9,
            judge_decision=True,
            members={"slot": "t-test-runner"},
        )
    assert cluster_recent_failures(engine, min_cluster_size=2) == []


def test_cluster_recent_failures_clusters_by_proximate_talent(engine):
    # 3 failures attributed to t-test-runner + 1 to t-code-reader.
    # min_cluster_size=3 means only the test-runner cluster survives.
    for i in range(3):
        _insert_graph(
            engine,
            graph_id=f"g-fail-runner-{i}",
            composite=0.2,
            judge_decision=False,
            members={"slot": "t-test-runner"},
        )
    _insert_graph(
        engine,
        graph_id="g-fail-reader-0",
        composite=0.2,
        judge_decision=False,
        members={"slot": "t-code-reader"},
    )
    clusters = cluster_recent_failures(engine, min_cluster_size=3)
    assert len(clusters) == 1
    assert clusters[0].proximate_talent_id == "t-test-runner"
    assert clusters[0].cluster_size == 3


def test_cluster_recent_failures_sorted_by_size_desc(engine):
    for i in range(5):
        _insert_graph(
            engine,
            graph_id=f"g-runner-{i}",
            composite=0.1,
            judge_decision=False,
            members={"slot": "t-test-runner"},
        )
    for i in range(3):
        _insert_graph(
            engine,
            graph_id=f"g-reader-{i}",
            composite=0.1,
            judge_decision=False,
            members={"slot": "t-code-reader"},
        )
    clusters = cluster_recent_failures(engine, min_cluster_size=2)
    assert len(clusters) == 2
    assert clusters[0].cluster_size == 5
    assert clusters[1].cluster_size == 3


def test_cluster_recent_failures_lookback_cutoff(engine):
    # 3 fresh failures + 3 old ones — only the fresh ones cluster.
    fresh = datetime.now(UTC).replace(tzinfo=None)
    old = fresh - timedelta(days=14)
    for i in range(3):
        _insert_graph(
            engine,
            graph_id=f"g-fresh-{i}",
            composite=0.1,
            judge_decision=False,
            members={"slot": "t-test-runner"},
            created_at=fresh,
        )
    for i in range(3):
        _insert_graph(
            engine,
            graph_id=f"g-old-{i}",
            composite=0.1,
            judge_decision=False,
            members={"slot": "t-test-runner"},
            created_at=old,
        )
    clusters = cluster_recent_failures(
        engine, lookback_days=7, min_cluster_size=2, now=fresh
    )
    assert len(clusters) == 1
    assert clusters[0].cluster_size == 3


def test_cluster_recent_failures_filters_by_task_class(engine):
    # v1.3-m6.2.1 fix: per-class partition. Without the filter the
    # toy/dogfood/self_mod/real_repo distributions all swirl in one
    # pool and the highest-volume class dominates the inventor.
    for i in range(3):
        _insert_graph(
            engine,
            graph_id=f"g-toy-{i}",
            composite=0.1,
            judge_decision=False,
            members={"slot": "t-toy-runner"},
            task_class="toy",
        )
    for i in range(2):
        _insert_graph(
            engine,
            graph_id=f"g-real-{i}",
            composite=0.1,
            judge_decision=False,
            members={"slot": "t-real-fixer"},
            task_class="real_repo",
        )
    # Without filter: both clusters surface (subject to min size).
    all_clusters = cluster_recent_failures(engine, min_cluster_size=2)
    assert {c.proximate_talent_id for c in all_clusters} == {
        "t-toy-runner", "t-real-fixer",
    }
    # With filter: only the requested class.
    toy_only = cluster_recent_failures(
        engine, min_cluster_size=2, task_class="toy",
    )
    assert len(toy_only) == 1
    assert toy_only[0].proximate_talent_id == "t-toy-runner"
    real_only = cluster_recent_failures(
        engine, min_cluster_size=2, task_class="real_repo",
    )
    assert len(real_only) == 1
    assert real_only[0].proximate_talent_id == "t-real-fixer"


def test_cluster_recent_failures_excludes_inventor_promoted_head(engine):
    # v1.3-m6.3 recursion guard: a graph whose LAST slot is an
    # inventor-promoted talent (t-invented) but whose upstream slot
    # is a seed (t-seed) should attribute to t-seed, not t-invented.
    # This stops the t-X → t-X-v2 → -v3 clone runaway.
    for i in range(3):
        _insert_graph(
            engine,
            graph_id=f"g-recursion-{i}",
            composite=0.1,
            judge_decision=False,
            # ordinal 0 = t-seed, ordinal 1 (last) = t-invented
            members={"reader": "t-seed", "runner": "t-invented"},
            invented_talents={"t-invented"},
        )
    # Default (exclude_inventor_promoted=True): attributes to t-seed.
    clusters = cluster_recent_failures(engine, min_cluster_size=3)
    assert len(clusters) == 1
    assert clusters[0].proximate_talent_id == "t-seed"

    # Opt out: the invented talent becomes the head again.
    clusters_no_filter = cluster_recent_failures(
        engine, min_cluster_size=3, exclude_inventor_promoted=False,
    )
    assert len(clusters_no_filter) == 1
    assert clusters_no_filter[0].proximate_talent_id == "t-invented"


def test_cluster_all_invented_members_falls_back_to_unknown(engine):
    # If EVERY member is inventor-promoted, attribution falls through
    # to "unknown" (no non-invented talent to blame). The operator
    # sees an unattributed cluster rather than a clone-seeding head.
    for i in range(3):
        _insert_graph(
            engine,
            graph_id=f"g-all-invented-{i}",
            composite=0.1,
            judge_decision=False,
            members={"reader": "t-inv-a", "runner": "t-inv-b"},
            invented_talents={"t-inv-a", "t-inv-b"},
        )
    clusters = cluster_recent_failures(engine, min_cluster_size=3)
    assert len(clusters) == 1
    assert clusters[0].proximate_talent_id == "unknown"


def test_cluster_recent_failures_e2e_contract_with_real_recorder(engine):
    # v1.3-m6.2.1 fix: the prior auto_evolve tests synthesized
    # raw_outcome shapes by hand. NONE of them piped a real
    # `record_outcome_for_graph` call into `cluster_recent_failures`.
    # That gap was the reason the original ship was structurally
    # broken (composite key wrong, members key wrong) yet 30/30
    # tests passed. This test closes the contract.
    from liquid_org.eval.grader import GraderResult
    from liquid_org.feedback.recorder import record_outcome_for_graph

    # Need a real talent + a real graph + a real org_nodes row that
    # the recorder won't help us populate (graph creation is the
    # orchestrator's job). Mimic the orchestrator's insert pattern
    # so the recorder + cluster query both see canonical data.
    with engine.begin() as conn:
        _ensure_talent(conn, "t-e2e-runner")
        conn.execute(
            org_graphs.insert().values(
                id="g-e2e-1",
                task_signature_v2={"decision_depth": "one-shot"},
                runtime_config={
                    "runtime": "langgraph", "topology": "linear",
                },
                outcome_metrics_normalized=None,
                raw_outcome=None,
            )
        )
        conn.execute(
            org_nodes.insert().values(
                graph_id="g-e2e-1",
                talent_id="t-e2e-runner",
                node_label="slot",
                ordinal=0,
            )
        )

    failing = GraderResult(
        ruff_ok=False, pytest_ok=False, ast_validation={},
        raw={"pytest": "1 failed"},
        pytest_passed=0, pytest_failed=1,
    )
    # Insert two more so we clear min_cluster_size=3 default.
    for i in range(2, 4):
        gid = f"g-e2e-{i}"
        with engine.begin() as conn:
            conn.execute(
                org_graphs.insert().values(
                    id=gid,
                    task_signature_v2={"decision_depth": "one-shot"},
                    runtime_config={
                        "runtime": "langgraph", "topology": "linear",
                    },
                    outcome_metrics_normalized=None,
                    raw_outcome=None,
                )
            )
            conn.execute(
                org_nodes.insert().values(
                    graph_id=gid,
                    talent_id="t-e2e-runner",
                    node_label="slot",
                    ordinal=0,
                )
            )
    for gid in ("g-e2e-1", "g-e2e-2", "g-e2e-3"):
        record_outcome_for_graph(
            gid, failing, task_class="self_mod",
            engine=engine, change_applied=True,
        )

    clusters = cluster_recent_failures(engine, min_cluster_size=3)
    assert len(clusters) == 1, (
        "real-recorder write should produce a clusterable failure "
        "signal — if this assertion fails, the data contract "
        "between recorder and cluster_recent_failures is broken again."
    )
    assert clusters[0].proximate_talent_id == "t-e2e-runner"
    assert clusters[0].cluster_size == 3


# ---------------------------------------------------------------------------
# invent_and_buffer
# ---------------------------------------------------------------------------


def _good_proposal() -> TalentProposal:
    return TalentProposal(
        kind="propose",
        id_hint="t-async-debugger",
        persona_prompt=(
            "You debug Python async-IO failures. Given a traceback "
            "plus the failing coroutine source, identify the most "
            "likely root cause. Output JSON with root_cause, evidence, "
            "and a suggested_fix."
        ),
        tools=("read_file",),
        model_preference="claude-opus-4-7",
        tags=("v1.1-invented", "debugger"),
        rationale="cluster of asyncio failures with no existing match",
        confidence=0.8,
    )


def _no_change_proposal() -> TalentProposal:
    return TalentProposal(
        kind="no_change",
        id_hint=None,
        persona_prompt=None,
        tools=None,
        model_preference=None,
        tags=None,
        rationale="no gap identified",
        confidence=0.0,
    )


def _cluster() -> FailureCluster:
    return FailureCluster(
        proximate_talent_id="t-test-runner",
        failure_excerpts=("err 1", "err 2", "err 3"),
        cluster_size=3,
    )


def test_invent_and_buffer_happy_path(engine):
    with patch(
        "liquid_org.feedback.auto_evolve.invent",
        return_value=_good_proposal(),
    ):
        row_id, status = invent_and_buffer(engine, _cluster())
    assert status == "buffered"
    assert isinstance(row_id, int)
    counts = count_by_status_talent(engine)
    assert counts.get("pending") == 1


def test_invent_and_buffer_no_change(engine):
    with patch(
        "liquid_org.feedback.auto_evolve.invent",
        return_value=_no_change_proposal(),
    ):
        row_id, status = invent_and_buffer(engine, _cluster())
    assert status == "no_change"
    assert row_id is None
    assert count_by_status_talent(engine).get("pending", 0) == 0


def test_invent_and_buffer_swallows_inventor_exception(engine):
    with patch(
        "liquid_org.feedback.auto_evolve.invent",
        side_effect=RuntimeError("simulated"),
    ):
        row_id, status = invent_and_buffer(engine, _cluster())
    assert status == "raised"
    assert row_id is None


# ---------------------------------------------------------------------------
# run_inventor_pass
# ---------------------------------------------------------------------------


def test_run_inventor_pass_returns_empty_when_flag_off(engine, disable_flag):
    # Populate failures that WOULD cluster — but flag is off, so we
    # should get an empty result without touching the LLM.
    for i in range(3):
        _insert_graph(
            engine,
            graph_id=f"g-{i}",
            composite=0.1,
            judge_decision=False,
            members={"slot": "t-test-runner"},
        )
    with patch("liquid_org.feedback.auto_evolve.invent") as mock_invent:
        result = run_inventor_pass(engine)
    assert result.clusters_found == 0
    assert result.proposals_buffered == 0
    mock_invent.assert_not_called()


def test_run_inventor_pass_buffers_per_cluster(engine, enable_flag):
    for i in range(3):
        _insert_graph(
            engine,
            graph_id=f"g-runner-{i}",
            composite=0.1,
            judge_decision=False,
            members={"slot": "t-test-runner"},
        )
    for i in range(3):
        _insert_graph(
            engine,
            graph_id=f"g-reader-{i}",
            composite=0.1,
            judge_decision=False,
            members={"slot": "t-code-reader"},
        )
    with patch(
        "liquid_org.feedback.auto_evolve.invent",
        return_value=_good_proposal(),
    ):
        result = run_inventor_pass(engine, min_cluster_size=3)
    assert result.clusters_found == 2
    assert result.proposals_made == 2
    assert result.proposals_buffered == 2


def test_run_inventor_pass_skips_no_change(engine, enable_flag):
    for i in range(3):
        _insert_graph(
            engine,
            graph_id=f"g-{i}",
            composite=0.1,
            judge_decision=False,
            members={"slot": "t-test-runner"},
        )
    with patch(
        "liquid_org.feedback.auto_evolve.invent",
        return_value=_no_change_proposal(),
    ):
        result = run_inventor_pass(engine, min_cluster_size=3)
    assert result.clusters_found == 1
    assert result.proposals_made == 0
    assert result.skipped_no_change == 1


def test_inventor_pass_result_is_frozen():
    r = InventorPassResult(
        clusters_found=0,
        clusters_passed_threshold=0,
        proposals_made=0,
        proposals_buffered=0,
        skipped_no_change=0,
        skipped_buffer_error=0,
        wall_time_s=0.0,
    )
    with pytest.raises((AttributeError, TypeError)):
        r.proposals_made = 1  # type: ignore[misc]
