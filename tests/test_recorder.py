"""Feedback recorder tests."""

from __future__ import annotations

import sqlalchemy as sa

from liquid_org.eval.grader import GraderResult
from liquid_org.feedback.recorder import (
    AXES,
    _ast_score,
    grader_result_to_axes,
    record_outcome_for_graph,
)
from liquid_org.orgs.schema import org_edges, org_graphs, org_nodes
from liquid_org.store.db import create_all, make_engine
from liquid_org.talents.schema import talents
from liquid_org.talents.seeds import seed_talents_into


def _good_grader_result() -> GraderResult:
    return GraderResult(
        ruff_ok=True,
        pytest_ok=True,
        ast_validation={
            "auth.py": {
                "login": {
                    "function_preserved": True,
                    "signature_match": True,
                    "node_count_delta": 0,
                },
            },
        },
        raw={"ruff": "", "pytest": ""},
    )


def _bad_grader_result() -> GraderResult:
    return GraderResult(
        ruff_ok=False,
        pytest_ok=False,
        ast_validation={
            "auth.py": {
                "login": {
                    "function_preserved": True,
                    "signature_match": False,  # signature drift
                    "node_count_delta": 5,
                },
            },
        },
        raw={"ruff": "", "pytest": ""},
    )


def _insert_graph(engine, graph_id: str, *, talent_ids: list[str]):
    with engine.begin() as conn:
        conn.execute(
            org_graphs.insert().values(
                id=graph_id,
                task_signature_v2={
                    "embedding": "",
                    "tool_requirements": [],
                    "decision_depth": "multi-step",
                    "output_modality": "code-patch",
                },
                runtime_config={"runtime": "langgraph", "topology": "linear"},
            )
        )
        for ordinal, tid in enumerate(talent_ids):
            conn.execute(
                org_nodes.insert().values(
                    graph_id=graph_id,
                    talent_id=tid,
                    node_label=f"slot{ordinal}",
                    ordinal=ordinal,
                )
            )
        for src, dst in zip(talent_ids[:-1], talent_ids[1:], strict=False):
            conn.execute(
                org_edges.insert().values(
                    graph_id=graph_id,
                    src_node_label=src,
                    dst_node_label=dst,
                    comm_pattern="handoff",
                )
            )


def _seeded_engine_with_graph(graph_id: str = "g-1"):
    engine = make_engine("sqlite:///:memory:")
    create_all(engine)
    seed_talents_into(engine)
    _insert_graph(
        engine,
        graph_id,
        talent_ids=[
            "t-code-reader",
            "t-refactor-proposer",
            "t-test-runner",
            "t-lint-auditor",
        ],
    )
    return engine


def test_ast_score_empty_validation_is_one():
    assert _ast_score({}) == 1.0


def test_ast_score_all_preserved_is_one():
    validation = {
        "f.py": {
            "a": {"function_preserved": True, "signature_match": True, "node_count_delta": 0},
            "b": {"function_preserved": True, "signature_match": True, "node_count_delta": 0},
        }
    }
    assert _ast_score(validation) == 1.0


def test_ast_score_half_drift_is_half():
    validation = {
        "f.py": {
            "a": {"function_preserved": True, "signature_match": True, "node_count_delta": 0},
            "b": {"function_preserved": True, "signature_match": False, "node_count_delta": 5},
        }
    }
    assert _ast_score(validation) == 0.5


def test_grader_result_to_axes_composite_is_mean():
    axes = grader_result_to_axes(_good_grader_result())
    assert axes == {"ruff": 1.0, "pytest": 1.0, "ast": 1.0, "composite": 1.0}

    bad = grader_result_to_axes(_bad_grader_result())
    # ruff=0, pytest=0, ast=0 (signature_match=False) -> composite=0
    assert bad == {"ruff": 0.0, "pytest": 0.0, "ast": 0.0, "composite": 0.0}


def test_first_outcome_writes_raw_and_zeroed_normalized():
    """No priors -> z_score returns 0.0 for every axis (n<3 rule)."""
    engine = _seeded_engine_with_graph("g-1")

    normalized = record_outcome_for_graph(
        "g-1",
        _good_grader_result(),
        task_class="code_refactor",
        engine=engine,
    )

    assert set(normalized.keys()) == set(AXES)
    assert all(v == 0.0 for v in normalized.values())  # first run, no priors

    with engine.connect() as conn:
        row = conn.execute(
            sa.select(org_graphs).where(org_graphs.c.id == "g-1")
        ).one()
    assert row.raw_outcome["task_class"] == "code_refactor"
    assert row.raw_outcome["axes"]["composite"] == 1.0
    assert row.outcome_metrics_normalized == normalized


def test_normalized_z_scores_appear_after_three_priors():
    """With 3 varied prior runs, the 4th gets a real z-score."""
    engine = _seeded_engine_with_graph("g-4")
    # Pre-populate three graphs with VARIED composites so stddev > 0.
    # (Identical priors produce stddev=0 → z_score is 0.0 by design;
    # that's tested separately below.)
    prior_composites = [0.0, 0.333, 0.667]
    prior_rufs = [0.0, 0.5, 1.0]  # full spread so 'ruff' axis also has stddev > 0
    for i, (comp, ruff) in enumerate(zip(prior_composites, prior_rufs, strict=False)):
        _insert_graph(engine, f"g-prior-{i}", talent_ids=["t-code-reader"])
        with engine.begin() as conn:
            conn.execute(
                sa.update(org_graphs)
                .where(org_graphs.c.id == f"g-prior-{i}")
                .values(
                    raw_outcome={
                        "task_class": "code_refactor",
                        "axes": {
                            "ruff": ruff,
                            "pytest": 0.0,
                            "ast": 1.0,
                            "composite": comp,
                        },
                        "graded_at": "2026-05-01",
                    },
                )
            )

    # New run scores composite=1.0 (above all priors).
    normalized = record_outcome_for_graph(
        "g-4",
        _good_grader_result(),
        task_class="code_refactor",
        engine=engine,
    )

    # composite z should be strongly positive (we beat priors).
    assert normalized["composite"] > 0
    # Priors had ruff ∈ {0, 0.5, 1.0}; current run has ruff=1.0 (above mean).
    assert normalized["ruff"] > 0


def test_identical_priors_produce_zero_z_score():
    """Edge case: if every prior in the class has the same value, stddev=0
    and z_score returns 0.0 — the explicit 'we don't know yet' signal."""
    engine = _seeded_engine_with_graph("g-flat")
    for i in range(3):
        _insert_graph(engine, f"g-flat-prior-{i}", talent_ids=["t-code-reader"])
        with engine.begin() as conn:
            conn.execute(
                sa.update(org_graphs)
                .where(org_graphs.c.id == f"g-flat-prior-{i}")
                .values(
                    raw_outcome={
                        "task_class": "code_refactor",
                        "axes": {
                            "ruff": 0.0,
                            "pytest": 0.0,
                            "ast": 1.0,
                            "composite": 0.333,
                        },
                        "graded_at": "2026-05-01",
                    },
                )
            )
    normalized = record_outcome_for_graph(
        "g-flat", _good_grader_result(), task_class="code_refactor", engine=engine
    )
    # All-identical priors -> all-zero normalized, regardless of current value.
    assert all(v == 0.0 for v in normalized.values())


def test_priors_filtered_by_task_class():
    """Outcomes in a different task_class must not influence z-scoring."""
    engine = _seeded_engine_with_graph("g-target")
    # Add 3 priors in a DIFFERENT task class — should be ignored.
    for i in range(3):
        _insert_graph(engine, f"g-other-{i}", talent_ids=["t-code-reader"])
        with engine.begin() as conn:
            conn.execute(
                sa.update(org_graphs)
                .where(org_graphs.c.id == f"g-other-{i}")
                .values(
                    raw_outcome={
                        "task_class": "different_class",
                        "axes": {"ruff": 0.0, "pytest": 0.0, "ast": 0.0, "composite": 0.0},
                        "graded_at": "2026-05-01",
                    },
                )
            )

    normalized = record_outcome_for_graph(
        "g-target",
        _good_grader_result(),
        task_class="code_refactor",
        engine=engine,
    )
    # No relevant priors -> all zeros despite the "different_class" data existing.
    assert all(v == 0.0 for v in normalized.values())


def test_appends_one_history_entry_per_member():
    engine = _seeded_engine_with_graph("g-h")
    record_outcome_for_graph(
        "g-h",
        _good_grader_result(),
        task_class="code_refactor",
        engine=engine,
    )

    with engine.connect() as conn:
        for tid in [
            "t-code-reader",
            "t-refactor-proposer",
            "t-test-runner",
            "t-lint-auditor",
        ]:
            history = conn.execute(
                sa.select(talents.c.performance_history).where(talents.c.id == tid)
            ).scalar_one()
            assert len(history) == 1
            entry = history[0]
            assert entry["graph_id"] == "g-h"
            assert entry["task_class"] == "code_refactor"
            assert "node_label" in entry
            assert "composite_z" in entry
            assert "graded_at" in entry

        # Talents NOT in this graph (planner, summarizer, regression) get nothing.
        history = conn.execute(
            sa.select(talents.c.performance_history).where(talents.c.id == "t-planner")
        ).scalar_one()
        assert history == []


def test_idempotency_overwrites_outcomes_but_appends_history():
    engine = _seeded_engine_with_graph("g-r")
    record_outcome_for_graph(
        "g-r", _good_grader_result(), task_class="code_refactor", engine=engine
    )
    record_outcome_for_graph(
        "g-r", _bad_grader_result(), task_class="code_refactor", engine=engine
    )

    # Latest outcome wins on org_graphs (bad refactor's axes).
    with engine.connect() as conn:
        row = conn.execute(
            sa.select(org_graphs).where(org_graphs.c.id == "g-r")
        ).one()
        history = conn.execute(
            sa.select(talents.c.performance_history).where(
                talents.c.id == "t-code-reader"
            )
        ).scalar_one()

    assert row.raw_outcome["axes"]["composite"] == 0.0  # bad result took over
    # But history has both events (append-only).
    assert len(history) == 2


def test_unknown_graph_id_raises():
    engine = _seeded_engine_with_graph("g-1")
    try:
        record_outcome_for_graph(
            "g-nonexistent",
            _good_grader_result(),
            task_class="code_refactor",
            engine=engine,
        )
    except ValueError as e:
        assert "g-nonexistent" in str(e)
    else:
        raise AssertionError("expected ValueError")


def test_change_applied_false_zeros_all_axes():
    """A 'good' grader result paired with change_applied=False must produce
    composite=0 — the grader was looking at the unchanged baseline."""
    engine = _seeded_engine_with_graph("g-noop")
    record_outcome_for_graph(
        "g-noop",
        _good_grader_result(),  # would otherwise score 1.0 across the board
        task_class="code_refactor",
        engine=engine,
        change_applied=False,
        no_op_reason="proposer emitted no detectable diff",
    )
    with engine.connect() as conn:
        row = conn.execute(
            sa.select(org_graphs).where(org_graphs.c.id == "g-noop")
        ).one()
    assert row.raw_outcome["axes"] == {
        "ruff": 0.0,
        "pytest": 0.0,
        "ast": 0.0,
        "composite": 0.0,
    }
    assert row.raw_outcome["change_applied"] is False
    assert row.raw_outcome["no_op_reason"] == "proposer emitted no detectable diff"


def test_change_applied_default_true_preserves_grader():
    """Sanity: existing callers (no change_applied param) work as before."""
    engine = _seeded_engine_with_graph("g-keep")
    record_outcome_for_graph(
        "g-keep",
        _good_grader_result(),
        task_class="code_refactor",
        engine=engine,
    )
    with engine.connect() as conn:
        row = conn.execute(
            sa.select(org_graphs).where(org_graphs.c.id == "g-keep")
        ).one()
    assert row.raw_outcome["axes"]["composite"] == 1.0
    assert row.raw_outcome["change_applied"] is True
