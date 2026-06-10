"""AutoScientists import #2 — dead-end registry tests.

Covers the library (structural hash determinism + name-invariance,
signature determinism, record/load round-trip, min_dead_count threshold,
failing_axis None-on-no-signal), the migration (upgrade/downgrade
round-trip + create_all parity), the recorder enrichment (signature
persisted + gated registry write), the orchestrator's 5th candidate
predicate (flag-gated drop; flag-off byte-identity), and the
proposal-filter shim (stage-1 drop only when flagged; flag-off identity).
"""

from __future__ import annotations

import dataclasses
from pathlib import Path

import pytest
import sqlalchemy as sa
from alembic import command
from alembic.config import Config

from liquid_org.feedback.dead_end_registry import (
    DEAD_END_REGISTRY_ENV,
    dead_end_registry_enabled,
    failing_axis,
    is_dead_end,
    load_dead_ends,
    mutation_signature,
    record_dead_end,
    topology_structural_hash,
)
from liquid_org.feedback.dead_end_schema import dead_end_registry
from liquid_org.orgs.schema import org_graphs
from liquid_org.orgs.seeds import (
    DEBATE,
    HUB_AND_SPOKE,
    LINEAR,
    SeedEdge,
    SeedSlot,
    SeedTopology,
)
from liquid_org.store.db import create_all, make_engine


# ---------------------------------------------------------------------------
# Structural hash + signature determinism
# ---------------------------------------------------------------------------


def test_structural_hash_is_deterministic():
    assert topology_structural_hash(LINEAR) == topology_structural_hash(LINEAR)


def test_structural_hash_ignores_name_and_description():
    """The hash is over STRUCTURE (slots + edges), not the human name —
    a machine-mutated topology can carry any name, so the name must not
    be a structural key."""
    renamed = dataclasses.replace(
        LINEAR, name="totally-different-name", description="totally different"
    )
    assert topology_structural_hash(renamed) == topology_structural_hash(LINEAR)


def test_structural_hash_reflects_slots_and_edges():
    """Two topologies that differ in a slot OR an edge hash differently."""
    assert topology_structural_hash(LINEAR) != topology_structural_hash(DEBATE)

    # Flip ONE edge pattern -> different structure -> different hash.
    flipped_edges = (
        SeedEdge("reader", "proposer", "feedback"),  # was handoff
        *LINEAR.edges[1:],
    )
    flipped = dataclasses.replace(LINEAR, edges=flipped_edges)
    assert topology_structural_hash(flipped) != topology_structural_hash(LINEAR)

    # Same slots+edges declared in a DIFFERENT order -> SAME hash (the
    # hash sorts before digesting).
    reordered = dataclasses.replace(
        LINEAR,
        slots=tuple(reversed(LINEAR.slots)),
        edges=tuple(reversed(LINEAR.edges)),
    )
    assert topology_structural_hash(reordered) == topology_structural_hash(LINEAR)


def test_structural_hash_distinguishes_role_hint():
    """A slot with the same label but a different role_hint is a
    different structure."""
    a = SeedTopology(
        name="x", description="",
        slots=(SeedSlot("s", "reader"),), edges=(),
    )
    b = SeedTopology(
        name="x", description="",
        slots=(SeedSlot("s", "writer"),), edges=(),
    )
    assert topology_structural_hash(a) != topology_structural_hash(b)


def test_mutation_signature_is_deterministic():
    kwargs = dict(
        operator="talent_swap",
        parent_topology_hash="aaaa",
        mutant_topology_hash="bbbb",
        failing_axis="ruff",
    )
    assert mutation_signature(**kwargs) == mutation_signature(**kwargs)


def test_mutation_signature_varies_with_each_field():
    base = dict(
        operator="talent_swap",
        parent_topology_hash="aaaa",
        mutant_topology_hash="bbbb",
        failing_axis="ruff",
    )
    sig = mutation_signature(**base)
    for field_name, new_val in [
        ("operator", "slot_drop"),
        ("parent_topology_hash", "cccc"),
        ("mutant_topology_hash", "dddd"),
        ("failing_axis", "pytest"),
    ]:
        variant = {**base, field_name: new_val}
        assert mutation_signature(**variant) != sig, field_name


# ---------------------------------------------------------------------------
# failing_axis
# ---------------------------------------------------------------------------


def test_failing_axis_returns_lowest_grader_axis():
    axes = {"composite": 0.33, "ruff": 1.0, "pytest": 0.0, "ast": 1.0}
    assert failing_axis(axes) == "pytest"


def test_failing_axis_none_when_composite_none():
    """GOODHART-1: composite=None (self_mod no-AST no-signal) → no axis to
    attribute a failure to → None → the mutation is NOT indexed."""
    axes = {"composite": None, "ruff": 0.0, "pytest": 0.0, "ast": None}
    assert failing_axis(axes) is None


def test_failing_axis_tie_breaks_deterministically():
    """ruff and pytest both 0.0 → the earlier axis in the grader order
    (ruff) wins, deterministically."""
    axes = {"composite": 0.0, "ruff": 0.0, "pytest": 0.0, "ast": 0.0}
    assert failing_axis(axes) == "ruff"


# ---------------------------------------------------------------------------
# record / load round-trip + min_dead_count threshold
# ---------------------------------------------------------------------------


def _engine():
    engine = make_engine("sqlite:///:memory:")
    create_all(engine)
    return engine


def test_create_all_makes_dead_end_table():
    """Schema parity: `create_all` materializes the registry table (the
    Table is registered on the shared metadata via dead_end_schema)."""
    engine = _engine()
    assert sa.inspect(engine).has_table("dead_end_registry")


def test_record_and_load_round_trip():
    engine = _engine()
    sig = mutation_signature(
        operator="talent_swap",
        parent_topology_hash="p",
        mutant_topology_hash="m",
        failing_axis="ruff",
    )
    # Two independent sightings → dead_count reaches 2 → blocked at the
    # default threshold.
    for _ in range(2):
        record_dead_end(
            engine,
            signature=sig,
            operator="talent_swap",
            parent_topology_hash="p",
            mutant_topology_hash="m",
            failing_axis="ruff",
            task_class="code_refactor",
            now="2026-06-03T00:00:00+00:00",
        )
    dead = load_dead_ends(engine, "code_refactor")
    assert sig in dead
    assert is_dead_end(sig, dead)


def test_min_dead_count_threshold_single_failure_not_blocked():
    """Q5: a SINGLE failure (dead_count=1) must NOT block re-proposal at
    the default min_dead_count=2 — one fluke is not a dead-end."""
    engine = _engine()
    sig = mutation_signature(
        operator="slot_drop",
        parent_topology_hash="p",
        mutant_topology_hash="m",
        failing_axis="pytest",
    )
    record_dead_end(
        engine,
        signature=sig,
        operator="slot_drop",
        parent_topology_hash="p",
        mutant_topology_hash="m",
        failing_axis="pytest",
        task_class="code_refactor",
        now="2026-06-03T00:00:00+00:00",
    )
    # 1 sighting → not in the default (min_dead_count=2) dead-set.
    assert sig not in load_dead_ends(engine, "code_refactor")
    # ... but a caller that lowers the bar to 1 DOES see it.
    assert sig in load_dead_ends(engine, "code_refactor", min_dead_count=1)


def test_upsert_increments_dead_count_and_updates_last_seen():
    engine = _engine()
    sig = "fixed-signature"
    record_dead_end(
        engine, signature=sig, operator="op",
        parent_topology_hash="p", mutant_topology_hash="m",
        failing_axis="ast", task_class="self_mod", now="2026-06-03T00:00:00+00:00",
    )
    record_dead_end(
        engine, signature=sig, operator="op",
        parent_topology_hash="p", mutant_topology_hash="m",
        failing_axis="ast", task_class="self_mod", now="2026-06-03T11:11:11+00:00",
    )
    with engine.begin() as conn:
        row = conn.execute(
            sa.select(dead_end_registry).where(
                dead_end_registry.c.signature == sig
            )
        ).one()
    assert row.dead_count == 2
    assert row.first_seen == "2026-06-03T00:00:00+00:00"  # immutable
    assert row.last_seen == "2026-06-03T11:11:11+00:00"  # refreshed


def test_load_dead_ends_is_task_class_scoped():
    engine = _engine()
    sig = "tc-scoped-sig"
    for _ in range(2):
        record_dead_end(
            engine, signature=sig, operator="op",
            parent_topology_hash="p", mutant_topology_hash="m",
            failing_axis="ruff", task_class="code_refactor",
            now="2026-06-03T00:00:00+00:00",
        )
    assert sig in load_dead_ends(engine, "code_refactor")
    # A DIFFERENT task_class does not see this dead-end.
    assert sig not in load_dead_ends(engine, "self_mod")


def test_load_dead_ends_empty_when_table_absent():
    """A DB that never ran the migration / create_all returns an empty
    set rather than raising — degrades to 'no known dead-ends'."""
    engine = make_engine("sqlite:///:memory:")  # NO create_all
    assert load_dead_ends(engine, "code_refactor") == set()


# ---------------------------------------------------------------------------
# Flag gate
# ---------------------------------------------------------------------------


def test_flag_off_by_default(monkeypatch):
    monkeypatch.delenv(DEAD_END_REGISTRY_ENV, raising=False)
    assert dead_end_registry_enabled() is False


def test_flag_on_when_set_to_one(monkeypatch):
    monkeypatch.setenv(DEAD_END_REGISTRY_ENV, "1")
    assert dead_end_registry_enabled() is True
    monkeypatch.setenv(DEAD_END_REGISTRY_ENV, "0")
    assert dead_end_registry_enabled() is False


# ---------------------------------------------------------------------------
# Migration v15003 round-trip + create_all parity
# ---------------------------------------------------------------------------


@pytest.fixture
def _alembic_config(tmp_path: Path) -> tuple[Config, str]:
    repo_root = Path(__file__).resolve().parents[1]
    cfg = Config(str(repo_root / "alembic.ini"))
    db_path = tmp_path / "alembic_v15003.db"
    url = f"sqlite:///{db_path}"
    cfg.set_main_option("sqlalchemy.url", url)
    cfg.set_main_option(
        "script_location", str(repo_root / "liquid_org" / "store" / "migrations")
    )
    return cfg, url


def _has_table(engine, table: str) -> bool:
    return sa.inspect(engine).has_table(table)


def test_v15003_upgrade_creates_table(_alembic_config):
    cfg, url = _alembic_config
    command.upgrade(cfg, "v15002_org_graph_reverted")
    engine = make_engine(url)
    assert not _has_table(engine, "dead_end_registry")
    engine.dispose()

    command.upgrade(cfg, "v15003_dead_end_registry")
    engine = make_engine(url)
    assert _has_table(engine, "dead_end_registry")
    engine.dispose()


def test_v15003_downgrade_drops_table(_alembic_config):
    cfg, url = _alembic_config
    command.upgrade(cfg, "v15003_dead_end_registry")
    engine = make_engine(url)
    assert _has_table(engine, "dead_end_registry")
    engine.dispose()

    command.downgrade(cfg, "v15002_org_graph_reverted")
    engine = make_engine(url)
    assert not _has_table(engine, "dead_end_registry")
    engine.dispose()


def test_v15003_round_trip_up_down_up(_alembic_config):
    cfg, url = _alembic_config
    command.upgrade(cfg, "v15003_dead_end_registry")
    engine = make_engine(url)
    assert _has_table(engine, "dead_end_registry")
    engine.dispose()

    command.downgrade(cfg, "v15002_org_graph_reverted")
    engine = make_engine(url)
    assert not _has_table(engine, "dead_end_registry")
    engine.dispose()

    command.upgrade(cfg, "v15003_dead_end_registry")
    engine = make_engine(url)
    assert _has_table(engine, "dead_end_registry")
    engine.dispose()


# ---------------------------------------------------------------------------
# _fetch_candidates 5th predicate
# ---------------------------------------------------------------------------


def _seed_engine_with_talents():
    from liquid_org.talents.seeds import seed_talents_into

    engine = make_engine("sqlite:///:memory:")
    create_all(engine)
    seed_talents_into(engine)
    return engine


def _insert_candidate(
    engine, graph_id, *, mutation_signature=None, raw_composite=1.0,
    decision_depth="one-shot",
):
    from datetime import datetime, timezone

    from liquid_org.composition.signature import SIGNATURE_PROMPT_VERSION
    from liquid_org.orgs.schema import org_edges, org_nodes

    raw = {
        "task_class": "code_refactor",
        "axes": {"composite": raw_composite, "ruff": 1.0, "pytest": 1.0, "ast": 1.0},
        "change_applied": True,
        "graded_at": "2026-05-14",
    }
    if mutation_signature is not None:
        raw["mutation_signature"] = mutation_signature
    with engine.begin() as conn:
        conn.execute(
            org_graphs.insert().values(
                id=graph_id,
                task_signature_v2={
                    "embedding": "x", "tool_requirements": [],
                    "decision_depth": decision_depth, "output_modality": "code-patch",
                },
                runtime_config={"runtime": "langgraph", "topology": "linear"},
                raw_outcome=raw,
                outcome_metrics_normalized={"composite": 1.0},
                signature_prompt_version=SIGNATURE_PROMPT_VERSION,
                created_at=datetime(2026, 5, 14, tzinfo=timezone.utc),
            )
        )
        conn.execute(
            org_nodes.insert().values(
                graph_id=graph_id, talent_id="t-code-reader",
                node_label="reader", ordinal=0,
            )
        )
        # one edge so the row rehydrates as a real graph
        conn.execute(
            org_edges.insert().values(
                graph_id=graph_id, src_node_label="reader",
                dst_node_label="reader", comm_pattern="handoff",
            )
        )


def _mark_dead(engine, sig, task_class="code_refactor"):
    for _ in range(2):
        record_dead_end(
            engine, signature=sig, operator="talent_swap",
            parent_topology_hash="p", mutant_topology_hash="m",
            failing_axis="ruff", task_class=task_class,
            now="2026-06-03T00:00:00+00:00",
        )


def test_fetch_candidates_excludes_dead_signature_only_when_flag_set(monkeypatch):
    from liquid_org.orchestrator import _fetch_candidates

    dead_sig = "dead-lineage-sig"

    engine = _seed_engine_with_talents()
    # Put the two rows in DIFFERENT buckets so neither is dropped by the
    # per-bucket top-scorer/Thompson selection — isolating the dead-end
    # predicate as the only thing that can remove a row.
    _insert_candidate(
        engine, "g-alive", mutation_signature=None, decision_depth="one-shot"
    )
    _insert_candidate(
        engine, "g-dead", mutation_signature=dead_sig, decision_depth="multi-step"
    )
    _mark_dead(engine, dead_sig)

    # Flag OFF -> the dead row is STILL a candidate (byte-identical to
    # pre-import behavior — no query, no drop).
    monkeypatch.delenv(DEAD_END_REGISTRY_ENV, raising=False)
    ids_off = {c.graph_id for c in _fetch_candidates(engine)}
    assert "g-dead" in ids_off
    assert "g-alive" in ids_off

    # Flag ON -> the dead row is dropped; the non-mutant row survives.
    monkeypatch.setenv(DEAD_END_REGISTRY_ENV, "1")
    ids_on = {c.graph_id for c in _fetch_candidates(engine)}
    assert "g-dead" not in ids_on
    assert "g-alive" in ids_on


def test_fetch_candidates_flag_off_byte_identical(monkeypatch):
    """With the flag OFF the candidate set is identical whether or not a
    dead-end row exists — the predicate is a complete no-op."""
    from liquid_org.orchestrator import _fetch_candidates

    monkeypatch.delenv(DEAD_END_REGISTRY_ENV, raising=False)

    engine = _seed_engine_with_talents()
    dead_sig = "would-be-dead"
    _insert_candidate(engine, "g-1", mutation_signature=dead_sig)
    _mark_dead(engine, dead_sig)

    ids = {c.graph_id for c in _fetch_candidates(engine)}
    assert "g-1" in ids  # not dropped — flag off


def test_fetch_candidates_below_threshold_signature_not_dropped(monkeypatch):
    """A signature seen dead only ONCE (below min_dead_count=2) does NOT
    drop the row even with the flag on."""
    from liquid_org.orchestrator import _fetch_candidates

    monkeypatch.setenv(DEAD_END_REGISTRY_ENV, "1")

    engine = _seed_engine_with_talents()
    sig = "single-failure-sig"
    _insert_candidate(engine, "g-1", mutation_signature=sig)
    # ONE sighting only.
    record_dead_end(
        engine, signature=sig, operator="talent_swap",
        parent_topology_hash="p", mutant_topology_hash="m",
        failing_axis="ruff", task_class="code_refactor",
        now="2026-06-03T00:00:00+00:00",
    )
    ids = {c.graph_id for c in _fetch_candidates(engine)}
    assert "g-1" in ids  # 1 < 2 → not a confirmed dead-end


# ---------------------------------------------------------------------------
# Recorder enrichment — signature persisted + gated registry write
# ---------------------------------------------------------------------------


def _seed_parent_and_mutant(engine, parent_id, mutant_id, *, mutant_composite):
    """Insert a perfect parent and a FAILED mutant child of it (the
    mutant's raw_outcome below the parent / floor). Returns the
    extra_metadata the proposer would have threaded."""
    from liquid_org.orgs.schema import org_edges, org_nodes
    from liquid_org.talents.seeds import seed_talents_into

    seed_talents_into(engine)
    parent_hash = topology_structural_hash(LINEAR)
    mutant_top = dataclasses.replace(
        LINEAR, edges=(SeedEdge("reader", "proposer", "feedback"), *LINEAR.edges[1:])
    )
    mutant_hash = topology_structural_hash(mutant_top)

    with engine.begin() as conn:
        # Parent: perfect composite.
        conn.execute(
            org_graphs.insert().values(
                id=parent_id,
                task_signature_v2={
                    "embedding": "x", "tool_requirements": [],
                    "decision_depth": "one-shot", "output_modality": "code-patch",
                },
                runtime_config={"runtime": "langgraph", "topology": "linear"},
                raw_outcome={
                    "task_class": "code_refactor",
                    "axes": {"composite": 1.0, "ruff": 1.0, "pytest": 1.0, "ast": 1.0},
                },
            )
        )
        # Mutant child row (outcome filled by the recorder).
        conn.execute(
            org_graphs.insert().values(
                id=mutant_id,
                task_signature_v2={
                    "embedding": "x", "tool_requirements": [],
                    "decision_depth": "one-shot", "output_modality": "code-patch",
                },
                runtime_config={"runtime": "langgraph", "topology": "linear"},
                parent_graph_id=parent_id,
            )
        )
        for gid in (parent_id, mutant_id):
            conn.execute(
                org_nodes.insert().values(
                    graph_id=gid, talent_id="t-code-reader",
                    node_label="reader", ordinal=0,
                )
            )
            conn.execute(
                org_edges.insert().values(
                    graph_id=gid, src_node_label="reader",
                    dst_node_label="reader", comm_pattern="handoff",
                )
            )
    return {
        "mutation_op": "edge_pattern_flip",
        "parent_topology_hash": parent_hash,
        "mutant_topology_hash": mutant_hash,
    }


def _failing_grader_result():
    from liquid_org.eval.grader import GraderResult

    # ruff fails -> composite < 1.0 -> a real failure on the ruff axis.
    return GraderResult(
        ruff_ok=False, pytest_ok=True,
        ast_validation={
            "f.py": {"g": {"function_preserved": True, "signature_match": True, "node_count_delta": 0}}
        },
        raw={"ruff": "", "pytest": ""},
    )


def test_recorder_omits_signature_when_flag_off(monkeypatch):
    """Flag OFF -> the raw_outcome blob is byte-identical to a build
    without the registry: NO mutation_signature key is written, regardless
    of what extra_metadata a producer threads, AND no registry row is
    written. (Robust flag-off byte-identity — not merely incidental on
    the absence of a producer.)"""
    from liquid_org.feedback.recorder import record_outcome_for_graph

    monkeypatch.delenv(DEAD_END_REGISTRY_ENV, raising=False)
    engine = make_engine("sqlite:///:memory:")
    create_all(engine)
    meta = _seed_parent_and_mutant(engine, "p1", "m1", mutant_composite=0.0)

    record_outcome_for_graph(
        "m1", _failing_grader_result(),
        task_class="code_refactor", engine=engine,
        now=__import__("datetime").datetime(2026, 6, 3, tzinfo=__import__("datetime").timezone.utc),
        extra_metadata=meta,
    )
    with engine.begin() as conn:
        raw = conn.execute(
            sa.select(org_graphs.c.raw_outcome).where(org_graphs.c.id == "m1")
        ).scalar_one()
    assert "mutation_signature" not in raw  # flag off -> not written
    # ... and NO registry row was written either.
    assert load_dead_ends(engine, "code_refactor", min_dead_count=1) == set()


def test_recorder_persists_signature_when_flag_on(monkeypatch):
    """Flag ON -> the mutation_signature IS persisted into raw_outcome so
    _fetch_candidates can recognize a known-dead lineage by it."""
    from liquid_org.feedback.recorder import record_outcome_for_graph

    monkeypatch.setenv(DEAD_END_REGISTRY_ENV, "1")
    engine = make_engine("sqlite:///:memory:")
    create_all(engine)
    meta = _seed_parent_and_mutant(engine, "p1", "m1", mutant_composite=0.0)

    record_outcome_for_graph(
        "m1", _failing_grader_result(),
        task_class="code_refactor", engine=engine,
        now=__import__("datetime").datetime(2026, 6, 3, tzinfo=__import__("datetime").timezone.utc),
        extra_metadata=meta,
    )
    with engine.begin() as conn:
        raw = conn.execute(
            sa.select(org_graphs.c.raw_outcome).where(org_graphs.c.id == "m1")
        ).scalar_one()
    assert "mutation_signature" in raw  # flag on -> persisted


def test_recorder_writes_registry_only_when_flag_on(monkeypatch):
    from liquid_org.feedback.recorder import record_outcome_for_graph

    monkeypatch.setenv(DEAD_END_REGISTRY_ENV, "1")
    engine = make_engine("sqlite:///:memory:")
    create_all(engine)
    meta = _seed_parent_and_mutant(engine, "p1", "m1", mutant_composite=0.0)

    record_outcome_for_graph(
        "m1", _failing_grader_result(),
        task_class="code_refactor", engine=engine,
        now=__import__("datetime").datetime(2026, 6, 3, tzinfo=__import__("datetime").timezone.utc),
        extra_metadata=meta,
    )
    with engine.begin() as conn:
        raw = conn.execute(
            sa.select(org_graphs.c.raw_outcome).where(org_graphs.c.id == "m1")
        ).scalar_one()
    sig = raw["mutation_signature"]
    # A failed mutant with flag ON → registry row written (dead_count=1).
    assert sig in load_dead_ends(engine, "code_refactor", min_dead_count=1)


def test_recorder_does_not_index_successful_mutant(monkeypatch):
    """A mutant that matched/beat its parent is NOT a dead-end."""
    from liquid_org.eval.grader import GraderResult
    from liquid_org.feedback.recorder import record_outcome_for_graph

    monkeypatch.setenv(DEAD_END_REGISTRY_ENV, "1")
    engine = make_engine("sqlite:///:memory:")
    create_all(engine)
    meta = _seed_parent_and_mutant(engine, "p1", "m1", mutant_composite=1.0)

    good = GraderResult(
        ruff_ok=True, pytest_ok=True,
        ast_validation={
            "f.py": {"g": {"function_preserved": True, "signature_match": True, "node_count_delta": 0}}
        },
        raw={"ruff": "", "pytest": ""},
    )
    record_outcome_for_graph(
        "m1", good, task_class="code_refactor", engine=engine,
        now=__import__("datetime").datetime(2026, 6, 3, tzinfo=__import__("datetime").timezone.utc),
        extra_metadata=meta,
    )
    # composite=1.0 == parent, cleared the floor → NOT a dead-end.
    assert load_dead_ends(engine, "code_refactor", min_dead_count=1) == set()


# ---------------------------------------------------------------------------
# proposal_filter stage 1
# ---------------------------------------------------------------------------


def _mutation_result(topology, op="edge_pattern_flip"):
    from liquid_org.composition.mutator import MutationResult

    return MutationResult(topology=topology, members={}, mutation_op=op)


def test_filter_proposals_flag_off_is_identity(monkeypatch):
    from liquid_org.composition.proposal_filter import filter_proposals

    monkeypatch.delenv(DEAD_END_REGISTRY_ENV, raising=False)
    engine = _engine()
    props = [_mutation_result(LINEAR), _mutation_result(DEBATE)]
    result = filter_proposals(
        props, engine=engine, task_class="code_refactor", parent_topology=LINEAR
    )
    assert result.survivors == props  # unchanged, same objects
    assert all(d.reason == "flag_off" for d in result.log)


def test_filter_proposals_drops_known_dead_end_when_flag_on(monkeypatch):
    from liquid_org.composition.proposal_filter import filter_proposals

    monkeypatch.setenv(DEAD_END_REGISTRY_ENV, "1")
    engine = _engine()

    parent_hash = topology_structural_hash(LINEAR)
    dead_top = DEBATE
    dead_hash = topology_structural_hash(dead_top)
    # Record the (edge_pattern_flip, LINEAR->DEBATE) mutation dead on
    # the ruff axis, twice (reaches the threshold).
    sig = mutation_signature(
        operator="edge_pattern_flip",
        parent_topology_hash=parent_hash,
        mutant_topology_hash=dead_hash,
        failing_axis="ruff",
    )
    for _ in range(2):
        record_dead_end(
            engine, signature=sig, operator="edge_pattern_flip",
            parent_topology_hash=parent_hash, mutant_topology_hash=dead_hash,
            failing_axis="ruff", task_class="code_refactor",
            now="2026-06-03T00:00:00+00:00",
        )

    alive = _mutation_result(LINEAR)  # parent->parent, never recorded dead
    dead = _mutation_result(dead_top)  # parent->DEBATE, known dead
    result = filter_proposals(
        [alive, dead], engine=engine,
        task_class="code_refactor", parent_topology=LINEAR,
    )
    survivor_ids = {id(p) for p in result.survivors}
    assert id(alive) in survivor_ids
    assert id(dead) not in survivor_ids
    # Disposition log records the drop reason.
    dropped = [d for d in result.log if not d.kept]
    assert len(dropped) == 1
    assert dropped[0].reason == "dead_end"


def test_filter_proposals_below_threshold_not_dropped(monkeypatch):
    from liquid_org.composition.proposal_filter import filter_proposals

    monkeypatch.setenv(DEAD_END_REGISTRY_ENV, "1")
    engine = _engine()
    parent_hash = topology_structural_hash(LINEAR)
    dead_hash = topology_structural_hash(DEBATE)
    sig = mutation_signature(
        operator="edge_pattern_flip",
        parent_topology_hash=parent_hash,
        mutant_topology_hash=dead_hash,
        failing_axis="ruff",
    )
    # ONE sighting only — below min_dead_count=2.
    record_dead_end(
        engine, signature=sig, operator="edge_pattern_flip",
        parent_topology_hash=parent_hash, mutant_topology_hash=dead_hash,
        failing_axis="ruff", task_class="code_refactor",
        now="2026-06-03T00:00:00+00:00",
    )
    prop = _mutation_result(DEBATE)
    result = filter_proposals(
        [prop], engine=engine, task_class="code_refactor", parent_topology=LINEAR
    )
    assert result.survivors == [prop]  # 1 < 2 → kept


# ---------------------------------------------------------------------------
# proposal_filter stage 2 (AutoScientists import #3 — the proposal critic)
# ---------------------------------------------------------------------------

PROPOSAL_CRITIC_ENV = "LIQUID_PROPOSAL_CRITIC"
PROPOSAL_CRITIC_HARD_VETO_ENV = "LIQUID_PROPOSAL_CRITIC_HARD_VETO"


class _ScriptedCritic:
    """A fake `LLMCaller` whose response depends on the rendered proposal
    text, so stage-2 tests can script per-proposal critiques. `route` maps
    a substring that must appear in the prompt -> a JSON response string.
    """

    def __init__(self, route: dict[str, str], default: str) -> None:
        self.route = route
        self.default = default
        self.call_count = 0

    def __call__(self, prompt: str, *, max_tokens: int = 2048, temperature=None) -> str:
        self.call_count += 1
        for needle, resp in self.route.items():
            if needle in prompt:
                return resp
        return self.default


def _crit(decision: str, effect: float) -> str:
    return (
        f'{{"decision": "{decision}", "confidence": 0.8, '
        f'"predicted_effect": {effect}, "reason": "scripted"}}'
    )


def test_filter_stage2_both_flags_off_is_noop(monkeypatch):
    """Both critic flags OFF (dead-end flag too) → IDENTITY. No critic
    call even when a critic_client is supplied."""
    from liquid_org.composition.proposal_filter import filter_proposals

    monkeypatch.delenv(DEAD_END_REGISTRY_ENV, raising=False)
    monkeypatch.delenv(PROPOSAL_CRITIC_ENV, raising=False)
    monkeypatch.delenv(PROPOSAL_CRITIC_HARD_VETO_ENV, raising=False)
    critic = _ScriptedCritic({}, _crit("veto", -1.0))
    props = [_mutation_result(LINEAR), _mutation_result(DEBATE)]
    result = filter_proposals(
        props, engine=None, task_class="t", parent_topology=LINEAR,
        critic_client=critic, task="desc",
    )
    assert result.survivors == props  # unchanged, same objects, same order
    assert critic.call_count == 0  # critic never invoked
    assert all(d.reason == "flag_off" for d in result.log)


def test_filter_stage2_flag_on_but_no_client_is_noop(monkeypatch):
    """Critic flag ON but NO client → still a no-op (stage 2 needs both)."""
    from liquid_org.composition.proposal_filter import filter_proposals

    monkeypatch.delenv(DEAD_END_REGISTRY_ENV, raising=False)
    monkeypatch.setenv(PROPOSAL_CRITIC_ENV, "1")
    props = [_mutation_result(LINEAR), _mutation_result(DEBATE)]
    result = filter_proposals(
        props, engine=None, task_class="t", parent_topology=LINEAR,
        critic_client=None,
    )
    assert result.survivors == props
    assert all(d.reason == "flag_off" for d in result.log)


def test_filter_stage2_soft_reorders_by_effect_keeps_all(monkeypatch):
    """SOFT mode (critic flag on, hard-veto off): survivors are REORDERED
    by predicted_effect desc and vetoes are LOGGED but NOTHING is dropped.
    """
    from liquid_org.composition.proposal_filter import filter_proposals

    monkeypatch.delenv(DEAD_END_REGISTRY_ENV, raising=False)
    monkeypatch.setenv(PROPOSAL_CRITIC_ENV, "1")
    monkeypatch.delenv(PROPOSAL_CRITIC_HARD_VETO_ENV, raising=False)

    # Three structurally distinct proposals so the critic can route on
    # their rendered slot/edge shapes. Script: low effect, high effect,
    # and a VETO (still kept in SOFT, with a low-ish effect).
    low = _mutation_result(LINEAR, op="op_low")
    high = _mutation_result(DEBATE, op="op_high")
    vetoed = _mutation_result(HUB_AND_SPOKE, op="op_veto")
    critic = _ScriptedCritic(
        {
            "op_low": _crit("keep", 0.1),
            "op_high": _crit("keep", 0.9),
            "op_veto": _crit("veto", 0.5),
        },
        _crit("keep", 0.0),
    )
    result = filter_proposals(
        [low, high, vetoed], engine=None, task_class="t",
        parent_topology=LINEAR, critic_client=critic, task="desc",
    )
    # All three KEPT (SOFT drops nothing), reordered high(0.9) > veto(0.5)
    # > low(0.1).
    assert [id(p) for p in result.survivors] == [id(high), id(vetoed), id(low)]
    assert critic.call_count == 3
    # The veto is recorded in the disposition log (kept=True in SOFT) with
    # its critique attached.
    veto_disp = [d for d in result.log if d.critique and d.critique.is_veto]
    assert len(veto_disp) == 1
    assert veto_disp[0].kept is True
    assert veto_disp[0].critique.predicted_effect == 0.5


def test_filter_stage2_hard_veto_drops_vetoed(monkeypatch):
    """HARD mode (both critic flags on): decision=='veto' proposals are
    DROPPED; kept ones survive and are still ordered by effect."""
    from liquid_org.composition.proposal_filter import filter_proposals

    monkeypatch.delenv(DEAD_END_REGISTRY_ENV, raising=False)
    monkeypatch.setenv(PROPOSAL_CRITIC_ENV, "1")
    monkeypatch.setenv(PROPOSAL_CRITIC_HARD_VETO_ENV, "1")

    keep_hi = _mutation_result(DEBATE, op="op_keephi")
    keep_lo = _mutation_result(LINEAR, op="op_keeplo")
    vetoed = _mutation_result(HUB_AND_SPOKE, op="op_veto")
    critic = _ScriptedCritic(
        {
            "op_keephi": _crit("keep", 0.8),
            "op_keeplo": _crit("keep", 0.2),
            "op_veto": _crit("veto", -0.9),
        },
        _crit("keep", 0.0),
    )
    result = filter_proposals(
        [keep_hi, keep_lo, vetoed], engine=None, task_class="t",
        parent_topology=LINEAR, critic_client=critic, task="desc",
    )
    survivor_ids = [id(p) for p in result.survivors]
    assert id(vetoed) not in survivor_ids  # dropped
    assert survivor_ids == [id(keep_hi), id(keep_lo)]  # ordered by effect
    dropped = [d for d in result.log if not d.kept]
    assert len(dropped) == 1
    assert dropped[0].reason == "critic_veto"
    assert dropped[0].critique.is_veto


def test_filter_stage2_hard_veto_fails_open_on_critic_outage(monkeypatch):
    """Anti-starvation at the FILTER layer: a raising critic in HARD mode
    must NOT drop everything. `critique_proposal` fails open to keep, so
    every proposal survives despite the outage."""
    from liquid_org.composition.proposal_filter import filter_proposals

    monkeypatch.delenv(DEAD_END_REGISTRY_ENV, raising=False)
    monkeypatch.setenv(PROPOSAL_CRITIC_ENV, "1")
    monkeypatch.setenv(PROPOSAL_CRITIC_HARD_VETO_ENV, "1")

    class _Raising:
        def __call__(self, prompt, *, max_tokens=2048, temperature=None):
            raise RuntimeError("critic 502")

    props = [_mutation_result(LINEAR), _mutation_result(DEBATE)]
    result = filter_proposals(
        props, engine=None, task_class="t", parent_topology=LINEAR,
        critic_client=_Raising(), task="desc",
    )
    # All kept (fail-open) — the pipeline is not starved.
    assert {id(p) for p in result.survivors} == {id(p) for p in props}
    assert all(d.kept for d in result.log)


def test_filter_stage2_runs_after_stage1(monkeypatch):
    """Stage 1 + stage 2 compose: a dead-end is dropped by stage 1 (never
    reaches the critic), the survivor is critiqued by stage 2."""
    from liquid_org.composition.proposal_filter import filter_proposals

    monkeypatch.setenv(DEAD_END_REGISTRY_ENV, "1")
    monkeypatch.setenv(PROPOSAL_CRITIC_ENV, "1")
    engine = _engine()
    parent_hash = topology_structural_hash(LINEAR)
    dead_hash = topology_structural_hash(DEBATE)
    sig = mutation_signature(
        operator="edge_pattern_flip", parent_topology_hash=parent_hash,
        mutant_topology_hash=dead_hash, failing_axis="ruff",
    )
    for _ in range(2):
        record_dead_end(
            engine, signature=sig, operator="edge_pattern_flip",
            parent_topology_hash=parent_hash, mutant_topology_hash=dead_hash,
            failing_axis="ruff", task_class="code_refactor",
            now="2026-06-03T00:00:00+00:00",
        )
    alive = _mutation_result(LINEAR)  # not dead
    dead = _mutation_result(DEBATE)  # stage-1 dead-end
    critic = _ScriptedCritic({}, _crit("keep", 0.3))
    result = filter_proposals(
        [alive, dead], engine=engine, task_class="code_refactor",
        parent_topology=LINEAR, critic_client=critic, task="desc",
    )
    # dead dropped by stage 1; alive survives and was critiqued ONCE.
    assert [id(p) for p in result.survivors] == [id(alive)]
    assert critic.call_count == 1  # only the survivor reached the critic
    kept = [d for d in result.log if d.kept]
    assert len(kept) == 1 and kept[0].critique is not None


def test_filter_proposals_byte_identity_vs_not_calling(monkeypatch):
    """The load-bearing default-off guarantee: routing proposals through
    `filter_proposals` with all flags off yields the SAME objects in the
    SAME order as not calling the shim at all."""
    from liquid_org.composition.proposal_filter import filter_proposals

    monkeypatch.delenv(DEAD_END_REGISTRY_ENV, raising=False)
    monkeypatch.delenv(PROPOSAL_CRITIC_ENV, raising=False)
    monkeypatch.delenv(PROPOSAL_CRITIC_HARD_VETO_ENV, raising=False)
    props = [_mutation_result(LINEAR), _mutation_result(DEBATE), _mutation_result(HUB_AND_SPOKE)]
    not_filtered = list(props)  # the "didn't call the shim" baseline
    filtered = filter_proposals(
        props, engine=None, task_class="t", parent_topology=LINEAR,
    ).survivors
    assert filtered == not_filtered
    assert all(a is b for a, b in zip(filtered, not_filtered))
