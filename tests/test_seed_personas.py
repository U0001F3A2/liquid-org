"""Seed-persona structural tests.

We don't assert prompt *quality* (that's a runtime concern), but we do
guard against accidental drift in the registry shape and ensure every
seed can be inserted into the talents table.
"""

from __future__ import annotations

import sqlalchemy as sa

from liquid_org.orgs.seeds import SEED_TOPOLOGIES
from liquid_org.store.db import create_all, make_engine
from liquid_org.talents.schema import talents
from liquid_org.talents.seeds import SEED_TALENTS, all_seeds


def test_seed_talents_have_unique_ids_and_minimum_count():
    # v1.1 expanded the seed roster from 7 (refactor-only) to 14
    # (added 7 analysis-focused personas). The bound is a floor, not
    # a fixed count — future milestones may add more. We do assert
    # the 7 ORIGINAL refactor seeds remain so back-compat is preserved.
    seeds = all_seeds()
    ids = [s["id"] for s in seeds]
    assert len(set(ids)) == len(ids), "duplicate ids in SEED_TALENTS"
    assert len(seeds) >= 7, (
        "seed roster should never shrink below the original 7 refactor talents"
    )
    refactor_originals = {
        "t-code-reader",
        "t-refactor-proposer",
        "t-test-runner",
        "t-lint-auditor",
        "t-diff-summarizer",
        "t-regression-checker",
        "t-planner",
    }
    assert refactor_originals.issubset(set(ids)), (
        f"missing original refactor talents: {refactor_originals - set(ids)}"
    )


def test_every_seed_has_required_fields():
    for seed in SEED_TALENTS:
        assert seed["id"].startswith("t-"), f"bad id: {seed['id']}"
        assert seed["persona_prompt"].strip(), f"empty prompt: {seed['id']}"
        assert "seed" in seed["tags"]
        assert seed["model_preference"], f"empty model_preference: {seed['id']}"


def test_seeds_insert_round_trip_into_db():
    engine = make_engine("sqlite:///:memory:")
    create_all(engine)
    with engine.begin() as conn:
        for seed in SEED_TALENTS:
            conn.execute(
                talents.insert().values(
                    id=seed["id"],
                    persona_prompt=seed["persona_prompt"],
                    tools=seed["tools"],
                    model_preference=seed["model_preference"],
                    performance_history=[],
                    tags=seed["tags"],
                )
            )
        count = conn.execute(sa.select(sa.func.count()).select_from(talents)).scalar()
    assert count == len(SEED_TALENTS)


def test_seed_topologies_include_originals_and_v1_1_analysis_shapes():
    # v1.1 added two analysis-shaped topologies; the original three
    # remain so back-compat with v0.9 code-refactor flows is preserved.
    names = {t.name for t in SEED_TOPOLOGIES}
    refactor_originals = {"linear", "hub-and-spoke", "debate"}
    v1_1_analysis = {"parallel-fan-in", "adversarial-triangle"}
    assert refactor_originals.issubset(names), (
        f"missing original refactor topologies: {refactor_originals - names}"
    )
    assert v1_1_analysis.issubset(names), (
        f"missing v1.1 analysis topologies: {v1_1_analysis - names}"
    )


def test_seed_topology_edges_reference_existing_node_labels():
    for topo in SEED_TOPOLOGIES:
        labels = {slot.label for slot in topo.slots}
        for edge in topo.edges:
            assert edge.src in labels, f"{topo.name}: src {edge.src!r} not in slots"
            assert edge.dst in labels, f"{topo.name}: dst {edge.dst!r} not in slots"
            assert edge.pattern in {"handoff", "broadcast", "debate", "feedback"}


def test_seed_topology_slots_target_an_existing_persona_role():
    persona_role_hints = {seed["id"].removeprefix("t-") for seed in SEED_TALENTS}
    for topo in SEED_TOPOLOGIES:
        for slot in topo.slots:
            assert slot.role_hint in persona_role_hints, (
                f"{topo.name} slot {slot.label!r} hints at "
                f"{slot.role_hint!r} but no seed persona has that role"
            )
