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


def test_seven_seed_talents_with_unique_ids():
    seeds = all_seeds()
    assert len(seeds) == 7
    ids = [s["id"] for s in seeds]
    assert len(set(ids)) == 7, "duplicate ids in SEED_TALENTS"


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
    assert count == 7


def test_three_seed_topologies_present_and_named():
    names = {t.name for t in SEED_TOPOLOGIES}
    assert names == {"linear", "hub-and-spoke", "debate"}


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
