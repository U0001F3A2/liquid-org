"""v1.1 M1 — mutator tests.

Each operator gets happy-path + invalid-arg coverage. The
`propose_mutants` dispatcher gets determinism + max-attempts
coverage.
"""

from __future__ import annotations

import random

import pytest

from liquid_org.composition.mutator import (
    HUB_AND_SPOKE,
    LINEAR,
    MutationResult,
    edge_pattern_flip,
    propose_mutants,
    slot_drop,
    slot_insert,
    talent_swap,
    topology_transplant,
)
from liquid_org.talents.seeds import SEED_TALENTS


@pytest.fixture
def pool():
    return list(SEED_TALENTS)


@pytest.fixture
def linear_members(pool):
    """Standard talent assignments for the LINEAR seed topology."""
    by_role = {t["id"].removeprefix("t-"): t for t in pool}
    return {
        "reader": by_role["code-reader"],
        "proposer": by_role["refactor-proposer"],
        "runner": by_role["test-runner"],
        "auditor": by_role["lint-auditor"],
    }


@pytest.fixture
def hub_members(pool):
    by_role = {t["id"].removeprefix("t-"): t for t in pool}
    return {
        "planner": by_role["planner"],
        "reader": by_role["code-reader"],
        "proposer": by_role["refactor-proposer"],
        "runner": by_role["test-runner"],
        "auditor": by_role["lint-auditor"],
    }


# ---------------------------------------------------------------------------
# MutationResult dataclass
# ---------------------------------------------------------------------------


def test_mutation_result_is_frozen_kw_only(linear_members):
    """M1.1 precedent: frozen + kw_only across all v1.x dataclasses."""
    import dataclasses
    r = MutationResult(
        topology=LINEAR,
        members=linear_members,
        mutation_op="test",
    )
    with pytest.raises(dataclasses.FrozenInstanceError):
        r.mutation_op = "different"  # type: ignore[misc]


def test_mutation_result_op_params_defaults_to_empty_dict(linear_members):
    r = MutationResult(
        topology=LINEAR, members=linear_members, mutation_op="x",
    )
    assert r.op_params == {}


# ---------------------------------------------------------------------------
# talent_swap
# ---------------------------------------------------------------------------


def test_talent_swap_replaces_target_slot(pool, linear_members):
    """Swap the auditor slot (currently t-lint-auditor) for
    t-regression-checker. Activates one of the unused talents."""
    result = talent_swap(
        LINEAR, linear_members, pool,
        slot_label="auditor",
        new_talent_id="t-regression-checker",
    )
    assert result is not None
    assert result.topology is LINEAR  # topology unchanged
    assert result.members["auditor"]["id"] == "t-regression-checker"
    # Other slots untouched.
    assert result.members["proposer"]["id"] == "t-refactor-proposer"
    assert result.mutation_op == "talent_swap"
    assert result.op_params == {
        "slot_label": "auditor",
        "new_talent_id": "t-regression-checker",
    }


def test_talent_swap_returns_none_on_unknown_slot(pool, linear_members):
    assert talent_swap(
        LINEAR, linear_members, pool,
        slot_label="nonexistent",
        new_talent_id="t-code-reader",
    ) is None


def test_talent_swap_returns_none_on_unknown_talent(pool, linear_members):
    assert talent_swap(
        LINEAR, linear_members, pool,
        slot_label="reader",
        new_talent_id="t-does-not-exist",
    ) is None


def test_talent_swap_returns_none_on_noop_same_talent(pool, linear_members):
    """Swapping the slot's current talent for itself is a no-op —
    return None so the bandit doesn't waste a Thompson arm on it."""
    assert talent_swap(
        LINEAR, linear_members, pool,
        slot_label="reader",
        new_talent_id="t-code-reader",  # already in that slot
    ) is None


# ---------------------------------------------------------------------------
# slot_insert
# ---------------------------------------------------------------------------


def test_slot_insert_adds_new_node_and_rewires_edges(pool, linear_members):
    """Insert t-diff-summarizer between proposer and runner.
    Activates the other unused talent + adds a checkpoint stage."""
    result = slot_insert(
        LINEAR, linear_members, pool,
        new_label="summarizer",
        new_talent_id="t-diff-summarizer",
        after_label="proposer",
        edge_pattern="handoff",
    )
    assert result is not None
    new_labels = [s.label for s in result.topology.slots]
    assert "summarizer" in new_labels
    # Original proposer → runner edge should now go through summarizer.
    edges_out_of_proposer = [
        e for e in result.topology.edges if e.src == "proposer"
    ]
    # proposer → summarizer (new) AND proposer → runner is rewritten
    # to summarizer → runner.
    edges_into_runner = [
        e for e in result.topology.edges if e.dst == "runner"
    ]
    assert any(e.src == "summarizer" for e in edges_into_runner)
    assert any(
        e.dst == "summarizer" and e.src == "proposer"
        for e in edges_out_of_proposer
    )
    assert result.members["summarizer"]["id"] == "t-diff-summarizer"


def test_slot_insert_rejects_label_collision(pool, linear_members):
    """Inserting a new slot whose label already exists in the
    topology is invalid — refuse rather than silently shadow."""
    assert slot_insert(
        LINEAR, linear_members, pool,
        new_label="reader",  # already in LINEAR
        new_talent_id="t-diff-summarizer",
        after_label="proposer",
    ) is None


def test_slot_insert_rejects_invalid_edge_pattern(pool, linear_members):
    assert slot_insert(
        LINEAR, linear_members, pool,
        new_label="mid",
        new_talent_id="t-diff-summarizer",
        after_label="proposer",
        edge_pattern="telepathy",  # not a valid pattern
    ) is None


def test_slot_insert_rejects_unknown_talent(pool, linear_members):
    assert slot_insert(
        LINEAR, linear_members, pool,
        new_label="mid",
        new_talent_id="t-fake",
        after_label="proposer",
    ) is None


# ---------------------------------------------------------------------------
# slot_drop
# ---------------------------------------------------------------------------


def test_slot_drop_removes_leaf_slot(pool, hub_members):
    """Drop the auditor spoke from HUB. Auditor has 1 in (from
    planner) + 1 out (feedback to planner). Both are removable —
    planner still has 3 other spokes."""
    result = slot_drop(
        HUB_AND_SPOKE, hub_members, pool, slot_label="auditor",
    )
    assert result is not None
    labels = [s.label for s in result.topology.slots]
    assert "auditor" not in labels
    # No dangling edges left.
    assert not any(
        e.src == "auditor" or e.dst == "auditor"
        for e in result.topology.edges
    )
    # Other slots' membership preserved.
    assert "planner" in result.members
    assert "auditor" not in result.members


def test_slot_drop_refuses_to_orphan_upstream(pool, linear_members):
    """Dropping `proposer` from LINEAR (reader → proposer → runner)
    would leave reader with no out-edge AND runner with no in-edge.
    Refuse — the random mutator should skip this and try a different
    slot rather than produce an invalid graph."""
    assert slot_drop(
        LINEAR, linear_members, pool, slot_label="proposer",
    ) is None


def test_slot_drop_returns_none_on_unknown_slot(pool, linear_members):
    assert slot_drop(
        LINEAR, linear_members, pool, slot_label="nonexistent",
    ) is None


# ---------------------------------------------------------------------------
# edge_pattern_flip
# ---------------------------------------------------------------------------


def test_edge_pattern_flip_changes_one_edge(pool, hub_members):
    """Flip planner → proposer from handoff to debate. Same talents,
    same slots, different protocol — tests whether the same team
    works better with debate-shaped communication."""
    result = edge_pattern_flip(
        HUB_AND_SPOKE, hub_members, pool,
        src="planner", dst="proposer", new_pattern="debate",
    )
    assert result is not None
    flipped = [
        e for e in result.topology.edges
        if e.src == "planner" and e.dst == "proposer"
    ]
    assert len(flipped) == 1
    assert flipped[0].pattern == "debate"
    # No other edge changed.
    other_edges = [
        e for e in result.topology.edges
        if not (e.src == "planner" and e.dst == "proposer")
    ]
    for e in other_edges:
        # Find matching parent edge.
        parent_match = [
            pe for pe in HUB_AND_SPOKE.edges
            if pe.src == e.src and pe.dst == e.dst
        ]
        assert parent_match
        assert e.pattern == parent_match[0].pattern


def test_edge_pattern_flip_returns_none_on_missing_edge(pool, linear_members):
    assert edge_pattern_flip(
        LINEAR, linear_members, pool,
        src="reader", dst="auditor",  # no such edge in LINEAR
        new_pattern="debate",
    ) is None


def test_edge_pattern_flip_returns_none_on_noop_same_pattern(
    pool, linear_members
):
    """LINEAR's reader→proposer is already handoff — flipping to
    handoff is a no-op, should return None."""
    assert edge_pattern_flip(
        LINEAR, linear_members, pool,
        src="reader", dst="proposer", new_pattern="handoff",
    ) is None


def test_edge_pattern_flip_returns_none_on_invalid_pattern(pool, linear_members):
    assert edge_pattern_flip(
        LINEAR, linear_members, pool,
        src="reader", dst="proposer", new_pattern="quantum-entanglement",
    ) is None


# ---------------------------------------------------------------------------
# topology_transplant
# ---------------------------------------------------------------------------


def test_topology_transplant_linear_to_hub(pool, linear_members):
    """Recast LINEAR proposer-pipeline as HUB-AND-SPOKE. Preserves
    talent assignments where role_hints match; pulls planner from
    pool (LINEAR doesn't have a planner)."""
    result = topology_transplant(
        LINEAR, linear_members, pool,
        target_topology_name="hub-and-spoke",
    )
    assert result is not None
    assert result.topology.name == "hub-and-spoke"
    # All HUB slots populated.
    assert set(result.members.keys()) == {
        "planner", "reader", "proposer", "runner", "auditor",
    }
    # Where role matches, talent carried over.
    assert result.members["reader"]["id"] == "t-code-reader"
    assert result.members["proposer"]["id"] == "t-refactor-proposer"


def test_topology_transplant_returns_none_on_self_target(pool, linear_members):
    assert topology_transplant(
        LINEAR, linear_members, pool, target_topology_name="linear",
    ) is None


def test_topology_transplant_returns_none_on_unknown_target(
    pool, linear_members
):
    assert topology_transplant(
        LINEAR, linear_members, pool,
        target_topology_name="alien-shape",
    ) is None


# ---------------------------------------------------------------------------
# propose_mutants dispatcher
# ---------------------------------------------------------------------------


def test_propose_mutants_returns_requested_count(pool, hub_members):
    """Happy path: ask for 2 mutants, get 2 valid ones."""
    rng = random.Random(42)
    mutants = propose_mutants(
        HUB_AND_SPOKE, hub_members, pool, n=2, rng=rng,
    )
    assert len(mutants) == 2
    # Each mutant has a recognized op name.
    valid_ops = {
        "talent_swap", "slot_insert", "slot_drop",
        "edge_pattern_flip", "topology_transplant",
    }
    for m in mutants:
        assert m.mutation_op in valid_ops


def test_propose_mutants_deterministic_with_seed(pool, hub_members):
    """Same seed → same mutants. Tests can pin behavior."""
    a = propose_mutants(
        HUB_AND_SPOKE, hub_members, pool, n=3, rng=random.Random(7),
    )
    b = propose_mutants(
        HUB_AND_SPOKE, hub_members, pool, n=3, rng=random.Random(7),
    )
    assert len(a) == len(b)
    for ma, mb in zip(a, b, strict=True):
        assert ma.mutation_op == mb.mutation_op
        assert ma.op_params == mb.op_params


def test_propose_mutants_respects_max_attempts(pool, linear_members):
    """When the random walk repeatedly produces None (rare but
    possible), we return what we have rather than loop forever."""
    rng = random.Random(0)
    mutants = propose_mutants(
        LINEAR, linear_members, pool,
        n=100,
        rng=rng,
        max_attempts=5,  # only 5 tries
    )
    # Can't get 100 mutants in 5 tries.
    assert len(mutants) <= 5


def test_propose_mutants_yields_diverse_op_types(pool, hub_members):
    """Across many calls, the random walk should hit MOST of the
    operator types (not just one). Sanity check on dispatcher
    distribution."""
    rng = random.Random(123)
    all_ops = set()
    for _ in range(30):
        mutants = propose_mutants(
            HUB_AND_SPOKE, hub_members, pool, n=2, rng=rng,
        )
        for m in mutants:
            all_ops.add(m.mutation_op)
    # Expect at least 3 of the 5 operator types to fire across 60 mutants.
    assert len(all_ops) >= 3, (
        f"Dispatcher only fired {all_ops} — should sample more types"
    )


def test_propose_mutants_empty_pool_does_not_crash(linear_members):
    """Regression: slot_insert called sampler.choice(pool) unconditionally, so
    an empty pool (a legitimate cold-start / fully-filtered state) raised
    IndexError through the PUBLIC propose_mutants API — seed 1 hit it. The op
    must now return None (no admissible talent to insert) like talent_swap and
    slot_drop do, so the dispatcher re-rolls instead of crashing."""
    # Seed 1 previously raised "Cannot choose from an empty sequence".
    for seed in range(20):
        mutants = propose_mutants(
            LINEAR, linear_members, [], n=2, rng=random.Random(seed)
        )
        assert isinstance(mutants, list)  # no crash; may be empty or slot_drop-only
