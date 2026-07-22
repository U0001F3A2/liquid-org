"""Deterministic, offline test for the dead-end produce->prune DRIVER.

Drives `scripts/dead_end_evolve_loop.py` (fake transport, scripted grader,
in-memory DB, registry flag ON) for >=2 cycles and proves the loop closes:

  PRODUCE — after the dead mutant FAILS twice, its `mutation_signature` is
            in `load_dead_ends(engine, task_class, min_dead_count=2)`.
  PRUNE   — on the next cycle `filter_proposals` DROPS that re-proposed
            dead mutant (reason="dead_end") while KEEPING the live one.

Mirrors the API usage in `scripts/synthetic_registry_critic_demo.py`,
`tests/test_dead_end_registry.py`, and `tests/test_registry_critic_e2e.py`.

SYNTHETIC: fake callers + scripted grades => MECHANISM validation only, not
a lift result. The env flag is set via `monkeypatch.setenv` so it
auto-restores after each test (no global-state leak into the rest of the
suite).
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

from liquid_org.composition.proposal_filter import filter_proposals
from liquid_org.composition.topology_apply import apply_suggestion_to_topology
from liquid_org.feedback.dead_end_registry import (
    DEAD_END_REGISTRY_ENV,
    failing_axis,
    load_dead_ends,
    mutation_signature,
    topology_structural_hash,
)
from liquid_org.orgs.seeds import LINEAR
from liquid_org.store.db import create_all, make_engine
from liquid_org.talents.seeds import seed_talents_into


# ---------------------------------------------------------------------------
# Import the driver from scripts/ (not a package) by file path.
# ---------------------------------------------------------------------------


def _load_driver():
    path = Path(__file__).resolve().parents[1] / "scripts" / "dead_end_evolve_loop.py"
    spec = importlib.util.spec_from_file_location("dead_end_evolve_loop", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    # Register before exec so the module's `@dataclass` can resolve its own
    # __module__ via sys.modules (dataclasses._is_type looks it up there).
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


driver = _load_driver()


def _seeded_engine():
    e = make_engine("sqlite:///:memory:")
    create_all(e)
    seed_talents_into(e)
    return e


def _expected_dead_signature() -> str:
    """The signature the failing dead swap registers: a ruff-axis failure
    (the scripted `_failing()` grade fails ruff, so `composite` drops and
    `failing_axis` resolves to ruff) on (swap_edge_pattern, LINEAR ->
    dead-mutant)."""
    meta = driver._meta_for(driver._DEAD_SWAP)
    # The scripted failing grade is ruff_ok=False -> the recorder's axes
    # have ruff lowest -> failing_axis == "ruff". Compute it from the same
    # axis payload the recorder would see (composite < 1.0, ruff 0.0).
    axes = {"composite": 0.667, "ruff": 0.0, "pytest": 1.0, "ast": 1.0}
    return mutation_signature(
        operator="swap_edge_pattern",
        parent_topology_hash=meta["parent_topology_hash"],
        mutant_topology_hash=meta["mutant_topology_hash"],
        failing_axis=failing_axis(axes),
    )


# ---------------------------------------------------------------------------
# PRODUCE — two cycles fail the dead mutant; it crosses min_dead_count=2.
# ---------------------------------------------------------------------------


def test_loop_produces_dead_end_after_two_failing_cycles(monkeypatch):
    monkeypatch.setenv(DEAD_END_REGISTRY_ENV, "1")
    engine = _seeded_engine()

    # Drive 2 cycles via the driver's core (fake transport, scripted grader).
    reports = driver.run_loop(engine, cycles=2, transport="fake")

    # The dead swap failed once per cycle -> dead_count reaches 2 -> it is a
    # CONFIRMED dead-end at the default min_dead_count=2 bar.
    confirmed = load_dead_ends(engine, driver._TASK_CLASS, min_dead_count=2)
    dead_sig = _expected_dead_signature()
    assert dead_sig in confirmed, (
        f"dead signature {dead_sig} not registered after 2 failing cycles; "
        f"confirmed={sorted(confirmed)}"
    )

    # The registry grew to exactly the one dead-end (the live swap passes
    # every cycle, so it is never registered).
    assert reports[-1].dead_set_size_after == 1
    assert len(confirmed) == 1


def test_one_cycle_below_threshold_not_yet_confirmed(monkeypatch):
    """Control: a SINGLE failing cycle is below min_dead_count=2 -> the dead
    signature is NOT yet confirmed (the bar is real, not a one-fluke ban)."""
    monkeypatch.setenv(DEAD_END_REGISTRY_ENV, "1")
    engine = _seeded_engine()

    reports = driver.run_loop(engine, cycles=1, transport="fake")

    confirmed = load_dead_ends(engine, driver._TASK_CLASS, min_dead_count=2)
    assert confirmed == set()
    assert reports[-1].dead_set_size_after == 0
    # ... but the row DOES exist at the count=1 bar (one sighting recorded).
    assert _expected_dead_signature() in load_dead_ends(
        engine, driver._TASK_CLASS, min_dead_count=1
    )


# ---------------------------------------------------------------------------
# PRUNE — once confirmed, the re-proposed dead mutant is dropped; live kept.
# ---------------------------------------------------------------------------


def test_loop_prunes_reproposed_dead_end_keeps_live(monkeypatch):
    monkeypatch.setenv(DEAD_END_REGISTRY_ENV, "1")
    engine = _seeded_engine()

    # Produce: run 2 cycles so the dead mutant is confirmed dead.
    driver.run_loop(engine, cycles=2, transport="fake")

    # Now re-propose BOTH the dead and the live mutation (exactly what the
    # next cycle's GENERATE step yields) and route them through the same
    # consumer the driver uses. Stage-1 must DROP the dead, KEEP the live.
    dead = driver._make_proposal(driver._DEAD_SWAP)
    live = driver._make_proposal(driver._LIVE_SWAP)
    result = filter_proposals(
        [dead, live],
        engine=engine,
        task_class=driver._TASK_CLASS,
        parent_topology=LINEAR,
    )

    survivor_hashes = {topology_structural_hash(p.topology) for p in result.survivors}
    dead_hash = topology_structural_hash(dead.topology)
    live_hash = topology_structural_hash(live.topology)

    # PRUNE: dead dropped (reason=dead_end), live survives.
    assert dead_hash not in survivor_hashes, "re-proposed dead mutant was NOT pruned"
    assert live_hash in survivor_hashes, "the live mutant was wrongly pruned"
    dropped = [d for d in result.log if d.reason == "dead_end"]
    assert [d.mutant_topology_hash for d in dropped] == [dead_hash]


def test_third_cycle_prunes_the_dead_mutant_in_the_loop(monkeypatch):
    """End-to-end through the driver's own cycle: by cycle 3 the dead mutant
    has been confirmed (failed in cycles 1+2) and the loop's PRUNE step drops
    it — `run_cycle` reports it as pruned-as-dead and does NOT re-apply it."""
    monkeypatch.setenv(DEAD_END_REGISTRY_ENV, "1")
    engine = _seeded_engine()

    reports = driver.run_loop(engine, cycles=3, transport="fake")

    dead_hash = topology_structural_hash(
        apply_suggestion_to_topology(LINEAR, driver._DEAD_SWAP)
    )
    live_hash = topology_structural_hash(
        apply_suggestion_to_topology(LINEAR, driver._LIVE_SWAP)
    )

    # Cycles 1 & 2: nothing pruned yet (registry still building / just hit 2
    # at the END of cycle 2). Cycle 3: the dead mutant is pruned BEFORE the
    # producer runs, so it is not applied again; the live mutant still is.
    c3 = reports[2]
    assert dead_hash in c3.pruned_dead, "cycle 3 did not prune the confirmed dead-end"
    assert dead_hash not in c3.applied, "cycle 3 wrongly re-applied the dead mutant"
    assert live_hash in c3.applied, "cycle 3 dropped the live mutant"

    # Cycle 1 prunes nothing (empty registry) — the dead-end is born here.
    assert reports[0].pruned_dead == []


# ---------------------------------------------------------------------------
# Flag-gate hygiene — the loop is inert without the registry flag.
# ---------------------------------------------------------------------------


def test_loop_records_nothing_when_flag_off(monkeypatch):
    """With the registry flag OFF the producer threads no provenance and the
    consumer is the identity function -> no dead-end is ever recorded, even
    after the dead mutant 'fails' every cycle. (The driver's `main` sets the
    flag ON; this asserts the underlying loop honors the gate.)"""
    monkeypatch.delenv(DEAD_END_REGISTRY_ENV, raising=False)
    engine = _seeded_engine()

    driver.run_loop(engine, cycles=2, transport="fake")

    assert load_dead_ends(engine, driver._TASK_CLASS, min_dead_count=1) == set()
