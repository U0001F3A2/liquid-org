"""v1.5 AutoScientists imports #2 + #3 — NO-SPEND END-TO-END MECHANISM test.

This is the consumer-side bookend to `test_dead_end_producer.py`: that
file proves the PRODUCER is wired (a FAILED mutant writes a dead-end row);
THIS file drives the full closed loop on a SYNTHETIC corpus (fake LLM
callers, real DB, zero API spend) and proves every CONSUMER fires:

  mutate parent -> filter_proposals (registry + critic)
    -> compose_and_run_with_topology (fake caller)
    -> record_outcome_for_graph (producer)
  ... repeated until a mutant FAILS TWICE, crosses min_dead_count=2, is
  registered, and is then DROPPED on the next round.

Asserted deterministically:

  (a) PRODUCER          — after 2 failing runs of the SAME mutant
                          signature, `load_dead_ends()` returns it (and
                          NOT after only one — the min_dead_count=2 bar).
  (b) CONSUMER #1       — `filter_proposals` STAGE 1 drops a re-proposed
       (proposal filter)  mutant with that signature; a structurally-
                          different live mutant survives.
  (c) CONSUMER #2       — `_fetch_candidates` excludes a persisted graph
       (matcher)          row carrying the dead `mutation_signature`.
  (d) CRITIC            — with a fake critic client, STAGE 2 SOFT logs the
                          veto + reorders by predicted_effect (drops
                          NOTHING); STAGE 2 HARD drops the vetoed proposal.

SYNTHETIC: fake callers + scripted grades => MECHANISM validation only,
NOT a lift result. We prove the wiring closes the loop, not that it helps.

Mirrors `test_dead_end_producer.py`'s stub seam (`_stub_factory` via the
`llm_factory=` arg) + injected ISO `now` for deterministic timestamps.
"""

from __future__ import annotations

import sqlalchemy as sa

from liquid_org.composition.mutator import MutationResult
from liquid_org.composition.proposal_filter import (
    PROPOSAL_CRITIC_ENV,
    PROPOSAL_CRITIC_HARD_VETO_ENV,
    filter_proposals,
)
from liquid_org.composition.topology_apply import apply_suggestion_to_topology
from liquid_org.eval.grader import GraderResult
from liquid_org.feedback.dead_end_registry import (
    DEAD_END_REGISTRY_ENV,
    failing_axis,
    load_dead_ends,
    mutation_signature,
    topology_structural_hash,
)
from liquid_org.feedback.recorder import record_outcome_for_graph
from liquid_org.orchestrator import _fetch_candidates, compose_and_run_with_topology
from liquid_org.orgs.schema import org_graphs
from liquid_org.orgs.seeds import LINEAR
from liquid_org.store.db import create_all, make_engine
from liquid_org.talents.seeds import seed_talents_into

_NOW = "2026-06-03T00:00:00+00:00"
_TASK = "refactor the auth module"
_TASK_CLASS = "code_refactor"
_SIG = {
    "embedding": "task",
    "tool_requirements": ["pytest"],
    "decision_depth": "one-shot",
    "output_modality": "code-patch",
}

# Two structurally-distinct edge-pattern swaps on LINEAR. _DEAD is failed
# twice and registered; _LIVE never fails and must survive every filter.
_DEAD_SWAP = {
    "kind": "swap_edge_pattern",
    "src": "reader",
    "dst": "proposer",
    "pattern": "broadcast",
}
_LIVE_SWAP = {
    "kind": "swap_edge_pattern",
    "src": "proposer",
    "dst": "runner",
    "pattern": "debate",
}


# ---------------------------------------------------------------------------
# Fixtures / fakes — no network, no claude -p.
# ---------------------------------------------------------------------------


def _seeded_engine():
    e = make_engine("sqlite:///:memory:")
    create_all(e)
    seed_talents_into(e)
    return e


def _stub_factory(member):
    def caller(prompt: str, *, max_tokens: int = 2048, **kwargs) -> str:
        return f"output from {member['id']}"

    caller.model = "stub"
    return caller


def _grade(*, ruff_ok: bool, pytest_ok: bool) -> GraderResult:
    return GraderResult(
        ruff_ok=ruff_ok,
        pytest_ok=pytest_ok,
        ast_validation={
            "f.py": {
                "g": {
                    "function_preserved": True,
                    "signature_match": True,
                    "node_count_delta": 0,
                }
            }
        },
        raw={"ruff": "", "pytest": ""},
    )


def _perfect() -> GraderResult:
    return _grade(ruff_ok=True, pytest_ok=True)  # composite 1.0


def _failing() -> GraderResult:
    return _grade(ruff_ok=False, pytest_ok=True)  # composite 0.667 < parent


def _meta_for(suggestion: dict) -> dict:
    mutant = apply_suggestion_to_topology(LINEAR, suggestion)
    return {
        "mutation_op": "swap_edge_pattern",
        "parent_topology_hash": topology_structural_hash(LINEAR),
        "mutant_topology_hash": topology_structural_hash(mutant),
    }


def _make_proposal(suggestion: dict) -> MutationResult:
    """Mutator-shaped proposal for `filter_proposals` (it reads only
    `topology`, `mutation_op`, and `op_params`)."""
    mutant = apply_suggestion_to_topology(LINEAR, suggestion)
    assert mutant is not None
    return MutationResult(
        topology=mutant,
        members={},
        mutation_op="swap_edge_pattern",
        op_params={
            "src": suggestion["src"],
            "dst": suggestion["dst"],
            "pattern": suggestion["pattern"],
        },
    )


def _edge_pattern(topo, src, dst) -> str:
    for e in topo.edges:
        if e.src == src and e.dst == dst:
            return e.pattern
    raise AssertionError(f"no {src}->{dst} edge")


def _veto_critic():
    """Fake critic LLMCaller: VETO (negative predicted_effect) the proposal
    whose reader->proposer edge is `broadcast` (the dead swap); KEEP
    (positive effect) everyone else. Strict critic JSON, fully offline."""
    veto_token = (
        f"reader->proposer({_edge_pattern(apply_suggestion_to_topology(LINEAR, _DEAD_SWAP), 'reader', 'proposer')})"
    )

    def client(prompt: str, *, max_tokens: int = 600, temperature: float = 0.0) -> str:
        if veto_token in prompt:
            return (
                '{"decision": "veto", "confidence": 0.9, '
                '"predicted_effect": -0.6, "reason": "known loser"}'
            )
        return (
            '{"decision": "keep", "confidence": 0.7, '
            '"predicted_effect": 0.4, "reason": "worth composing"}'
        )

    client.model = "fake-critic"
    return client


def _seed_perfect_parent(engine) -> str:
    gid, _, _ = compose_and_run_with_topology(
        _TASK, LINEAR, engine=engine, llm_factory=_stub_factory, signature=_SIG
    )
    record_outcome_for_graph(
        gid, _perfect(), task_class=_TASK_CLASS, engine=engine, now=None
    )
    return gid


def _run_mutant(engine, suggestion, parent_id, grade) -> str:
    mutant = apply_suggestion_to_topology(LINEAR, suggestion)
    gid, _, _ = compose_and_run_with_topology(
        _TASK,
        mutant,
        engine=engine,
        llm_factory=_stub_factory,
        signature=_SIG,
        parent_graph_id=parent_id,
        force_general=True,
        mutation_metadata=_meta_for(suggestion),
        grader_result=grade,
        task_class=_TASK_CLASS,
        now=_NOW,
    )
    return gid


def _raw_outcome(engine, gid):
    with engine.connect() as conn:
        return conn.execute(
            sa.select(org_graphs.c.raw_outcome).where(org_graphs.c.id == gid)
        ).scalar_one()


def _dead_sig(engine, gid) -> str:
    raw = _raw_outcome(engine, gid)
    meta = _meta_for(_DEAD_SWAP)
    return mutation_signature(
        operator="swap_edge_pattern",
        parent_topology_hash=meta["parent_topology_hash"],
        mutant_topology_hash=meta["mutant_topology_hash"],
        failing_axis=failing_axis(raw["axes"]),
    )


# ---------------------------------------------------------------------------
# (a) PRODUCER — two failures register the signature; one does NOT.
# ---------------------------------------------------------------------------


def test_a_producer_registers_after_two_failures(monkeypatch):
    monkeypatch.setenv(DEAD_END_REGISTRY_ENV, "1")
    engine = _seeded_engine()
    parent_id = _seed_perfect_parent(engine)

    g1 = _run_mutant(engine, _DEAD_SWAP, parent_id, _failing())
    sig = _dead_sig(engine, g1)

    # ONE failure: below the min_dead_count=2 bar -> NOT yet confirmed.
    assert load_dead_ends(engine, _TASK_CLASS, min_dead_count=2) == set()
    # ... but visible at the count=1 bar (the row exists with dead_count=1).
    assert sig in load_dead_ends(engine, _TASK_CLASS, min_dead_count=1)

    # SECOND independent failure of the SAME signature crosses the bar.
    _run_mutant(engine, _DEAD_SWAP, parent_id, _failing())
    confirmed = load_dead_ends(engine, _TASK_CLASS, min_dead_count=2)
    assert sig in confirmed


# ---------------------------------------------------------------------------
# (b) CONSUMER (proposal filter, STAGE 1) — re-proposed dead mutant dropped.
# ---------------------------------------------------------------------------


def test_b_proposal_filter_drops_reproposed_dead_end(monkeypatch):
    monkeypatch.setenv(DEAD_END_REGISTRY_ENV, "1")
    # Stage 2 OFF — pure stage-1 check.
    monkeypatch.delenv(PROPOSAL_CRITIC_ENV, raising=False)
    monkeypatch.delenv(PROPOSAL_CRITIC_HARD_VETO_ENV, raising=False)

    engine = _seeded_engine()
    parent_id = _seed_perfect_parent(engine)
    _run_mutant(engine, _DEAD_SWAP, parent_id, _failing())
    _run_mutant(engine, _DEAD_SWAP, parent_id, _failing())

    dead = _make_proposal(_DEAD_SWAP)
    live = _make_proposal(_LIVE_SWAP)
    res = filter_proposals(
        [dead, live],
        engine=engine,
        task_class=_TASK_CLASS,
        parent_topology=LINEAR,
    )

    survivor_hashes = {topology_structural_hash(p.topology) for p in res.survivors}
    dead_hash = topology_structural_hash(dead.topology)
    live_hash = topology_structural_hash(live.topology)

    # Dead mutant dropped (reason=dead_end); live mutant survives.
    assert dead_hash not in survivor_hashes
    assert live_hash in survivor_hashes
    dropped = [d for d in res.log if d.reason == "dead_end"]
    assert [d.mutant_topology_hash for d in dropped] == [dead_hash]


def test_b_proposal_filter_keeps_when_not_yet_confirmed(monkeypatch):
    """Control: ONE failure is below min_dead_count -> the proposal is NOT
    dropped (the bar is real, not a single-fluke ban)."""
    monkeypatch.setenv(DEAD_END_REGISTRY_ENV, "1")
    monkeypatch.delenv(PROPOSAL_CRITIC_ENV, raising=False)
    engine = _seeded_engine()
    parent_id = _seed_perfect_parent(engine)
    _run_mutant(engine, _DEAD_SWAP, parent_id, _failing())  # only ONCE

    dead = _make_proposal(_DEAD_SWAP)
    res = filter_proposals(
        [dead], engine=engine, task_class=_TASK_CLASS, parent_topology=LINEAR
    )
    assert topology_structural_hash(dead.topology) in {
        topology_structural_hash(p.topology) for p in res.survivors
    }


# ---------------------------------------------------------------------------
# (c) CONSUMER (matcher) — _fetch_candidates excludes the dead-signature row.
# ---------------------------------------------------------------------------


def test_c_fetch_candidates_excludes_dead_signature_row(monkeypatch):
    monkeypatch.setenv(DEAD_END_REGISTRY_ENV, "1")
    engine = _seeded_engine()
    parent_id = _seed_perfect_parent(engine)

    d1 = _run_mutant(engine, _DEAD_SWAP, parent_id, _failing())
    d2 = _run_mutant(engine, _DEAD_SWAP, parent_id, _failing())

    cand_ids = {c.graph_id for c in _fetch_candidates(engine, None)}
    # Both dead-mutant rows carry the confirmed-dead signature -> excluded.
    assert d1 not in cand_ids
    assert d2 not in cand_ids
    # The perfect parent (no dead signature) is still a candidate.
    assert parent_id in cand_ids


def test_c_registry_gate_isolates_from_quality_gate(monkeypatch):
    """Control that isolates the REGISTRY gate from the v0.5 quality gate.

    A FAILED mutant (composite 0.667) is dropped by the quality gate too,
    so it cannot distinguish "registry excluded it" from "quality gate
    excluded it." Instead we run a PERFECT mutant (composite 1.0 — passes
    the quality gate) of the SAME structure as a registered dead-end: a
    passing mutant still carries a `mutation_signature` (attributed to the
    ruff axis on the all-1.0 tie), which collides with the dead-end the
    failing runs registered. So:

      - flag ON  -> the perfect mutant row IS excluded *by the registry*
                    (it cleared the quality gate, so only the dead-end
                    predicate can be dropping it).
      - flag OFF -> the registry predicate is a no-op, so the same perfect
                    mutant row IS a candidate again.
    """
    monkeypatch.setenv(DEAD_END_REGISTRY_ENV, "1")
    engine = _seeded_engine()
    parent_id = _seed_perfect_parent(engine)
    # Register the dead-end: two failing runs of the dead swap.
    _run_mutant(engine, _DEAD_SWAP, parent_id, _failing())
    _run_mutant(engine, _DEAD_SWAP, parent_id, _failing())
    # A PERFECT mutant of the SAME structure -> passes quality gate AND
    # carries the (colliding) dead signature.
    perfect_gid = _run_mutant(engine, _DEAD_SWAP, parent_id, _perfect())

    # Flag ON: the perfect mutant cleared the quality gate, so its absence
    # from the candidate pool is attributable ONLY to the registry gate.
    on_ids = {c.graph_id for c in _fetch_candidates(engine, None)}
    assert perfect_gid not in on_ids

    # Flag OFF: the registry predicate is a no-op -> the same perfect mutant
    # is a candidate again (it still passes the quality gate).
    monkeypatch.delenv(DEAD_END_REGISTRY_ENV, raising=False)
    off_ids = {c.graph_id for c in _fetch_candidates(engine, None)}
    assert perfect_gid in off_ids


# ---------------------------------------------------------------------------
# (d) CRITIC — STAGE 2 SOFT logs+reorders; HARD drops the vetoed proposal.
# ---------------------------------------------------------------------------


def test_d_critic_soft_logs_veto_and_reorders(monkeypatch):
    monkeypatch.setenv(DEAD_END_REGISTRY_ENV, "1")
    monkeypatch.setenv(PROPOSAL_CRITIC_ENV, "1")
    monkeypatch.delenv(PROPOSAL_CRITIC_HARD_VETO_ENV, raising=False)
    # Clean engine: stage 1 registers NOTHING, so both proposals reach
    # stage 2 and the critic is the only thing acting.
    engine = _seeded_engine()

    dead = _make_proposal(_DEAD_SWAP)  # critic VETOES (effect -0.6)
    live = _make_proposal(_LIVE_SWAP)  # critic KEEPS  (effect +0.4)
    res = filter_proposals(
        [dead, live],
        engine=engine,
        task_class=_TASK_CLASS,
        parent_topology=LINEAR,
        critic_client=_veto_critic(),
        task=_TASK,
    )

    dead_hash = topology_structural_hash(dead.topology)
    live_hash = topology_structural_hash(live.topology)

    # SOFT drops NOTHING — both survive.
    assert len(res.survivors) == 2
    # The veto is LOGGED (a critique with is_veto on the dead proposal).
    vetoes = [d for d in res.log if d.critique is not None and d.critique.is_veto]
    assert [d.mutant_topology_hash for d in vetoes] == [dead_hash]
    # Reordered by predicted_effect DESC: the kept (+0.4) live proposal
    # sorts BEFORE the vetoed (-0.6) dead one.
    order = [topology_structural_hash(p.topology) for p in res.survivors]
    assert order == [live_hash, dead_hash]


def test_d_critic_hard_drops_veto(monkeypatch):
    monkeypatch.setenv(DEAD_END_REGISTRY_ENV, "1")
    monkeypatch.setenv(PROPOSAL_CRITIC_ENV, "1")
    monkeypatch.setenv(PROPOSAL_CRITIC_HARD_VETO_ENV, "1")
    engine = _seeded_engine()

    dead = _make_proposal(_DEAD_SWAP)
    live = _make_proposal(_LIVE_SWAP)
    res = filter_proposals(
        [dead, live],
        engine=engine,
        task_class=_TASK_CLASS,
        parent_topology=LINEAR,
        critic_client=_veto_critic(),
        task=_TASK,
    )

    survivor_hashes = {topology_structural_hash(p.topology) for p in res.survivors}
    dead_hash = topology_structural_hash(dead.topology)
    live_hash = topology_structural_hash(live.topology)

    # HARD DROPS the vetoed proposal; the kept one survives.
    assert dead_hash not in survivor_hashes
    assert live_hash in survivor_hashes
    dropped = [d for d in res.log if d.reason == "critic_veto"]
    assert [d.mutant_topology_hash for d in dropped] == [dead_hash]


def test_d_critic_fail_open_keeps_all_on_client_error(monkeypatch):
    """Anti-starvation: a critic that RAISES (outage) must FAIL OPEN — HARD
    mode degrades to keep-all, never drop-all."""
    monkeypatch.setenv(DEAD_END_REGISTRY_ENV, "1")
    monkeypatch.setenv(PROPOSAL_CRITIC_ENV, "1")
    monkeypatch.setenv(PROPOSAL_CRITIC_HARD_VETO_ENV, "1")
    engine = _seeded_engine()

    def boom(prompt, **kwargs):
        raise RuntimeError("critic outage")

    boom.model = "boom"

    dead = _make_proposal(_DEAD_SWAP)
    live = _make_proposal(_LIVE_SWAP)
    res = filter_proposals(
        [dead, live],
        engine=engine,
        task_class=_TASK_CLASS,
        parent_topology=LINEAR,
        critic_client=boom,
        task=_TASK,
    )
    # Both survive — the critic's exception failed open.
    assert len(res.survivors) == 2
