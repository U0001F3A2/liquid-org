#!/usr/bin/env python3
"""SYNTHETIC, NO-SPEND end-to-end MECHANISM demo of the dead-end registry +
proposal-critic pipeline.

  ===================================================================
  SYNTHETIC (fake LLMCallers) -> MECHANISM-VALIDATION ONLY.
  This proves the WIRING closes the loop. It is NOT a lift result:
  the callers are stubs, the grades are scripted, so NOTHING here says
  the registry/critic HELP. It says the producer writes, the consumers
  read, and a re-proposed dead mutation is dropped — the plumbing fires.
  ===================================================================

What it drives (offline, zero API spend, real file DB):

  mutate a parent topology
    -> filter_proposals   (STAGE 1 registry drop + STAGE 2 critic)
    -> compose_and_run_with_topology  (fake LLM caller)
    -> record_outcome_for_graph       (producer: writes the dead-end)

run enough times that ONE mutant fails TWICE (composite below its perfect
parent), crosses ``min_dead_count=2``, gets registered, and is then DROPPED
by ``filter_proposals`` on the next round.

Each link is proven and printed:

  (a) PRODUCER       — after 2 failing runs of the SAME mutant signature,
                       ``load_dead_ends()`` returns it.
  (b) CONSUMER #1    — ``filter_proposals`` STAGE 1 now drops a re-proposed
       (proposal filter)  mutant carrying that signature.
  (c) CONSUMER #2    — ``_fetch_candidates`` excludes a persisted graph row
       (matcher)         whose ``raw_outcome.mutation_signature`` is dead.
  (d) CRITIC         — with a fake critic client returning veto/score,
                       STAGE 2 logs the veto (SOFT) + reorders by
                       predicted_effect; with HARD_VETO it DROPS the veto.
  (e) BONUS          — the synthetic corpus' per-task-class composite pool
       (noise band)      has MEASURABLE spread (stddev > 0), so import #1
                         would have data to measure a noise band from.
                         (We only SHOW the data exists; no gate is built.)

The file DB is left on disk (a tmp path printed at the end) as an
inspectable corpus seed.

Run:  uv run python scripts/synthetic_registry_critic_demo.py
"""

from __future__ import annotations

import os
import statistics
import tempfile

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
from liquid_org.feedback.recorder.persistence import _fetch_prior_axes
from liquid_org.orchestrator import _fetch_candidates, compose_and_run_with_topology
from liquid_org.orgs.seeds import LINEAR
from liquid_org.store.db import create_all, make_engine
from liquid_org.talents.seeds import seed_talents_into

# Deterministic injected clock so the demo's dead-end timestamps are stable.
_NOW = "2026-06-03T00:00:00+00:00"
_TASK = "refactor the auth module"
_TASK_CLASS = "code_refactor"
_SIG = {
    "embedding": "task",
    "tool_requirements": ["pytest"],
    "decision_depth": "one-shot",
    "output_modality": "code-patch",
}

# The mutation we will fail twice -> register as a dead-end. Swap the
# reader->proposer edge from handoff to broadcast.
_DEAD_SWAP = {
    "kind": "swap_edge_pattern",
    "src": "reader",
    "dst": "proposer",
    "pattern": "broadcast",
}
# A DIFFERENT, structurally-distinct mutation that stays live (never failed).
# Swap proposer->runner from handoff to debate.
_LIVE_SWAP = {
    "kind": "swap_edge_pattern",
    "src": "proposer",
    "dst": "runner",
    "pattern": "debate",
}


# ---------------------------------------------------------------------------
# Fake transports — NO network, NO claude -p.
# ---------------------------------------------------------------------------


def _stub_factory(member):
    """Fake LLMCaller factory: every member returns a canned string. This
    is the seam tests inject through (`llm_factory=`); zero API spend."""

    def caller(prompt: str, *, max_tokens: int = 2048, **kwargs) -> str:
        return f"output from {member['id']}"

    caller.model = "stub"
    return caller


def _fake_critic_client(*, veto_hash: str):
    """Fake critic LLMCaller. Returns strict critic JSON — VETO (negative
    predicted_effect) for the proposal whose mutant-topology hash matches
    ``veto_hash``; KEEP (positive predicted_effect) for everyone else.

    The critic prompt embeds ``_describe_proposal`` output, which includes
    the resulting edges, so we key the veto on the dead mutant's edge
    signature appearing in the prompt — deterministic, offline, no parse
    of model output beyond our own canned JSON."""
    veto_edges = _edge_fingerprint(apply_suggestion_to_topology(LINEAR, _DEAD_SWAP))

    def client(prompt: str, *, max_tokens: int = 600, temperature: float = 0.0) -> str:
        if veto_edges in prompt:
            return (
                '{"decision": "veto", "confidence": 0.9, '
                '"predicted_effect": -0.6, '
                '"reason": "broadcast on reader->proposer is a known loser"}'
            )
        return (
            '{"decision": "keep", "confidence": 0.7, '
            '"predicted_effect": 0.4, '
            '"reason": "local rewiring, worth composing"}'
        )

    client.model = "fake-critic"
    return client


def _edge_fingerprint(topo) -> str:
    """The reader->proposer edge as it renders inside the critic prompt
    (`_describe_proposal` emits ``src->dst(pattern)``)."""
    for e in topo.edges:
        if e.src == "reader" and e.dst == "proposer":
            return f"reader->proposer({e.pattern})"
    return "reader->proposer(handoff)"


# ---------------------------------------------------------------------------
# Grades. composite = mean(ruff, pytest, ast).
# ---------------------------------------------------------------------------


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


def _make_proposal(suggestion: dict) -> MutationResult:
    """Build a `MutationResult` for `filter_proposals` from a raw swap
    suggestion — exactly the shape the mutator emits (operator name +
    the applied mutant topology + op_params for the critic prompt)."""
    mutant = apply_suggestion_to_topology(LINEAR, suggestion)
    assert mutant is not None
    return MutationResult(
        topology=mutant,
        members={},  # filter_proposals never reads members
        mutation_op="swap_edge_pattern",
        op_params={
            "src": suggestion["src"],
            "dst": suggestion["dst"],
            "pattern": suggestion["pattern"],
        },
    )


def _meta_for(suggestion: dict) -> dict:
    """The mutation provenance the producer threads to the recorder —
    the EXACT keys `_compute_dead_end_signature` reads."""
    mutant = apply_suggestion_to_topology(LINEAR, suggestion)
    return {
        "mutation_op": "swap_edge_pattern",
        "parent_topology_hash": topology_structural_hash(LINEAR),
        "mutant_topology_hash": topology_structural_hash(mutant),
    }


def _raw_outcome(engine, gid):
    from liquid_org.orgs.schema import org_graphs

    with engine.connect() as conn:
        return conn.execute(
            sa.select(org_graphs.c.raw_outcome).where(org_graphs.c.id == gid)
        ).scalar_one()


def _seed_perfect_parent(engine) -> str:
    """A composite=1.0 LINEAR parent so a failing mutant is unambiguously
    below its parent (the recorder's failure-detection bar)."""
    gid, _, _ = compose_and_run_with_topology(
        _TASK, LINEAR, engine=engine, llm_factory=_stub_factory, signature=_SIG
    )
    record_outcome_for_graph(
        gid, _perfect(), task_class=_TASK_CLASS, engine=engine, now=None
    )
    return gid


def _run_mutant(engine, suggestion, parent_id, grade) -> str:
    """ONE drive of the loop's run+record half: compose the mutant on the
    fake caller, then record its graded outcome WITH mutation provenance
    (the dead-end producer)."""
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


def _expected_dead_sig(engine, gid) -> str:
    raw = _raw_outcome(engine, gid)
    meta = _meta_for(_DEAD_SWAP)
    return mutation_signature(
        operator="swap_edge_pattern",
        parent_topology_hash=meta["parent_topology_hash"],
        mutant_topology_hash=meta["mutant_topology_hash"],
        failing_axis=failing_axis(raw["axes"]),
    )


def main() -> None:
    # The whole pipeline is flag-gated. Turn the dead-end registry ON for
    # the demo; turn the SOFT critic ON (we toggle HARD per-section).
    os.environ[DEAD_END_REGISTRY_ENV] = "1"
    os.environ[PROPOSAL_CRITIC_ENV] = "1"
    os.environ.pop(PROPOSAL_CRITIC_HARD_VETO_ENV, None)

    db_path = os.path.join(
        tempfile.mkdtemp(prefix="synthetic_registry_critic_"), "corpus.db"
    )
    engine = make_engine(f"sqlite:///{db_path}")
    create_all(engine)
    seed_talents_into(engine)

    print("=" * 72)
    print("SYNTHETIC dead-end registry + proposal-critic E2E MECHANISM demo")
    print("  fake LLM callers, real file DB, ZERO API spend")
    print("  -> proves the WIRING fires; NOT a lift / 'does it help' result")
    print("=" * 72)
    print(f"file DB (inspectable corpus): {db_path}")
    print()

    # ---- drive the loop ------------------------------------------------
    parent_id = _seed_perfect_parent(engine)

    # FAIL the dead mutant TWICE (two independent runs -> dead_count=2).
    dead_gid_1 = _run_mutant(engine, _DEAD_SWAP, parent_id, _failing())
    dead_gid_2 = _run_mutant(engine, _DEAD_SWAP, parent_id, _failing())
    # Seed some live, varied corpus rows so the bonus pool has real spread.
    _run_mutant(engine, _LIVE_SWAP, parent_id, _perfect())
    _run_mutant(engine, _LIVE_SWAP, parent_id, _failing())

    dead_sig = _expected_dead_sig(engine, dead_gid_1)
    corpus_size = _count_graphs(engine)
    print(f"corpus size (graphs persisted): {corpus_size}")
    print(f"dead mutant ran + FAILED twice: {dead_gid_1[:8]}, {dead_gid_2[:8]}")
    print(f"dead-end signature:             {dead_sig}")
    print()

    # ---- (a) PRODUCER --------------------------------------------------
    confirmed = load_dead_ends(engine, _TASK_CLASS, min_dead_count=2)
    a_ok = dead_sig in confirmed
    print("(a) PRODUCER  load_dead_ends() returns the twice-failed signature")
    print(f"    confirmed dead-ends (min_dead_count=2): {sorted(confirmed)}")
    print(f"    -> {'PASS' if a_ok else 'FAIL'}: signature is registered")
    print()

    # ---- (b) CONSUMER: proposal filter (STAGE 1) -----------------------
    # Re-propose BOTH the dead mutant and the live one. Stage 1 must drop
    # the dead one and keep the live one.
    dead_prop = _make_proposal(_DEAD_SWAP)
    live_prop = _make_proposal(_LIVE_SWAP)
    # Stage-2 critic OFF for the pure stage-1 check (no client).
    res1 = filter_proposals(
        [dead_prop, live_prop],
        engine=engine,
        task_class=_TASK_CLASS,
        parent_topology=LINEAR,
    )
    survivor_hashes = {topology_structural_hash(p.topology) for p in res1.survivors}
    dead_hash = topology_structural_hash(dead_prop.topology)
    live_hash = topology_structural_hash(live_prop.topology)
    b_ok = dead_hash not in survivor_hashes and live_hash in survivor_hashes
    dropped = [d for d in res1.log if d.reason == "dead_end"]
    print("(b) CONSUMER  filter_proposals STAGE 1 drops the re-proposed dead mutant")
    print(f"    proposed: dead({dead_hash}) + live({live_hash})")
    print(f"    survivors: {sorted(survivor_hashes)}")
    print(f"    dropped (reason=dead_end): {[d.mutant_topology_hash for d in dropped]}")
    print(f"    -> {'PASS' if b_ok else 'FAIL'}: dead dropped, live kept")
    print()

    # ---- (c) CONSUMER: matcher (_fetch_candidates) ---------------------
    # The two dead-mutant graph rows carry the dead signature in
    # raw_outcome. _fetch_candidates must exclude them.
    cands = _fetch_candidates(engine, None)
    cand_ids = {c.graph_id for c in cands}
    c_ok = dead_gid_1 not in cand_ids and dead_gid_2 not in cand_ids
    print("(c) CONSUMER  _fetch_candidates excludes graph rows with the dead signature")
    print(f"    candidate graph ids: {sorted(i[:8] for i in cand_ids)}")
    print(f"    dead rows present?   {dead_gid_1 in cand_ids or dead_gid_2 in cand_ids}")
    print(f"    -> {'PASS' if c_ok else 'FAIL'}: dead-signature rows excluded")
    print()

    # ---- (d) CRITIC: stage 2 SOFT veto-log + reorder, then HARD drop ---
    critic = _fake_critic_client(veto_hash=dead_hash)
    # Use two LIVE proposals so stage 1 keeps both; the critic vetoes the
    # one whose edges match the dead swap and keeps the other. Re-propose
    # the dead one too, but on a CLEAN registry view we focus on critic
    # behavior: build proposals that BOTH survive stage 1 so stage 2 is
    # exercised. Easiest: feed [live_prop, dead_prop] with stage 1 ON —
    # dead_prop is dropped by stage 1, so to isolate the critic we feed a
    # fresh engine where nothing is registered.
    critic_engine = make_engine("sqlite:///:memory:")
    create_all(critic_engine)
    seed_talents_into(critic_engine)
    # SOFT: nothing dropped, vetoed proposal logged + reordered last.
    os.environ.pop(PROPOSAL_CRITIC_HARD_VETO_ENV, None)
    soft = filter_proposals(
        [dead_prop, live_prop],  # critic vetoes dead, keeps live
        engine=critic_engine,
        task_class=_TASK_CLASS,
        parent_topology=LINEAR,
        critic_client=critic,
        task=_TASK,
    )
    soft_vetoes = [
        d for d in soft.log if d.critique is not None and d.critique.is_veto
    ]
    soft_order = [topology_structural_hash(p.topology) for p in soft.survivors]
    # SOFT keeps BOTH; the kept (positive effect) proposal sorts first.
    soft_ok = (
        len(soft.survivors) == 2
        and len(soft_vetoes) == 1
        and soft_order[0] == live_hash  # higher predicted_effect first
    )
    print("(d) CRITIC    STAGE 2 SOFT: veto LOGGED, nothing dropped, reordered")
    print(f"    survivors (count): {len(soft.survivors)} (SOFT cannot drop)")
    print(f"    veto logged on:    {[d.mutant_topology_hash for d in soft_vetoes]}")
    print(
        "    survivor order by predicted_effect: "
        f"{[h[:8] for h in soft_order]} (live first: {soft_order[0] == live_hash})"
    )

    # HARD: same inputs, but the vetoed proposal is DROPPED.
    os.environ[PROPOSAL_CRITIC_HARD_VETO_ENV] = "1"
    hard = filter_proposals(
        [dead_prop, live_prop],
        engine=critic_engine,
        task_class=_TASK_CLASS,
        parent_topology=LINEAR,
        critic_client=critic,
        task=_TASK,
    )
    hard_hashes = {topology_structural_hash(p.topology) for p in hard.survivors}
    hard_dropped = [d for d in hard.log if d.reason == "critic_veto"]
    hard_ok = dead_hash not in hard_hashes and live_hash in hard_hashes
    os.environ.pop(PROPOSAL_CRITIC_HARD_VETO_ENV, None)
    print("    STAGE 2 HARD (LIQUID_PROPOSAL_CRITIC_HARD_VETO): vetoed proposal DROPPED")
    print(f"    survivors: {sorted(hard_hashes)}")
    print(f"    dropped (reason=critic_veto): {[d.mutant_topology_hash for d in hard_dropped]}")
    print(f"    -> {'PASS' if (soft_ok and hard_ok) else 'FAIL'}: SOFT logs+reorders, HARD drops")
    print()

    # ---- (e) BONUS: the noise-band data is MEASURABLE ------------------
    # Feed the synthetic corpus to the SAME per-task-class pool the
    # recorder/matcher z-score against. If the composite pool has spread,
    # import #1 would have data to measure a noise band from.
    prior = _fetch_prior_axes(engine, _TASK_CLASS, exclude_graph_id=None)
    composites = prior.get("composite", [])
    e_ok = len(composites) >= 2 and (
        statistics.pstdev(composites) > 0.0 if len(composites) >= 2 else False
    )
    stddev = statistics.pstdev(composites) if len(composites) >= 2 else float("nan")
    print("(e) BONUS     per-task-class composite pool has MEASURABLE spread")
    print(f"    composite samples (n={len(composites)}): {[round(c, 3) for c in composites]}")
    print(f"    stddev: {stddev:.6f}  (mean={statistics.fmean(composites):.4f})"
          if composites else "    stddev: n/a (empty pool)")
    print(f"    -> {'PASS' if e_ok else 'FAIL'}: a noise band IS measurable from this corpus")
    print("       (data-exists demo only — NO band gate is built here)")
    print()

    # ---- report --------------------------------------------------------
    all_ok = a_ok and b_ok and c_ok and soft_ok and hard_ok and e_ok
    print("=" * 72)
    print("RESULT (mechanism links):")
    print(f"  (a) producer registered dead-end:        {'PASS' if a_ok else 'FAIL'}")
    print(f"  (b) proposal filter dropped re-proposal: {'PASS' if b_ok else 'FAIL'}")
    print(f"  (c) matcher excluded dead-sig rows:      {'PASS' if c_ok else 'FAIL'}")
    print(f"  (d) critic SOFT log+reorder / HARD drop: {'PASS' if (soft_ok and hard_ok) else 'FAIL'}")
    print(f"  (e) bonus noise-band data measurable:    {'PASS' if e_ok else 'FAIL'}")
    print(f"  ALL LINKS FIRE: {'YES' if all_ok else 'NO'}")
    print("  NOTE: SYNTHETIC fake callers -> mechanism validation only, "
          "not a lift result.")
    print(f"  corpus left at: {db_path}")
    print("=" * 72)

    if not all_ok:
        raise SystemExit(1)


def _count_graphs(engine) -> int:
    from liquid_org.orgs.schema import org_graphs

    with engine.connect() as conn:
        return conn.execute(
            sa.select(sa.func.count()).select_from(org_graphs)
        ).scalar_one()


if __name__ == "__main__":
    main()
