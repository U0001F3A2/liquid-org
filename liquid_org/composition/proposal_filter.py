"""AutoScientists import #2+#3 — the proposal-layer filter SHIM.

A single chokepoint the mutator / inventor / reflector route their
proposals through BEFORE the orchestrator composes + evaluates them. Two
stages:

  STAGE 1 (import #2) — DEAD-END drop. When ``LIQUID_DEAD_END_REGISTRY``
  is set, a proposal whose mutation is a KNOWN dead-end (its
  (operator, parent-structure, mutant-structure) was recorded failing on
  some axis at least ``min_dead_count`` times) is dropped. The same
  losing edit is therefore never re-proposed, re-composed, re-evaluated,
  and re-failed every cycle.

  STAGE 2 (import #3) — CRITIC pre-screen. When ``LIQUID_PROPOSAL_CRITIC``
  is set AND a ``critic_client`` is provided, each survivor of stage 1 is
  run through `critique_proposal` (a cheap a-priori LLM pass) BEFORE the
  budget is spent composing it. Two modes:

    SOFT (default — ``LIQUID_PROPOSAL_CRITIC`` only): the critique is an
    ORDERING signal. Survivors are sorted by `predicted_effect` desc
    (better-looking proposals composed first) and vetoes are LOGGED, but
    NOTHING is dropped. A SOFT pass cannot reduce the survivor set — it
    only reorders it — so it cannot starve the pipeline.

    HARD (``LIQUID_PROPOSAL_CRITIC_HARD_VETO`` ALSO set): a
    ``decision=="veto"`` proposal is DROPPED. The critic is FAIL-OPEN
    (`critique_proposal` returns a non-veto pass-through on any LLM/parse
    error), so a critic outage degrades HARD mode to keep-all, never to
    drop-all.

  Both critic flags OFF (the default) ⇒ stage 2 is a COMPLETE NO-OP: no
  critic call, no reorder, survivors pass through stage 1's output
  unchanged.

# Why check ALL grader axes at proposal time

The registry key is `(operator, parent_hash, mutant_hash, failing_axis)`
— it includes the axis the mutation FAILED on. But at PROPOSAL time the
mutation hasn't been graded, so we don't yet know which axis it would
fail on. So stage 1 forms the candidate signature for EACH real grader
axis (ruff / pytest / ast) and treats the proposal as dead if ANY of
those signatures is in the confirmed dead-set. This mirrors the
row-level matcher check (which matches the exact persisted signature,
including the axis that row actually failed on) — a proposal is dead iff
that exact mutation has been recorded dead on at least one axis.

# FLAG GATE

With ``LIQUID_DEAD_END_REGISTRY`` OFF (the default), `filter_proposals`
is the IDENTITY function: it returns the proposals unchanged (same
objects, same order) with an all-`kept` disposition log, and issues NO
DB query. Byte-identical to not calling the filter at all.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from liquid_org.feedback.dead_end_registry import (
    _GRADER_AXES,
    dead_end_registry_enabled,
    is_dead_end,
    load_dead_ends,
    mutation_signature,
    topology_structural_hash,
)

if TYPE_CHECKING:
    from sqlalchemy.engine import Engine

    from liquid_org.composition.mutator import MutationResult
    from liquid_org.composition.llm import LLMCaller
    from liquid_org.composition.proposal_critic import ProposalCritique
    from liquid_org.orgs.seeds import SeedTopology

_log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# STAGE 2 flag gates (import #3). Read FRESH on every call (mirrors
# `dead_end_registry_enabled`) so tests can monkeypatch `os.environ`
# between cases without a module reload. Both default OFF.
# ---------------------------------------------------------------------------

PROPOSAL_CRITIC_ENV = "LIQUID_PROPOSAL_CRITIC"
PROPOSAL_CRITIC_HARD_VETO_ENV = "LIQUID_PROPOSAL_CRITIC_HARD_VETO"


def proposal_critic_enabled() -> bool:
    """True iff ``LIQUID_PROPOSAL_CRITIC`` is set to ``"1"``. Enables
    stage-2 SOFT scoring (reorder by predicted_effect + log vetoes).
    Default OFF — unset / empty / any value but ``"1"`` disables stage 2.
    """
    return os.environ.get(PROPOSAL_CRITIC_ENV, "").strip() == "1"


def proposal_critic_hard_veto_enabled() -> bool:
    """True iff ``LIQUID_PROPOSAL_CRITIC_HARD_VETO`` is set to ``"1"``.
    Promotes stage 2 from SOFT (reorder + log) to HARD (drop vetoed).
    Independent of the SOFT flag at the env layer; `filter_proposals`
    only consults it when SOFT is already on. Default OFF."""
    return os.environ.get(PROPOSAL_CRITIC_HARD_VETO_ENV, "").strip() == "1"


@dataclass(frozen=True)
class ProposalDisposition:
    """Per-proposal audit record: was it kept or dropped, and why.

    `reason` taxonomy:
      - "flag_off"       — dead-end registry flag off; stage 1 was identity.
      - "kept"           — survived stage 1 (and stage 2, if it ran).
      - "dead_end"       — dropped by stage 1 (known dead-end).
      - "critic_veto"    — dropped by stage 2 HARD mode (critic vetoed).

    `critique` is the stage-2 `ProposalCritique` when stage 2 ran for this
    proposal, else None. It is recorded for EVERY proposal stage 2 saw —
    kept, down-ranked, or vetoed — so the audit log shows the critic's
    predicted_effect / reason even on proposals that were kept (SOFT mode
    keeps everything; the signal is in the ordering + the critique).
    """

    operator: str
    mutant_topology_hash: str
    kept: bool
    reason: str  # "kept" | "dead_end" | "flag_off" | "critic_veto"
    critique: "ProposalCritique | None" = None


@dataclass(frozen=True)
class FilterResult:
    """The surviving proposals plus a per-proposal disposition log.

    `survivors` preserves input order (drops removed in place). `log` has
    one entry per INPUT proposal (kept or not) so an auditor can see
    exactly which mutations were filtered and why.
    """

    survivors: list["MutationResult"]
    log: list[ProposalDisposition] = field(default_factory=list)


def _dead_end_signatures_for(
    *,
    operator: str,
    parent_topology_hash: str,
    mutant_topology_hash: str,
) -> set[str]:
    """The set of signatures this proposal would match if it failed on
    ANY grader axis — one signature per real grader axis."""
    return {
        mutation_signature(
            operator=operator,
            parent_topology_hash=parent_topology_hash,
            mutant_topology_hash=mutant_topology_hash,
            failing_axis=axis,
        )
        for axis in _GRADER_AXES
    }


def _describe_proposal(p: "MutationResult") -> str:
    """A short, deterministic human-readable description of a proposed
    mutation for the critic prompt: the operator + its op_params (what it
    changes about topology / persona) + the resulting slot/edge shape.

    Pure + deterministic (sorted op_params, sorted slots/edges) so the
    same proposal renders the same prompt across runs — the critic runs
    at temperature=0.0 and that determinism is only meaningful if the
    rendered proposal is stable too."""
    topo = p.topology
    params = ", ".join(f"{k}={p.op_params[k]!r}" for k in sorted(p.op_params))
    slots = ", ".join(
        sorted(f"{s.label}:{s.role_hint}" for s in topo.slots)
    )
    edges = ", ".join(
        sorted(f"{e.src}->{e.dst}({e.pattern})" for e in topo.edges)
    )
    return (
        f"operator={p.mutation_op}; params={{{params}}}; "
        f"resulting slots=[{slots}]; resulting edges=[{edges}]"
    )


def _stage2_critic(
    stage1_survivors: list[tuple["MutationResult", str]],
    *,
    task: str,
    critic_client: "LLMCaller | None",
    log: list[ProposalDisposition],
) -> list["MutationResult"]:
    """STAGE 2 — critic pre-screen. Operates on the stage-1 survivors
    (each paired with its mutant_topology_hash).

    NO-OP unless ``LIQUID_PROPOSAL_CRITIC`` is set AND a `critic_client`
    is provided — in that case it returns the survivors UNCHANGED and
    appends their plain "kept" dispositions (this is the byte-identical
    default-off path; stage 2 contributes nothing).

    SOFT (flag on, no hard-veto): critique each survivor, sort by
    `predicted_effect` desc (stable — ties keep input order), LOG vetoes
    but KEEP everything. Records the critique on EVERY disposition.

    HARD (hard-veto flag ALSO on): additionally DROP `decision=="veto"`
    survivors. The critic is FAIL-OPEN (`critique_proposal` returns a
    non-veto pass-through on any LLM/parse error), so an outage degrades
    HARD to keep-all, never to drop-all.
    """
    # Default no-op: stage-2 flag off, or no client to call. Survivors
    # pass through unchanged with plain "kept" dispositions — byte
    # identical to never having run stage 2.
    if not proposal_critic_enabled() or critic_client is None:
        out: list["MutationResult"] = []
        for p, mutant_hash in stage1_survivors:
            log.append(
                ProposalDisposition(
                    operator=p.mutation_op,
                    mutant_topology_hash=mutant_hash,
                    kept=True,
                    reason="kept",
                )
            )
            out.append(p)
        return out

    from liquid_org.composition.proposal_critic import critique_proposal

    hard = proposal_critic_hard_veto_enabled()

    # Critique every survivor ONCE. Keep (proposal, hash, critique).
    critiqued: list[tuple["MutationResult", str, "ProposalCritique"]] = []
    for p, mutant_hash in stage1_survivors:
        critique = critique_proposal(
            _describe_proposal(p), task, client=critic_client
        )
        critiqued.append((p, mutant_hash, critique))

    # HARD mode: drop vetoes (logging the drop). SOFT mode: keep all.
    kept_triples: list[tuple["MutationResult", str, "ProposalCritique"]] = []
    for p, mutant_hash, critique in critiqued:
        if critique.is_veto:
            _log.info(
                "proposal_critic: %s mutant=%s op=%s effect=%.3f reason=%s",
                "VETO+DROP" if hard else "VETO (soft: kept)",
                mutant_hash, p.mutation_op, critique.predicted_effect,
                critique.reason,
            )
            if hard:
                log.append(
                    ProposalDisposition(
                        operator=p.mutation_op,
                        mutant_topology_hash=mutant_hash,
                        kept=False,
                        reason="critic_veto",
                        critique=critique,
                    )
                )
                continue
        kept_triples.append((p, mutant_hash, critique))

    # SOFT ordering signal: stable sort by predicted_effect DESC. Python's
    # sort is stable, so equal predicted_effect preserves stage-1 order.
    kept_triples.sort(key=lambda t: t[2].predicted_effect, reverse=True)

    out = []
    for p, mutant_hash, critique in kept_triples:
        log.append(
            ProposalDisposition(
                operator=p.mutation_op,
                mutant_topology_hash=mutant_hash,
                kept=True,
                reason="kept",
                critique=critique,
            )
        )
        out.append(p)
    return out


def filter_proposals(
    proposals: list["MutationResult"],
    *,
    engine: "Engine",
    task_class: str,
    parent_topology: "SeedTopology",
    critic_client: "LLMCaller | None" = None,
    task: str | None = None,
) -> FilterResult:
    """Filter a batch of mutation proposals through the dead-end registry
    (stage 1) and the proposal critic (stage 2).

    All flags OFF (default) → IDENTITY: returns `proposals` unchanged with
    an all-kept ("flag_off") log, issues no DB query, makes no LLM call.

    STAGE 1 (``LIQUID_DEAD_END_REGISTRY``) → drops any proposal whose
    (operator, parent-structure, mutant-structure) is a confirmed dead-end
    on some grader axis for `task_class`. The dead-set is loaded ONCE for
    the whole batch.

    STAGE 2 (``LIQUID_PROPOSAL_CRITIC`` + a `critic_client`) → runs the
    a-priori critic on each stage-1 survivor. SOFT (default): reorder by
    predicted_effect, log vetoes, drop nothing. HARD
    (``LIQUID_PROPOSAL_CRITIC_HARD_VETO`` also set): drop vetoed proposals.
    The critic is FAIL-OPEN, so a critic outage never starves the pipeline.

    `task` is the minimal task context handed to the critic prompt; when
    None it defaults to `task_class` (the only task descriptor stage 1
    needs). Unused when stage 2 is off.
    """
    critic_task = task if task is not None else task_class

    # ---- STAGE 1: dead-end drop -------------------------------------
    # When the dead-end flag is OFF, stage 1 is the IDENTITY — every
    # proposal survives. We still fall through to stage 2, which is ITS
    # OWN no-op unless its flags + client are present. The "flag_off"
    # disposition is only emitted when BOTH stages are off (the true
    # all-identity path), so existing stage-1 tests that assert
    # reason=="flag_off" keep passing.
    if not dead_end_registry_enabled():
        if not proposal_critic_enabled() or critic_client is None:
            # Fully-off fast path: identity, no DB query, no LLM call.
            log = [
                ProposalDisposition(
                    operator=p.mutation_op,
                    mutant_topology_hash="",
                    kept=True,
                    reason="flag_off",
                )
                for p in proposals
            ]
            return FilterResult(survivors=list(proposals), log=log)
        # Stage 1 off but stage 2 on: stage-1 survivors are ALL proposals.
        # We do not need the parent hash for stage 1, but stage 2's
        # disposition log wants the mutant hash, so compute it here.
        stage1: list[tuple["MutationResult", str]] = [
            (p, topology_structural_hash(p.topology)) for p in proposals
        ]
        log = []
        survivors = _stage2_critic(
            stage1, task=critic_task, critic_client=critic_client, log=log
        )
        return FilterResult(survivors=survivors, log=log)

    parent_hash = topology_structural_hash(parent_topology)
    dead_set = load_dead_ends(engine, task_class)

    log: list[ProposalDisposition] = []
    stage1_survivors: list[tuple["MutationResult", str]] = []
    for p in proposals:
        mutant_hash = topology_structural_hash(p.topology)
        candidate_sigs = _dead_end_signatures_for(
            operator=p.mutation_op,
            parent_topology_hash=parent_hash,
            mutant_topology_hash=mutant_hash,
        )
        is_dead = any(is_dead_end(sig, dead_set) for sig in candidate_sigs)
        if is_dead:
            log.append(
                ProposalDisposition(
                    operator=p.mutation_op,
                    mutant_topology_hash=mutant_hash,
                    kept=False,
                    reason="dead_end",
                )
            )
            continue
        stage1_survivors.append((p, mutant_hash))

    # ---- STAGE 2: critic pre-screen ---------------------------------
    # No-op unless LIQUID_PROPOSAL_CRITIC + a critic_client. When off,
    # appends plain "kept" dispositions and returns survivors unchanged
    # (byte-identical to the stage-1-only behavior).
    survivors = _stage2_critic(
        stage1_survivors,
        task=critic_task,
        critic_client=critic_client,
        log=log,
    )
    return FilterResult(survivors=survivors, log=log)
