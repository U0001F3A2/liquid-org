"""v1.3-m4 — Promoter: judge-gated atomic swap from candidate buffer to live.

Reads pending candidates from the v1.3-m1 buffer
(`liquid_org.feedback.candidate_buffer`), runs each through the v0.9
judge stack as the gate, atomically swaps survivors into the live
talent pool / org graph table, marks the rest as rejected. Wraps the
whole pass in a v1.3-m2 snapshot so a faulty promotion is rollback-
recoverable, and runs the v1.3-m3 lifecycle pre-pass so the bandit
+ talent pool stay tight even when no promotions land.

# Pre-flight order (matters for safety)

  1. v1.3-m3 lifecycle pass — pure-Python, no LLM, cheap. Marks
     stale + archived rows so the promoter's hot-path queries don't
     reason about dead candidates. Idempotent.
  2. v1.3-m2 snapshot — tar.gz the live DB + any extra paths into
     `<snapshot_dir>/<utc-iso>/state.tar.gz`. Refuses to proceed if
     snapshot fails. Label format: `pre-promote:<run_id>` so a future
     operator can find the snapshot that preceded a specific
     promotion pass.
  3. Promotion loop — for each pending candidate (FIFO), run the
     gate; on pass, atomic-swap into live; on fail, mark_rejected
     with evidence; on infra error, leave as pending + log.

# Gate semantics

For TalentProposals: the gate is "would this proposed talent have
plausibly fixed the failure cluster it was clustered from?" Today's
m4-first-version uses the existing `liquid_org.eval.judge.judge_diff`
as the gate — feeds the proposal's `persona_prompt` + the failure
trace excerpt the inventor saw and asks "is this persona likely to
have produced a different (better) output on this trace?" Same
conservative-fail discipline as v0.8 judge: any LLM error → reject.

For TopologySuggestions: the gate today is structural-only — does
the suggested edge produce a compilable graph when applied? (v1.3-
m4-first-version doesn't have outcome evidence; that requires
re-running the graph with the suggested edit, which is a v1.4
empirical-validation milestone). Structural-only is honest: it
catches "the reflector hallucinated a slot label" without claiming
outcome lift.

# Atomic-swap mechanism

For TalentProposal promotion: INSERT INTO `talents` with the
proposed id, persona, tools, model_preference, tags, archived=False.
Wrapped in a single transaction so a constraint failure (e.g. id
collision the buffer's pre-write didn't catch) rolls back cleanly.

For TopologySuggestion promotion: today's m4-first-version does NOT
auto-modify org_graphs. The suggestion is marked promoted in the
buffer; the operator inspects the promoted-with-evidence rows and
decides whether to incorporate the edit into a template's seed.
This is intentional: live `org_graphs` rows are bandit posteriors —
mutating an edge under an existing graph would corrupt that
posterior. Future v1.3-m4.1 would create a NEW org_graphs row with
the edit applied + `parent_graph_id` lineage; for now we stop at
"promoted in buffer, here's the evidence."

# Provenance threading

Each promotion writes `promotion_evidence` JSON to the buffer row
holding (gate_verdict_decision, gate_verdict_confidence,
gate_verdict_reason, gate_prompt_version, gate_model_id,
promoter_run_id, snapshot_id, wall_time_s). Downstream cohort
queries can reconstruct any promotion decision under the prompt +
model that produced it (v1.0 M2.1 + v1.2-m2 precedent).
"""

from __future__ import annotations

import logging
import time
import uuid
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING

import sqlalchemy as sa
from sqlalchemy.engine import Engine

from liquid_org.eval.judge import JudgeVerdict
from liquid_org.feedback.candidate_buffer import (
    BufferedTalentProposal,
    BufferedTopologySuggestion,
    list_pending_talent_proposals,
    list_pending_topology_suggestions,
    mark_talent_rejected,
    mark_talent_review_pending,
    mark_topology_promoted,
    mark_topology_rejected,
    mark_topology_review_pending,
)
from liquid_org.feedback.candidate_buffer_schema import (
    STATUS_REVIEW_PENDING,
    candidate_talent_proposals,
    candidate_topology_suggestions,
)
from liquid_org.feedback.promoter_prompts import LATEST as PROMOTER_PROMPT_LATEST
from liquid_org.feedback.promoter_prompts import get_prompt as get_promoter_prompt
from liquid_org.state.lifecycle import (
    LifecycleSummary,
    apply_all_transitions,
)
from liquid_org.state.snapshot import (
    Snapshot,
    SnapshotError,
    take_snapshot,
)
from liquid_org.talents.schema import talents

if TYPE_CHECKING:
    from liquid_org.composition.llm import LLMCaller

_log = logging.getLogger(__name__)


class _CandidateAlreadyFinalized(Exception):
    """v1.3-m6.3.1: raised inside the atomic insert transaction when
    the guarded status UPDATE touches 0 rows — i.e., a concurrent
    approve/reject/expire finalized the candidate between the caller's
    status check and the mutation. Used to roll back the whole
    transaction so no orphaned live talent is created."""


@dataclass(frozen=True, kw_only=True)
class PromotionResult:
    """Per-candidate outcome of one promotion attempt.

    `decision`: True iff the candidate cleared the gate AND the
    atomic-swap succeeded. False on gate-fail, infra error, or
    constraint violation during the swap.

    `deferred_to_review` (v1.3-m6.3): True iff the candidate cleared
    the auto-gate but `human_review_required=True` routed it to the
    review_pending state instead of into live state. When this is
    True, `decision` is False (the candidate did NOT mutate live
    state this pass) — but the outcome is "deferred", not "rejected".

    `evidence`: the JSON dict written to the buffer row's
    `promotion_evidence` column. Contains the gate verdict +
    promoter metadata. Mirrors v1.0 M2.1 / v1.2-m2 provenance.
    """

    candidate_id: int
    candidate_kind: str  # "topology" | "talent"
    decision: bool
    reason: str
    evidence: dict
    wall_time_s: float
    deferred_to_review: bool = False


@dataclass(frozen=True, kw_only=True)
class PromotionRun:
    """One end-to-end promoter pass. Returned to the CLI / caller
    for reporting + downstream telemetry."""

    promoter_run_id: str
    started_at: datetime
    ended_at: datetime
    lifecycle_summary: LifecycleSummary | None
    snapshot: Snapshot | None
    topology_results: tuple[PromotionResult, ...] = field(default_factory=tuple)
    talent_results: tuple[PromotionResult, ...] = field(default_factory=tuple)
    aborted: bool = False
    abort_reason: str | None = None

    def n_topology_promoted(self) -> int:
        return sum(1 for r in self.topology_results if r.decision)

    def n_topology_rejected(self) -> int:
        # Rejected = explicitly refused. Excludes deferred-to-review
        # (those neither promoted nor rejected yet).
        return sum(
            1 for r in self.topology_results
            if not r.decision and not r.deferred_to_review
        )

    def n_talent_promoted(self) -> int:
        return sum(1 for r in self.talent_results if r.decision)

    def n_talent_rejected(self) -> int:
        # Rejected = explicitly refused. Excludes deferred-to-review
        # (those neither promoted nor rejected yet).
        return sum(
            1 for r in self.talent_results
            if not r.decision and not r.deferred_to_review
        )

    def n_topology_deferred(self) -> int:
        return sum(1 for r in self.topology_results if r.deferred_to_review)

    def n_talent_deferred(self) -> int:
        return sum(1 for r in self.talent_results if r.deferred_to_review)


# ===========================================================================
# Topology promotion (structural-only gate for m4-first-version)
# ===========================================================================


def _gate_topology_suggestion(
    cand: BufferedTopologySuggestion,
) -> PromotionResult:
    """Structural gate: does the suggestion reference valid slot
    labels + a valid edge pattern? The m4-first-version doesn't
    auto-modify org_graphs; the gate catches "the reflector
    hallucinated a slot label" without claiming outcome lift.

    A future v1.3-m4.1 would extend this with an empirical run-
    the-suggested-graph-and-judge-the-output pass; that requires
    invoking the LLM + compiling a candidate graph, which has cost.
    For now: structural-only.
    """
    t0 = time.monotonic()
    payload = cand.payload
    kind = payload.get("kind", "")
    src = payload.get("src")
    dst = payload.get("dst")
    pattern = payload.get("pattern")
    valid_kinds = {"add_edge", "remove_edge", "swap_edge_pattern"}
    valid_patterns = {"handoff", "broadcast", "debate", "feedback"}

    if kind not in valid_kinds:
        return PromotionResult(
            candidate_id=cand.id,
            candidate_kind="topology",
            decision=False,
            reason=f"unknown suggestion kind {kind!r}",
            evidence={
                "gate": "structural",
                "fail_reason": "unknown_kind",
                "kind": kind,
            },
            wall_time_s=time.monotonic() - t0,
        )
    if not isinstance(src, str) or not isinstance(dst, str):
        return PromotionResult(
            candidate_id=cand.id,
            candidate_kind="topology",
            decision=False,
            reason="src/dst missing or non-string",
            evidence={
                "gate": "structural",
                "fail_reason": "bad_endpoints",
            },
            wall_time_s=time.monotonic() - t0,
        )
    # v1.3-m6 Fix #6.1 (Drift S2.1): remove_edge legitimately has
    # `pattern=None` — we're REMOVING the edge, not specifying its
    # pattern. The original gate rejected this as "invalid pattern"
    # which broke every remove_edge suggestion. Skip the pattern
    # check entirely for remove_edge; require it for add_edge +
    # swap_edge_pattern.
    if kind != "remove_edge" and pattern not in valid_patterns:
        return PromotionResult(
            candidate_id=cand.id,
            candidate_kind="topology",
            decision=False,
            reason=f"invalid edge pattern {pattern!r}",
            evidence={
                "gate": "structural",
                "fail_reason": "bad_pattern",
                "pattern": pattern,
            },
            wall_time_s=time.monotonic() - t0,
        )
    return PromotionResult(
        candidate_id=cand.id,
        candidate_kind="topology",
        decision=True,
        reason="structural gate passed; awaiting operator review",
        evidence={
            "gate": "structural",
            "pass": True,
            "kind": kind,
            "src": src,
            "dst": dst,
            "pattern": pattern,
        },
        wall_time_s=time.monotonic() - t0,
    )


# ===========================================================================
# Talent promotion (judge-gated + atomic SEED_TALENTS insert)
# ===========================================================================


def _parse_promoter_verdict(
    text: str, *, prompt_version: str
) -> JudgeVerdict:
    """Robust JSON parser modeled on `eval/judge.py::_parse_verdict`.
    Returns a conservative-fail JudgeVerdict (decision=False) on any
    parse failure or invalid shape — the gate refuses on doubt."""
    import json
    import re

    try:
        match = re.search(r"\{.*\}", text, re.DOTALL)
        if match is None:
            raise ValueError("no JSON object in response")
        obj = json.loads(match.group(0))
    except (ValueError, json.JSONDecodeError) as e:
        return JudgeVerdict(
            decision=False,
            confidence=0.0,
            reason=f"promoter gate parse failure: {e!s}"[:500],
            prompt_version=prompt_version,
        )
    if not isinstance(obj, dict):
        return JudgeVerdict(
            decision=False,
            confidence=0.0,
            reason="promoter gate returned non-dict",
            prompt_version=prompt_version,
        )
    decision = obj.get("decision")
    if not isinstance(decision, bool):
        return JudgeVerdict(
            decision=False,
            confidence=0.0,
            reason="promoter gate decision was not a bool",
            prompt_version=prompt_version,
        )
    try:
        confidence = float(obj.get("confidence", 0.0))
    except (TypeError, ValueError):
        confidence = 0.0
    confidence = max(0.0, min(1.0, confidence))
    reason = str(obj.get("reason", ""))[:500]
    return JudgeVerdict(
        decision=decision,
        confidence=confidence,
        reason=reason,
        prompt_version=prompt_version,
    )


def _gate_talent_proposal(
    cand: BufferedTalentProposal,
    *,
    client: "LLMCaller | None",
    existing_talent_ids: tuple[str, ...] = (),
    prompt_version: str = PROMOTER_PROMPT_LATEST,
) -> tuple[bool, JudgeVerdict, str, float]:
    """v1.3-m6 Fix #3 (3 reviewers): persona-quality gate using a
    DEDICATED prompt module instead of judge_diff. The previous
    implementation passed persona text as the `diff` arg to
    judge_diff which is calibrated for CODE DIFFS — a calibration-
    domain violation flagged by Goodhart S1.1 + anti-overfit S1a +
    drift S1.2. This gate is calibrated for persona-quality judgment.

    Returns (decision, verdict, reason, wall_time_s)."""
    t0 = time.monotonic()
    payload = cand.payload
    persona = payload.get("persona_prompt") or ""
    rationale = payload.get("rationale") or ""

    if not persona or len(persona) < 80:
        return (
            False,
            JudgeVerdict(
                decision=False,
                confidence=0.0,
                reason="proposal persona_prompt is empty or too short",
                prompt_version=prompt_version,
            ),
            "persona too short for evaluation",
            time.monotonic() - t0,
        )

    # Pull failure-trace excerpts from the proposal's payload if
    # the inventor included them; fall back to "(none)" so the
    # prompt is well-formed even without trace data. Future m6.2
    # wiring will populate this consistently.
    failure_excerpts = payload.get("failure_excerpts") or "(none provided)"
    if isinstance(failure_excerpts, (list, tuple)):
        failure_excerpts = "\n---\n".join(
            str(e)[:500] for e in failure_excerpts
        )

    existing_summary = (
        ", ".join(existing_talent_ids[:30])
        if existing_talent_ids
        else "(not enumerated)"
    )
    prompt_body = get_promoter_prompt(prompt_version).format(
        proximate_talent_id=cand.proximate_talent_id or "(unknown)",
        rationale=rationale,
        persona_prompt=persona,
        failure_excerpts=failure_excerpts,
        existing_talent_ids=existing_summary,
    )

    if client is None:
        # Lazy import keeps the test path free of the auth check.
        from liquid_org.composition.llm import AnthropicCaller

        client = AnthropicCaller(model="claude-haiku-4-5-20251001")
    try:
        response = client(prompt_body, max_tokens=600, temperature=0.0)
    except Exception as e:
        return (
            False,
            JudgeVerdict(
                decision=False,
                confidence=0.0,
                reason=(
                    f"promoter gate LLM call failed: "
                    f"{type(e).__name__}: {e!s}"
                )[:500],
                prompt_version=prompt_version,
            ),
            "LLM error during gate",
            time.monotonic() - t0,
        )
    verdict = _parse_promoter_verdict(
        response, prompt_version=prompt_version
    )
    return (
        verdict.decision,
        verdict,
        verdict.reason,
        time.monotonic() - t0,
    )


# v1.3-m6 Fix #2 (3 reviewers — Compounding S2.1 + Goodhart S1.2 +
# Anti-overfit S2): the inventor controls TalentProposal.tags. If a
# future inventor learns "tags containing 'pinned' avoid lifecycle
# archive," it does. Even without an adversarial inventor, a benign
# prompt revision could include these tags by accident. Strip them
# at the promotion boundary as defense-in-depth (the inventor's
# tag validator now also rejects them upfront, but layered).
_PROHIBITED_LIFECYCLE_TAGS = frozenset({"pinned", "protected"})


def _sanitize_tags_for_promotion(raw_tags) -> list[str]:
    """Drop any tag that matches a lifecycle-bypass keyword.
    Case-insensitive on the keyword side; preserves the original
    capitalization of non-matched tags. Returns a new list (the
    inventor's tuple stays unmutated)."""
    if not raw_tags:
        return []
    out: list[str] = []
    for tag in raw_tags:
        if not isinstance(tag, str):
            continue
        if tag.strip().lower() in _PROHIBITED_LIFECYCLE_TAGS:
            continue
        out.append(tag)
    return out


def _atomic_insert_talent_and_mark_promoted(
    engine: Engine,
    cand: BufferedTalentProposal,
    *,
    evidence_after_gate: dict,
) -> tuple[bool, str, dict]:
    """v1.3-m6 Fix #4 (Rollback S1.2): SINGLE-TRANSACTION insert +
    mark_promoted. The original implementation split these into two
    separate transactions (`_atomic_insert_talent` + a downstream
    `mark_talent_promoted`); a busy_timeout between them left a live
    talent with a `pending` buffer row, and the next promoter pass
    would re-gate it, hit the id collision, and falsely mark it
    rejected.

    Returns (success, reason, final_evidence). `final_evidence`
    extends `evidence_after_gate` with insert/mark outcome fields.
    """
    payload = cand.payload
    proposed_id = payload.get("id_hint")
    final_evidence = dict(evidence_after_gate)
    final_evidence["insert_attempted"] = True
    if not proposed_id:
        final_evidence["insert_succeeded"] = False
        final_evidence["insert_reason"] = "no id_hint in payload"
        return False, "no id_hint in payload", final_evidence

    safe_tags = _sanitize_tags_for_promotion(payload.get("tags") or ())
    stripped_count = (len(payload.get("tags") or ()) - len(safe_tags))
    # v1.3-m6.3.1 (anti-overfit Sev-1 #5): the recursion guard in
    # cluster_recent_failures keys on the "v1.1-invented" tag, but the
    # inventor's own validation accepts EITHER "v1.1-invented" OR
    # "seed" as provenance. An inventor proposal tagged only "seed"
    # would promote and then be invisible to the recursion filter,
    # re-opening the t-X → t-X-v2 clone runaway. Force-add the
    # invented tag at the promotion boundary for inventor-sourced
    # candidates so the filter is robust regardless of which
    # provenance tag the LLM emitted. (Done AFTER stripped_count so
    # the count reflects only sanitization, not this addition.)
    if cand.source == "inventor" and "v1.1-invented" not in safe_tags:
        safe_tags = [*safe_tags, "v1.1-invented"]
        final_evidence["forced_invented_tag"] = True
    if stripped_count:
        final_evidence["pin_tags_stripped"] = stripped_count
    try:
        # Single transaction: both writes succeed or both roll back.
        # The buffer status update lives in `candidate_*_proposals`
        # which shares the same engine; SQLAlchemy can route both
        # statements through one connection inside `begin()`.
        from liquid_org.feedback.candidate_buffer_schema import (
            STATUS_PENDING,
            STATUS_PROMOTED,
            candidate_talent_proposals,
        )

        with engine.begin() as conn:
            # v1.3-m6.3.1 (compounding Sev-1, TOCTOU): transition the
            # buffer row FIRST, guarded by its current status. The
            # caller's status check happened in a SEPARATE connection,
            # so a concurrent approve/reject could have finalized this
            # row in between. If the guarded UPDATE touches 0 rows the
            # row is already finalized — raise to roll back the WHOLE
            # transaction so we never insert a live talent whose
            # provenance row says rejected/expired/promoted.
            now = datetime.now(UTC).replace(tzinfo=None)
            final_evidence["insert_succeeded"] = True
            final_evidence["insert_reason"] = "inserted into live talents"
            upd = conn.execute(
                candidate_talent_proposals.update()
                .where(candidate_talent_proposals.c.id == cand.id)
                .where(
                    candidate_talent_proposals.c.status.in_(
                        [STATUS_PENDING, STATUS_REVIEW_PENDING]
                    )
                )
                .values(
                    status=STATUS_PROMOTED,
                    last_inspected_at=now,
                    promotion_evidence=final_evidence,
                )
            )
            if upd.rowcount == 0:
                raise _CandidateAlreadyFinalized(cand.id)
            conn.execute(
                talents.insert().values(
                    id=proposed_id,
                    persona_prompt=payload.get("persona_prompt") or "",
                    tools=list(payload.get("tools") or ()),
                    model_preference=(
                        payload.get("model_preference") or "claude-opus-4-7"
                    ),
                    performance_history=[],
                    tags=safe_tags,
                    archived=False,
                )
            )
        return True, "inserted into live talents", final_evidence
    except _CandidateAlreadyFinalized:
        final_evidence["insert_succeeded"] = False
        final_evidence["insert_reason"] = (
            "candidate already finalized concurrently (status no longer "
            "pending/review_pending) — aborted, no live insert"
        )
        return False, final_evidence["insert_reason"], final_evidence
    except sa.exc.IntegrityError as e:
        final_evidence["insert_succeeded"] = False
        final_evidence["insert_reason"] = (
            f"talent id collision: {type(e).__name__}"
        )
        return False, final_evidence["insert_reason"], final_evidence
    except Exception as e:
        final_evidence["insert_succeeded"] = False
        msg = f"insert failed: {type(e).__name__}: {e!s}"[:500]
        final_evidence["insert_reason"] = msg
        return False, msg, final_evidence


def _promote_talent(
    engine: Engine,
    cand: BufferedTalentProposal,
    *,
    client: "LLMCaller | None",
    promoter_run_id: str,
    snapshot_id: str | None,
    existing_talent_ids: tuple[str, ...] = (),
    human_review_required: bool = False,
) -> PromotionResult:
    t0 = time.monotonic()
    gate_passed, verdict, reason, gate_s = _gate_talent_proposal(
        cand,
        client=client,
        existing_talent_ids=existing_talent_ids,
    )
    evidence: dict = {
        "gate": "judge",
        "gate_verdict_decision": verdict.decision,
        "gate_verdict_confidence": verdict.confidence,
        "gate_verdict_reason": verdict.reason[:500],
        "gate_prompt_version": verdict.prompt_version,
        "promoter_run_id": promoter_run_id,
        "snapshot_id": snapshot_id,
        "gate_wall_time_s": gate_s,
    }
    if not gate_passed:
        return PromotionResult(
            candidate_id=cand.id,
            candidate_kind="talent",
            decision=False,
            reason=f"gate refused: {reason}",
            evidence=evidence,
            wall_time_s=time.monotonic() - t0,
        )
    if human_review_required:
        # v1.3-m6.3: gate-passed candidate is parked for human
        # approve/reject. NO live-state mutation in this pass — the
        # `liquid-org-promote approve --id N` CLI subcommand does
        # the atomic insert later, using the SAME evidence dict as
        # provenance so the reviewer sees what the auto-gate thought.
        mark_talent_review_pending(engine, cand.id, evidence=evidence)
        return PromotionResult(
            candidate_id=cand.id,
            candidate_kind="talent",
            decision=False,
            reason=f"deferred to human review: {reason}",
            evidence=evidence,
            wall_time_s=time.monotonic() - t0,
            deferred_to_review=True,
        )
    # v1.3-m6 Fix #4: single-transaction insert + mark_promoted.
    # The function returns the final_evidence with insert + mark
    # outcome fields populated.
    inserted, insert_reason, final_evidence = (
        _atomic_insert_talent_and_mark_promoted(
            engine, cand, evidence_after_gate=evidence
        )
    )
    if not inserted:
        return PromotionResult(
            candidate_id=cand.id,
            candidate_kind="talent",
            decision=False,
            reason=f"gate passed but insert failed: {insert_reason}",
            evidence=final_evidence,
            wall_time_s=time.monotonic() - t0,
        )
    return PromotionResult(
        candidate_id=cand.id,
        candidate_kind="talent",
        decision=True,
        reason="gate passed + atomic insert succeeded",
        evidence=final_evidence,
        wall_time_s=time.monotonic() - t0,
    )


# ===========================================================================
# Top-level entry point
# ===========================================================================


def run_promotion_pass(
    engine: Engine,
    *,
    db_path: Path,
    snapshot_dir: Path | None = None,
    extra_snapshot_paths: tuple[Path, ...] = (),
    limit_topology: int = 50,
    limit_talent: int = 20,
    judge_client: "LLMCaller | None" = None,
    skip_lifecycle: bool = False,
    skip_snapshot: bool = False,
    dry_run: bool = False,
    human_review_required: bool = False,
) -> PromotionRun:
    """Full promoter pass: lifecycle pre-pass → snapshot → loop.

    `dry_run=True` runs lifecycle (it's idempotent + cheap) but
    SKIPS the snapshot AND skips both gates + writes. Returns a
    PromotionRun with empty results lists + aborted=False —
    operators read the lifecycle summary to see what WOULD have
    been cleaned + check pending counts via
    `count_by_status_topology` / `_talent` themselves.

    `skip_lifecycle` is an escape hatch for callers that just ran
    the CLI lifecycle command manually.

    `skip_snapshot` is for tests / CI where a snapshot would slow
    things down + the test fixture is already throwaway. Production
    callers should NEVER set this.

    `human_review_required` (v1.3-m6.3): when True, candidates that
    clear the auto-gate are transitioned to STATUS_REVIEW_PENDING
    instead of being merged into live state. A human reviewer then
    runs `liquid-org-promote approve --id N` to perform the actual
    insert, or `reject --id N` to refuse. This is the user-picked
    δ promotion strategy — the auto-gate is advisory, the human is
    the load-bearing gate. Default False preserves back-compat for
    callers that want the existing auto-promote behavior.
    """
    promoter_run_id = f"prom_{uuid.uuid4().hex[:12]}"
    started_at = datetime.now(UTC).replace(tzinfo=None)

    # v1.3-m6.3.1 (anti-overfit Sev-1 #3): fail-closed coupling to the
    # autoevolve flag. When the reflector/inventor producers are live
    # (LIQUID_V1_3_M6_2_AUTOEVOLVE_ENABLED set), the candidate buffer
    # fills from the system's OWN outputs — auto-promoting those
    # without a human would be a fully closed self-mod loop, exactly
    # what the north-star forbids. So if autoevolve is on, we FORCE
    # human_review_required regardless of the caller's argument. The
    # human gate can never be silently bypassed while the loop is hot.
    # v1.5 batch2-fix: use the SHARED `human_review_required_now` helper
    # so this coupling and the v1.5 empirical-apply gate genuinely can't
    # drift (the batch-2 adversarial pass caught that the helper's
    # docstring claimed it was shared here while this site still inlined
    # its own check — a doc-vs-reality defect on the north-star gate).
    from liquid_org.feedback.auto_evolve import human_review_required_now

    if human_review_required_now(human_approved=human_review_required):
        _log.warning(
            "run_promotion_pass: LIQUID_V1_3_M6_2_AUTOEVOLVE_ENABLED "
            "is set; forcing human_review_required=True (refusing the "
            "auto-promote path while the self-evolution loop is live)."
        )
        human_review_required = True

    lifecycle_summary: LifecycleSummary | None = None
    if not skip_lifecycle:
        # v1.3-m6 Fix #5 (Goodhart S3.2): dry_run was previously
        # NOT propagated to lifecycle — `run_promotion_pass(dry_run=
        # True)` skipped snapshot+writes but lifecycle still mutated
        # the DB. Now we honour dry_run end-to-end so the operator
        # gets the count report they expect without unintended
        # side-effects.
        lifecycle_summary = apply_all_transitions(engine, dry_run=dry_run)

    snapshot: Snapshot | None = None
    if not (skip_snapshot or dry_run):
        # v1.4-m9.1 Fix #5 (Rollback S1.1): always include the
        # v1.4-m8 YAML catalog in the snapshot. Without this, a
        # `git revert <m8-sha>` weeks later loses any YAML edits
        # made in the meantime — the YAML lives outside git's
        # primary code history once the m8 commit ships, so the
        # snapshot is the only restorable trail. The loader's
        # DEFAULT_YAML_PATH resolves to the canonical location.
        from liquid_org.orgs.companies_loader import DEFAULT_YAML_PATH

        auto_paths: tuple[Path, ...] = ()
        if DEFAULT_YAML_PATH.is_file():
            auto_paths = (DEFAULT_YAML_PATH,)
        all_extra_paths = tuple(extra_snapshot_paths) + auto_paths
        try:
            snapshot = take_snapshot(
                db_path,
                label=f"pre-promote:{promoter_run_id}",
                snapshot_dir=snapshot_dir,
                extra_paths=all_extra_paths,
            )
        except SnapshotError as e:
            # Conservative-fail: any snapshot error aborts the pass.
            # Do NOT proceed to write live state without the safety
            # net the snapshot was supposed to provide.
            return PromotionRun(
                promoter_run_id=promoter_run_id,
                started_at=started_at,
                ended_at=datetime.now(UTC).replace(tzinfo=None),
                lifecycle_summary=lifecycle_summary,
                snapshot=None,
                aborted=True,
                abort_reason=f"snapshot failed: {e!s}",
            )

    if dry_run:
        # Return immediately; the operator can read lifecycle results
        # + check buffer counts. No promotion attempts.
        return PromotionRun(
            promoter_run_id=promoter_run_id,
            started_at=started_at,
            ended_at=datetime.now(UTC).replace(tzinfo=None),
            lifecycle_summary=lifecycle_summary,
            snapshot=None,
            aborted=False,
            abort_reason="dry_run",
        )

    snapshot_id = snapshot.snapshot_id if snapshot is not None else None

    topology_results: list[PromotionResult] = []
    for cand in list_pending_topology_suggestions(
        engine, limit=limit_topology
    ):
        result = _gate_topology_suggestion(cand)
        if result.decision and human_review_required:
            # v1.3-m6.3: route gate-passed candidates to the review
            # buffer instead of mutating live state. The reviewer
            # later runs `liquid-org-promote approve --id N` (which
            # does the live insert) or `reject --id N`. NOTE: approve
            # does NOT re-run the auto-gate — in the δ model the human
            # IS the second check, looking at the same evidence and
            # deciding. The auto-gate is advisory; the human is the
            # load-bearing gate.
            mark_topology_review_pending(
                engine, cand.id, evidence=result.evidence
            )
            result = PromotionResult(
                candidate_id=result.candidate_id,
                candidate_kind=result.candidate_kind,
                decision=False,
                reason=f"deferred to human review: {result.reason}",
                evidence=result.evidence,
                wall_time_s=result.wall_time_s,
                deferred_to_review=True,
            )
        elif result.decision:
            mark_topology_promoted(
                engine, cand.id, evidence=result.evidence
            )
        else:
            mark_topology_rejected(
                engine, cand.id, evidence=result.evidence
            )
        topology_results.append(result)

    # Snapshot the existing talent ids ONCE per pass so the gate
    # prompt's "don't promote a near-duplicate of an existing
    # talent" rubric has data to work with. Reading per-candidate
    # would risk a race where a previous candidate just promoted
    # gets seen as "existing" by the next.
    with engine.connect() as conn:
        existing_talent_ids = tuple(
            r.id
            for r in conn.execute(sa.select(talents.c.id)).all()
        )

    talent_results: list[PromotionResult] = []
    for cand in list_pending_talent_proposals(engine, limit=limit_talent):
        result = _promote_talent(
            engine,
            cand,
            client=judge_client,
            promoter_run_id=promoter_run_id,
            snapshot_id=snapshot_id,
            existing_talent_ids=existing_talent_ids,
            human_review_required=human_review_required,
        )
        # v1.3-m6 Fix #4: on success, _atomic_insert_talent_and_
        # mark_promoted already wrote the buffer status inside the
        # same transaction. Only the rejection path still needs an
        # external mark, because rejection happens BEFORE the
        # transaction starts (gate refusal, no insert attempted).
        #
        # v1.3-m6.3: when deferred_to_review, _promote_talent already
        # wrote STATUS_REVIEW_PENDING inside its own transaction. Do
        # NOT also mark rejected — that would overwrite the review-
        # pending state. The `decision=False` is intentional (no live
        # mutation happened) but it's a "defer", not a "refuse".
        if not result.decision and not result.deferred_to_review:
            mark_talent_rejected(engine, cand.id, evidence=result.evidence)
        talent_results.append(result)

    return PromotionRun(
        promoter_run_id=promoter_run_id,
        started_at=started_at,
        ended_at=datetime.now(UTC).replace(tzinfo=None),
        lifecycle_summary=lifecycle_summary,
        snapshot=snapshot,
        topology_results=tuple(topology_results),
        talent_results=tuple(talent_results),
        aborted=False,
    )


def approve_review_pending_talent(
    engine: Engine, row_id: int, *, approver: str = "human",
    db_path: Path | None = None,
    snapshot_dir: Path | None = None,
) -> PromotionResult:
    """v1.3-m6.3: human reviewer approves a review_pending talent
    proposal. Re-uses the same atomic-insert path the auto-promote
    flow uses, so live-state mutation has identical safety properties
    (single transaction, sanitize tags, refuse on id collision).

    `db_path` (v1.3-m6.3.1, rollback Sev-1): when provided, a
    `pre-approve:<id>` snapshot is taken BEFORE the live insert,
    mirroring run_promotion_pass's pre-mutation snapshot. The
    deferral-pass snapshot is stale by approval time (the DB has
    diverged since the candidate was parked), so it can't be used to
    undo a bad approval. A snapshot failure ABORTS the approve — we
    never mutate live state without the safety net. The CLI always
    passes db_path; callers that pass None opt out (e.g., tests).

    Returns decision=False if the row isn't in review_pending state.
    """
    t0 = time.monotonic()
    with engine.connect() as conn:
        row = conn.execute(
            sa.select(candidate_talent_proposals)
            .where(candidate_talent_proposals.c.id == row_id)
        ).first()
    if row is None:
        return PromotionResult(
            candidate_id=row_id, candidate_kind="talent",
            decision=False, reason=f"row {row_id} not found",
            evidence={}, wall_time_s=time.monotonic() - t0,
        )
    if row.status != STATUS_REVIEW_PENDING:
        return PromotionResult(
            candidate_id=row_id, candidate_kind="talent",
            decision=False,
            reason=(
                f"row {row_id} is in status={row.status!r}, "
                f"expected {STATUS_REVIEW_PENDING!r}"
            ),
            evidence={"current_status": row.status},
            wall_time_s=time.monotonic() - t0,
        )
    snapshot_id: str | None = None
    if db_path is not None:
        try:
            snap = take_snapshot(
                db_path,
                label=f"pre-approve:{row_id}",
                snapshot_dir=snapshot_dir,
            )
            snapshot_id = snap.snapshot_id
        except SnapshotError as e:
            # Fail-closed: never insert into live talents without a
            # restorable snapshot the operator can roll back to.
            return PromotionResult(
                candidate_id=row_id, candidate_kind="talent",
                decision=False,
                reason=f"approve aborted: snapshot failed: {e!s}",
                evidence={"snapshot_error": str(e)},
                wall_time_s=time.monotonic() - t0,
            )
    cand = BufferedTalentProposal(
        id=row.id, run_id=row.run_id, source=row.source,
        proximate_talent_id=row.proximate_talent_id,
        proposed_talent_id_hint=row.proposed_talent_id_hint,
        kind=row.kind, status=row.status, confidence=row.confidence,
        prompt_version=row.prompt_version, model_id=row.model_id,
        payload=row.payload, rationale=row.rationale,
        promotion_evidence=row.promotion_evidence,
        created_at=row.created_at, last_inspected_at=row.last_inspected_at,
    )
    evidence_after_review = dict(row.promotion_evidence or {})
    evidence_after_review["human_review_decision"] = "approved"
    evidence_after_review["human_reviewer"] = approver
    if snapshot_id is not None:
        evidence_after_review["pre_approve_snapshot_id"] = snapshot_id
    inserted, insert_reason, final_evidence = (
        _atomic_insert_talent_and_mark_promoted(
            engine, cand, evidence_after_gate=evidence_after_review,
        )
    )
    return PromotionResult(
        candidate_id=row_id, candidate_kind="talent",
        decision=inserted,
        reason=(
            "human approved + atomic insert succeeded" if inserted
            else f"human approved but insert failed: {insert_reason}"
        ),
        evidence=final_evidence,
        wall_time_s=time.monotonic() - t0,
    )


def reject_review_pending_talent(
    engine: Engine, row_id: int, *, approver: str = "human",
    reason: str | None = None,
) -> PromotionResult:
    """v1.3-m6.3: human reviewer rejects a review_pending talent
    proposal. The candidate transitions to STATUS_REJECTED — no
    live-state mutation."""
    t0 = time.monotonic()
    with engine.connect() as conn:
        row = conn.execute(
            sa.select(candidate_talent_proposals.c.status,
                      candidate_talent_proposals.c.promotion_evidence)
            .where(candidate_talent_proposals.c.id == row_id)
        ).first()
    if row is None:
        return PromotionResult(
            candidate_id=row_id, candidate_kind="talent",
            decision=False, reason=f"row {row_id} not found",
            evidence={}, wall_time_s=time.monotonic() - t0,
        )
    if row.status != STATUS_REVIEW_PENDING:
        return PromotionResult(
            candidate_id=row_id, candidate_kind="talent",
            decision=False,
            reason=(
                f"row {row_id} is in status={row.status!r}, "
                f"expected {STATUS_REVIEW_PENDING!r}"
            ),
            evidence={"current_status": row.status},
            wall_time_s=time.monotonic() - t0,
        )
    evidence = dict(row.promotion_evidence or {})
    evidence["human_review_decision"] = "rejected"
    evidence["human_reviewer"] = approver
    if reason:
        evidence["human_review_reason"] = reason[:500]
    # v1.3-m6.3.1 (compounding Sev-1): compare-and-set guard. If a
    # concurrent approve already moved the row to promoted, this
    # touches 0 rows and we report the lost race instead of stomping
    # a promoted provenance with a reject.
    transitioned = mark_talent_rejected(
        engine, row_id, evidence=evidence,
        expected_statuses=(STATUS_REVIEW_PENDING,),
    )
    if not transitioned:
        return PromotionResult(
            candidate_id=row_id, candidate_kind="talent",
            decision=False,
            reason=(
                f"row {row_id} no longer review_pending (concurrent "
                f"finalize?) — reject not applied"
            ),
            evidence={"current_status": "changed_concurrently"},
            wall_time_s=time.monotonic() - t0,
        )
    return PromotionResult(
        candidate_id=row_id, candidate_kind="talent",
        decision=False,
        reason=f"human rejected: {reason or '(no reason given)'}",
        evidence=evidence,
        wall_time_s=time.monotonic() - t0,
    )


def approve_review_pending_topology(
    engine: Engine, row_id: int, *, approver: str = "human",
) -> PromotionResult:
    """v1.3-m6.3: human approves a review_pending topology suggestion.
    Topology promotions are buffer-status-only today (live org_graphs
    is not mutated until v1.4+ wires an empirical-run path), so this
    is a status transition with provenance."""
    t0 = time.monotonic()
    with engine.connect() as conn:
        row = conn.execute(
            sa.select(candidate_topology_suggestions.c.status,
                      candidate_topology_suggestions.c.promotion_evidence)
            .where(candidate_topology_suggestions.c.id == row_id)
        ).first()
    if row is None:
        return PromotionResult(
            candidate_id=row_id, candidate_kind="topology",
            decision=False, reason=f"row {row_id} not found",
            evidence={}, wall_time_s=time.monotonic() - t0,
        )
    if row.status != STATUS_REVIEW_PENDING:
        return PromotionResult(
            candidate_id=row_id, candidate_kind="topology",
            decision=False,
            reason=(
                f"row {row_id} is in status={row.status!r}, "
                f"expected {STATUS_REVIEW_PENDING!r}"
            ),
            evidence={"current_status": row.status},
            wall_time_s=time.monotonic() - t0,
        )
    evidence = dict(row.promotion_evidence or {})
    evidence["human_review_decision"] = "approved"
    evidence["human_reviewer"] = approver
    transitioned = mark_topology_promoted(
        engine, row_id, evidence=evidence,
        expected_statuses=(STATUS_REVIEW_PENDING,),
    )
    if not transitioned:
        return PromotionResult(
            candidate_id=row_id, candidate_kind="topology",
            decision=False,
            reason=(
                f"row {row_id} no longer review_pending (concurrent "
                f"finalize?) — approve not applied"
            ),
            evidence={"current_status": "changed_concurrently"},
            wall_time_s=time.monotonic() - t0,
        )
    return PromotionResult(
        candidate_id=row_id, candidate_kind="topology",
        decision=True,
        reason="human approved",
        evidence=evidence,
        wall_time_s=time.monotonic() - t0,
    )


def reject_review_pending_topology(
    engine: Engine, row_id: int, *, approver: str = "human",
    reason: str | None = None,
) -> PromotionResult:
    """v1.3-m6.3: human rejects a review_pending topology suggestion."""
    t0 = time.monotonic()
    with engine.connect() as conn:
        row = conn.execute(
            sa.select(candidate_topology_suggestions.c.status,
                      candidate_topology_suggestions.c.promotion_evidence)
            .where(candidate_topology_suggestions.c.id == row_id)
        ).first()
    if row is None:
        return PromotionResult(
            candidate_id=row_id, candidate_kind="topology",
            decision=False, reason=f"row {row_id} not found",
            evidence={}, wall_time_s=time.monotonic() - t0,
        )
    if row.status != STATUS_REVIEW_PENDING:
        return PromotionResult(
            candidate_id=row_id, candidate_kind="topology",
            decision=False,
            reason=(
                f"row {row_id} is in status={row.status!r}, "
                f"expected {STATUS_REVIEW_PENDING!r}"
            ),
            evidence={"current_status": row.status},
            wall_time_s=time.monotonic() - t0,
        )
    evidence = dict(row.promotion_evidence or {})
    evidence["human_review_decision"] = "rejected"
    evidence["human_reviewer"] = approver
    if reason:
        evidence["human_review_reason"] = reason[:500]
    transitioned = mark_topology_rejected(
        engine, row_id, evidence=evidence,
        expected_statuses=(STATUS_REVIEW_PENDING,),
    )
    if not transitioned:
        return PromotionResult(
            candidate_id=row_id, candidate_kind="topology",
            decision=False,
            reason=(
                f"row {row_id} no longer review_pending (concurrent "
                f"finalize?) — reject not applied"
            ),
            evidence={"current_status": "changed_concurrently"},
            wall_time_s=time.monotonic() - t0,
        )
    return PromotionResult(
        candidate_id=row_id, candidate_kind="topology",
        decision=False,
        reason=f"human rejected: {reason or '(no reason given)'}",
        evidence=evidence,
        wall_time_s=time.monotonic() - t0,
    )


__all__ = [
    "PromotionResult",
    "PromotionRun",
    "approve_review_pending_talent",
    "approve_review_pending_topology",
    "reject_review_pending_talent",
    "reject_review_pending_topology",
    "run_promotion_pass",
]
