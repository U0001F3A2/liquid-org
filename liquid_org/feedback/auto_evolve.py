"""v1.3-m6.2 — Wire the reflector + inventor producers into live trials.

The v1.3 persistence layer (candidate buffer + lifecycle + snapshot
+ promoter) shipped clean in v1.3-m1..m4. But the buffer was empty
in production because nothing called `put_topology_suggestion` /
`put_talent_proposal` outside tests. The v1.3-m5 adversarial review
called this out (drift S1.1); the v1.4 cleanup deferred the fix
explicitly so it'd land on a tidier base.

This module is the wiring. Two surfaces:

  - `reflect_and_buffer(...)` — call once per trial, AFTER the
    outcome is recorded. Runs the reflector on the trace +
    persists a non-no-change TopologySuggestion to the buffer.
    Conservative-fail wrapped: any failure (reflector raise,
    buffer DB error) is swallowed + logged so the trial loop's
    foreground path is never blocked on a post-trial side effect.

  - `run_inventor_pass(...)` — call periodically (CLI `liquid-org-
    promote inventor-pass` once shipped, or from a scheduled job).
    Scans recent failed trials, clusters by proximate-cause
    talent id, fires the inventor once per qualifying cluster,
    buffers the proposals.

# Why two surfaces (one per-trial, one periodic)?

The reflector consumes ONE trial's trace + outcome → produces ONE
suggestion. Natural per-trial hook.

The inventor consumes a FailureCluster (≥ N failures sharing a
proximate-cause talent) → produces ONE persona proposal. Needs
multiple failures to cluster on, so per-trial firing would be
degenerate (cluster size 1) — periodic is correct shape.

# Feature flag

`LIQUID_V1_3_M6_2_AUTOEVOLVE_ENABLED` (via
`liquid_org.config.feature_flags`) defaults OFF in v1.3-m6.2 ship
so the wiring lands without producing buffer noise until operators
flip it on. Once the v1.3-m6.3 human-review gate ships (the user-
picked δ promotion strategy), the flag can default ON.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING

import sqlalchemy as sa
from sqlalchemy.engine import Engine

from liquid_org.composition.reflector import reflect
from liquid_org.feedback.candidate_buffer import (
    put_talent_proposal,
    put_topology_suggestion,
)
from liquid_org.orgs.schema import org_graphs, org_nodes
from liquid_org.talents.inventor import FailureCluster, invent
from liquid_org.talents.schema import talents
from liquid_org.talents.seeds import SEED_TALENTS

# v1.3-m6.3: talents the inventor itself produced carry this tag (set
# in talents/inventor.py PROVENANCE_TAGS). cluster_recent_failures
# uses it to exclude inventor-promoted talents from being chosen as
# cluster heads — otherwise an invented talent that later fails
# becomes a proximate_talent_id, prompting the inventor to propose a
# near-clone (t-X → t-X-v2 → -v3 ...). This was the deferred Sev-1 #1
# from the v1.3-m6.2.1 adversarial review; the human-review gate is
# the load-bearing fix but this filter cuts the recursion at source.
INVENTED_PROVENANCE_TAG = "v1.1-invented"


def topology_corpus_stats(engine: Engine, *, min_composite: float = 1.0) -> dict:
    """v1.5 cycle 5 (Theme C): make topology monoculture OBSERVABLE.

    Among reuse-eligible graphs (composite >= min_composite, not
    superseded — the same gate the matcher uses), count how many run a
    hand-designed SEED topology vs a machine-MUTANT topology (a mutant
    name carries the `~op:...` suffix, so it isn't in SEED_TOPOLOGIES).
    A rising `mutant_ratio` with a falling `distinct_seeds` is the
    bucket-monoculture the drift review flagged — this metric lets an
    operator (or the reseed floor's tuning) SEE it instead of inferring
    it after the corpus has already collapsed.

    Returns {seed, mutant, total, mutant_ratio, distinct_seeds}.
    """
    from liquid_org.orgs.seeds import SEED_TOPOLOGIES

    seed_names = {t.name for t in SEED_TOPOLOGIES}
    with engine.connect() as conn:
        rows = conn.execute(
            sa.select(
                org_graphs.c.runtime_config,
                org_graphs.c.raw_outcome,
            ).where(org_graphs.c.superseded_by.is_(None))
        ).all()

    seed = 0
    mutant = 0
    distinct_seeds: set[str] = set()
    for r in rows:
        # v1.5 batch2-fix: gate on raw_outcome.axes.composite — the SAME
        # raw, threshold-1.0 field the matcher's reuse-eligibility check
        # (_passed_all_axes) uses. The first cut read
        # outcome_metrics_normalized.composite, which is Z-SCORED (mean
        # ~0), so `>= 1.0` selected a different (>1sigma) population than
        # the matcher actually reuses — the batch-2 drift reviewer caught
        # that the metric measured the wrong corpus.
        axes = (r.raw_outcome or {}).get("axes") or {}
        if (axes.get("composite") or 0.0) < min_composite:
            continue
        name = (r.runtime_config or {}).get("topology")
        if name in seed_names:
            seed += 1
            distinct_seeds.add(name)
        elif name:
            mutant += 1
    total = seed + mutant
    return {
        "seed": seed,
        "mutant": mutant,
        "total": total,
        "mutant_ratio": (mutant / total) if total else 0.0,
        "distinct_seeds": len(distinct_seeds),
    }

if TYPE_CHECKING:
    from liquid_org.composition.llm import LLMCaller
    from liquid_org.orgs.seeds import SeedTopology

_log = logging.getLogger(__name__)

# Env-var gate. Default OFF — the buffer-write side effect is
# additive but the operator should explicitly opt in.
_AUTOEVOLVE_ENV = "LIQUID_V1_3_M6_2_AUTOEVOLVE_ENABLED"


def autoevolve_enabled() -> bool:
    """v1.4-m4 conventions: env-var gate, truthy values 1/true/yes/on.
    Reads at call-site time so tests can monkeypatch without import
    ordering tricks."""
    import os

    raw = os.environ.get(_AUTOEVOLVE_ENV)
    if raw is None:
        return False
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def human_review_required_now(*, human_approved: bool = False) -> bool:
    """v1.5 cycle 4: single source of truth for the fail-closed
    autoevolve→human coupling. When the self-evolution loop is live,
    any auto-adoption of the system's own output must defer to a human
    unless that human has explicitly approved.

    Shared by `run_promotion_pass` (v1.3-m6.3.1) and the v1.5
    empirical-apply gate so the policy can't drift between the two
    self-modification surfaces (the expert review flagged it as
    duplicated-by-value)."""
    return autoevolve_enabled() and not human_approved


# ===========================================================================
# Topology reconstruction helper (trial-site convenience)
# ===========================================================================


def load_topology_for_graph(engine: Engine, graph_id: str) -> "SeedTopology | None":
    """Reconstruct the SeedTopology of an already-persisted graph
    so trial-site callers can hand it to reflect_and_buffer without
    threading it down from `compose_and_run`. Uses the orchestrator's
    `_load_reusable_graph` helper internally (same surface
    `_load_reusable_graph` uses to hydrate parent graphs for axis-2
    reuse).

    Returns None when:
      - graph_id doesn't resolve in org_graphs
      - the persisted topology name isn't reconstructable (e.g., a
        company-template extraction whose name doesn't match a seed)
      - any talent in the persisted members has since been archived

    None paths are NORMAL — the caller should silently skip the
    reflector for that trial (the reflector needs valid topology +
    members to drift-guard slot labels in its proposal).

    When ``engine`` is None (e.g., test harness paths that stub the
    persistence layer), this is also a normal no-op — the candidate
    buffer doesn't exist without an engine, so there's nothing the
    reflector could write to.
    """
    if engine is None:
        return None

    # Late import to avoid a circular: orchestrator imports nothing
    # from feedback/, but auto_evolve sits in feedback/, so importing
    # at module-load time would create a cycle the moment any
    # orchestrator helper grows a feedback dependency.
    from liquid_org.orchestrator import _load_reusable_graph, _load_talent_pool

    pool = _load_talent_pool(engine)
    reused = _load_reusable_graph(engine, graph_id, pool)
    if reused is None:
        return None
    topology, _members = reused
    return topology


# ===========================================================================
# Reflector hook — per-trial
# ===========================================================================


def reflect_and_buffer(
    engine: Engine,
    *,
    run_id: str | None,
    source_graph_id: str | None,
    task_description: str,
    topology: "SeedTopology",
    trace_messages: list[dict],
    outcome_decision: bool,
    client: "LLMCaller | None" = None,
) -> int | None:
    """Run the reflector on a finished trial + persist the resulting
    suggestion to the candidate buffer. Returns the new row id on
    success, None when the suggestion was no_change (or any other
    skip path).

    DESIGN: this is a SIDE EFFECT on the trial loop. It must NEVER
    raise back to the caller — a reflector LLM error or a buffer
    DB hiccup must not break the foreground trial. Any failure is
    swallowed and logged at WARNING. Per the v1.3 adversarial
    review's conservative-fail discipline.

    The feature-flag gate (`LIQUID_V1_3_M6_2_AUTOEVOLVE_ENABLED`)
    is checked here, NOT at the call sites — keeps the call sites
    clean (they always call this; the gate is honored centrally).
    """
    if not autoevolve_enabled():
        return None
    try:
        suggestion = reflect(
            task_description=task_description,
            topology=topology,
            trace_messages=trace_messages,
            outcome_decision=outcome_decision,
            client=client,
        )
    except Exception:
        _log.warning(
            "reflect_and_buffer: reflector raised; swallowing so trial "
            "loop is not affected. run_id=%s source_graph_id=%s",
            run_id, source_graph_id, exc_info=True,
        )
        return None
    if suggestion.kind == "no_change":
        # Conservative discipline: the buffer's put_topology_suggestion
        # already refuses no_change kinds (returns None). We could let
        # it through, but skipping here avoids an extra DB round trip.
        return None
    try:
        return put_topology_suggestion(
            engine,
            suggestion,
            run_id=run_id,
            source="reflector",
            source_graph_id=source_graph_id,
        )
    except Exception:
        _log.warning(
            "reflect_and_buffer: buffer write raised; swallowing. "
            "run_id=%s source_graph_id=%s",
            run_id, source_graph_id, exc_info=True,
        )
        return None


# ===========================================================================
# Inventor pass — periodic
# ===========================================================================


@dataclass(frozen=True, kw_only=True)
class InventorPassResult:
    """One end-to-end inventor pass — what got scanned + what landed
    in the buffer. Returned to the CLI / caller for reporting."""

    clusters_found: int
    clusters_passed_threshold: int
    proposals_made: int
    proposals_buffered: int
    skipped_no_change: int
    skipped_buffer_error: int
    wall_time_s: float


def cluster_recent_failures(
    engine: Engine,
    *,
    lookback_days: int = 7,
    min_cluster_size: int = 3,
    task_class: str | None = None,
    exclude_inventor_promoted: bool = True,
    now: datetime | None = None,
) -> list[FailureCluster]:
    """Scan org_graphs for failed trials in the last `lookback_days`,
    group by proximate-cause talent, return clusters of size
    >= min_cluster_size.

    "Failed" = raw_outcome.judge_verdict.decision is False OR the
    composite (read from raw_outcome.axes.composite, the recorder's
    canonical path) is below 0.5. Most trials in a healthy run are
    successes, so the failure cohort is typically small.

    "Proximate-cause talent" = the talent assigned to the LAST slot
    (highest ordinal) in the failed graph's `org_nodes`. Heuristic:
    in a pipeline topology the last slot consumes the others'
    output, so a failure there is the proximate symptom even when
    the upstream cause is elsewhere. A richer attribution (e.g.,
    the talent whose output breaks downstream parse) is a future
    v1.4+ refinement.

    `task_class` (v1.3-m6.2.1): when set, restricts the scan to
    trials of that class. Without it, the toy/dogfood/self_mod/real_
    repo distributions all swirl in one cluster pool — the highest-
    volume class dominates and the inventor's proposals get
    optimized for whichever distribution wins on count rather than
    on signal quality. CLI defaults to None (all classes) for
    backwards compat, but per-class invocation is the recommended
    operator pattern.

    `exclude_inventor_promoted` (v1.3-m6.3): when True (default),
    talents carrying the inventor provenance tag are NOT chosen as
    cluster heads — attribution falls through to the next non-
    invented talent in the member list, or "unknown". This cuts the
    recursion (anti-overfit Sev-1 #1 from the m6.2.1 review) where an
    invented talent that later fails seeds a near-clone proposal
    (t-X → t-X-v2 → -v3). The human-review gate is the load-bearing
    fix; this filter stops the runaway at source so the human isn't
    flooded with clone proposals.

    Returns clusters sorted by size DESC so the inventor processes
    the biggest signals first.
    """
    cutoff = (now or datetime.now(UTC).replace(tzinfo=None)) - timedelta(
        days=lookback_days
    )
    with engine.connect() as conn:
        graph_rows = conn.execute(
            sa.select(
                org_graphs.c.id,
                org_graphs.c.raw_outcome,
            )
            .where(org_graphs.c.created_at >= cutoff)
            .where(org_graphs.c.raw_outcome.is_not(None))
        ).all()

        graph_ids = [r.id for r in graph_rows]
        members_by_graph: dict[str, list[str]] = {gid: [] for gid in graph_ids}
        if graph_ids:
            # Members live in `org_nodes` (relational), NOT in
            # raw_outcome — the v1.3-m6.2 ship read raw["members"]
            # which was always {}. v1.3-m6.2.1 fix: JOIN org_nodes
            # ordered by ordinal so the proximate-cause talent (last
            # ordinal) is computable from canonical storage.
            node_rows = conn.execute(
                sa.select(
                    org_nodes.c.graph_id,
                    org_nodes.c.talent_id,
                    org_nodes.c.ordinal,
                )
                .where(org_nodes.c.graph_id.in_(graph_ids))
                .order_by(org_nodes.c.graph_id, org_nodes.c.ordinal)
            ).all()
            for nr in node_rows:
                members_by_graph.setdefault(nr.graph_id, []).append(
                    nr.talent_id
                )

        # v1.3-m6.3: build the set of inventor-promoted talent ids so
        # they can be skipped as cluster heads. Small table (tens of
        # rows) — load (id, tags) and filter in Python rather than
        # fighting SQLite JSON-contains portability.
        invented_ids: set[str] = set()
        if exclude_inventor_promoted:
            talent_rows = conn.execute(
                sa.select(talents.c.id, talents.c.tags)
            ).all()
            for tr in talent_rows:
                tags = tr.tags or []
                if INVENTED_PROVENANCE_TAG in tags:
                    invented_ids.add(tr.id)

    # Group failure trace excerpts by proximate-cause talent id.
    by_talent: dict[str, list[str]] = {}
    for row in graph_rows:
        raw = row.raw_outcome or {}
        # v1.3-m6.2.1 fix: composite lives at raw["axes"]["composite"]
        # (per recorder/persistence.py:344), not raw["composite"]. The
        # original m6.2 read defaulted to 0.0 for every row, labeling
        # every trial as a phantom failure once the flag was on.
        axes = raw.get("axes") or {}
        composite_val = axes.get("composite")
        if composite_val is None:
            composite_val = 0.0
        # v1.3-m6.2.1 fix: per-class partition. When `task_class` is
        # set, skip trials whose recorded task_class doesn't match.
        # raw_outcome.task_class is recorder/persistence.py:345 source-
        # of-truth (NOT spoofable via extra_metadata).
        if task_class is not None and raw.get("task_class") != task_class:
            continue
        judge = raw.get("judge_verdict") or {}
        judge_decision = judge.get("decision")
        is_failure = (
            judge_decision is False
            or (judge_decision is None and composite_val < 0.5)
        )
        if not is_failure:
            continue
        # Proximate-cause attribution: last-ordinal talent in this
        # graph's org_nodes. Fallback "unknown" when the graph has
        # no members (shouldn't happen for any graph the orchestrator
        # actually composed, but a cluster of unattributed failures
        # would be a useful operator signal in its own right).
        #
        # v1.3-m6.3: skip inventor-promoted talents so they don't
        # become cluster heads (recursion guard). Attribution falls
        # through to the next non-invented talent.
        proximate = "unknown"
        ordered_members = members_by_graph.get(row.id, [])
        for talent_id in reversed(ordered_members):
            if not (isinstance(talent_id, str) and talent_id.startswith("t-")):
                continue
            if exclude_inventor_promoted and talent_id in invented_ids:
                continue
            proximate = talent_id
            break
        excerpt = f"graph {row.id} composite={composite_val:.3f}"
        by_talent.setdefault(proximate, []).append(excerpt)

    clusters: list[FailureCluster] = []
    for talent_id, excerpts in by_talent.items():
        if len(excerpts) < min_cluster_size:
            continue
        clusters.append(
            FailureCluster(
                proximate_talent_id=talent_id,
                failure_excerpts=tuple(excerpts[:10]),  # cap prompt size
                cluster_size=len(excerpts),
            )
        )
    clusters.sort(key=lambda c: -c.cluster_size)
    return clusters


def invent_and_buffer(
    engine: Engine,
    cluster: FailureCluster,
    *,
    existing_talents: Iterable[dict] | None = None,
    client: "LLMCaller | None" = None,
) -> tuple[int | None, str]:
    """Run the inventor on ONE cluster + persist the proposal.
    Returns (buffer_row_id, status). status is one of:
      - "buffered" — proposal made + landed in buffer
      - "no_change" — inventor said no gap
      - "buffer_error" — buffer write raised (caller decides)
      - "raised" — inventor itself raised (swallowed)
    """
    talents = list(existing_talents) if existing_talents is not None else list(SEED_TALENTS)
    try:
        proposal = invent(cluster, talents, client=client)
    except Exception:
        _log.warning(
            "invent_and_buffer: invent raised on cluster "
            "proximate=%s size=%d; swallowing.",
            cluster.proximate_talent_id, cluster.cluster_size,
            exc_info=True,
        )
        return None, "raised"
    if proposal.kind == "no_change":
        return None, "no_change"
    try:
        row_id = put_talent_proposal(
            engine,
            proposal,
            source="inventor",
            proximate_talent_id=cluster.proximate_talent_id,
            # v1.3-m6.3.1 (Goodhart Sev-1): carry the cluster's failure
            # excerpts into the payload so the promoter's judge gate
            # can actually see the failures the persona is meant to
            # address (it read this key blind before).
            failure_excerpts=cluster.failure_excerpts,
        )
        return row_id, "buffered" if row_id is not None else "buffer_error"
    except Exception:
        _log.warning(
            "invent_and_buffer: buffer write raised. proximate=%s",
            cluster.proximate_talent_id, exc_info=True,
        )
        return None, "buffer_error"


def run_inventor_pass(
    engine: Engine,
    *,
    lookback_days: int = 7,
    min_cluster_size: int = 3,
    task_class: str | None = None,
    exclude_inventor_promoted: bool = True,
    existing_talents: Iterable[dict] | None = None,
    client: "LLMCaller | None" = None,
    now: datetime | None = None,
) -> InventorPassResult:
    """End-to-end inventor pass: cluster recent failures + run
    inventor per qualifying cluster + buffer the proposals.

    Caller-visible API for the v1.3-m6.2 CLI subcommand. Honors the
    feature flag: returns an empty result if disabled.

    `task_class` (v1.3-m6.2.1): per-class partitioning — see
    `cluster_recent_failures` docstring. Defaults to None (scan all
    classes) for backwards compat.

    `exclude_inventor_promoted` (v1.3-m6.3): recursion guard — see
    `cluster_recent_failures` docstring. Defaults True.

    `existing_talents` (v1.3-m6.2.1): hand-threaded talent pool the
    inventor checks against for id collisions. Defaults to None,
    which falls back to SEED_TALENTS — the SEED is only correct on
    a fresh DB. CLI callers should pass `_load_talent_pool(engine)`
    so the inventor sees previously-promoted talents and doesn't
    propose near-clones (`t-X-v2`, `-v3`).
    """
    import time

    t0 = time.monotonic()
    if not autoevolve_enabled():
        return InventorPassResult(
            clusters_found=0,
            clusters_passed_threshold=0,
            proposals_made=0,
            proposals_buffered=0,
            skipped_no_change=0,
            skipped_buffer_error=0,
            wall_time_s=time.monotonic() - t0,
        )
    # cluster_recent_failures already filters by min_cluster_size,
    # so the "found" vs "passed_threshold" distinction collapses
    # here. The result fields kept distinct so a future change
    # (e.g., reporting how many failures were ignored as singletons)
    # can populate them without changing the dataclass shape.
    clusters = cluster_recent_failures(
        engine,
        lookback_days=lookback_days,
        min_cluster_size=min_cluster_size,
        task_class=task_class,
        exclude_inventor_promoted=exclude_inventor_promoted,
        now=now,
    )

    proposals_made = 0
    proposals_buffered = 0
    skipped_no_change = 0
    skipped_buffer_error = 0
    for cluster in clusters:
        row_id, status = invent_and_buffer(
            engine, cluster,
            existing_talents=existing_talents,
            client=client,
        )
        if status == "no_change":
            skipped_no_change += 1
        elif status == "buffer_error":
            skipped_buffer_error += 1
        elif status == "buffered":
            proposals_made += 1
            if row_id is not None:
                proposals_buffered += 1
        # "raised" path is already-logged inside invent_and_buffer
    return InventorPassResult(
        clusters_found=len(clusters),
        clusters_passed_threshold=len(clusters),
        proposals_made=proposals_made,
        proposals_buffered=proposals_buffered,
        skipped_no_change=skipped_no_change,
        skipped_buffer_error=skipped_buffer_error,
        wall_time_s=time.monotonic() - t0,
    )


__all__ = [
    "InventorPassResult",
    "autoevolve_enabled",
    "cluster_recent_failures",
    "invent_and_buffer",
    "reflect_and_buffer",
    "run_inventor_pass",
]
