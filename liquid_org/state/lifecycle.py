"""v1.3-m3 — Deterministic lifecycle transitions.

Per the hermes synthesis (`references/hermes_synthesis.md`,
`agent/curator.py:256-296` reference): run a CHEAP, deterministic
`active → stale → archived` pre-pass BEFORE any LLM consolidation.
This shrinks the candidate set the LLM has to reason about, runs
even in dry-run, and is trivially testable.

Three lifecycle-bearing entities today (each gets its own helper
because their "stale" / "archive" signals live in different columns
and JSON shapes):

  - `talents` — no explicit lifecycle column, so `stale` is encoded
    as a tag (`"stale"`) inside the existing `tags` JSON list and
    `archived` flips the existing boolean column. Adding a column
    would force a migration; the tag keeps the buffer compatible.
  - `org_graphs` — already has `superseded_by` for the atomic-swap
    contract. Lifecycle-archiving an OLD non-superseded graph sets
    `superseded_by = LIFECYCLE_ARCHIVED_MARKER`, matching the
    orchestrator's existing "exclude from selection" predicate
    (`superseded_by IS NULL` — see `orchestrator.py:214`).
  - `candidate_topology_suggestions` + `candidate_talent_proposals`
    — pending rows that have been ignored for
    CANDIDATE_EXPIRE_AFTER_DAYS get flipped to `expired` via the
    existing `mark_topology_expired` / `mark_talent_expired`
    helpers in `feedback/candidate_buffer.py`.

# Conservative-fail

A row whose transition would corrupt data (e.g. archiving the only
non-superseded org_graph for a signature) is SKIPPED with the
counts dict reflecting `no_change` rather than raised. The
foreground caller (CLI / future cron) keeps moving; the operator
sees the skip in the LifecycleSummary. v1.3-m3 implements
"refused = skip the row" — a future milestone may add a
quarantine queue for sustained refusals.

# UTC convention

Naive UTC throughout — matches the SQLite columns the
candidate_buffer module established
(`datetime.now(UTC).replace(tzinfo=None)`). The `now` kwarg on
every entry point is for tests; production callers pass nothing
and get wall-clock UTC.
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta

import sqlalchemy as sa
from sqlalchemy.engine import Engine

from liquid_org.feedback.candidate_buffer import (
    mark_talent_expired,
    mark_topology_expired,
)
from liquid_org.feedback.candidate_buffer_schema import (
    STATUS_PENDING,
    STATUS_REVIEW_PENDING,
    candidate_talent_proposals,
    candidate_topology_suggestions,
)
from liquid_org.orgs.schema import org_graphs
from liquid_org.talents.schema import talents

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Module-level lifecycle thresholds
# ---------------------------------------------------------------------------

# A talent / org_graph row untouched for STALE_AFTER_DAYS is marked
# stale (tag-only on talents, no state change on org_graphs because
# they have no stale column — the archive transition is the only
# observable mutation there).
STALE_AFTER_DAYS = 30

# A talent / org_graph row untouched for ARCHIVE_AFTER_DAYS is
# archived. The orchestrator already filters out archived talents
# (`archived=True`) and superseded org_graphs (`superseded_by IS
# NOT NULL`), so this is the cold-storage path.
ARCHIVE_AFTER_DAYS = 90

# A pending candidate-buffer row whose `last_inspected_at` is older
# than CANDIDATE_EXPIRE_AFTER_DAYS gets flipped to `expired`.
# Promoter inspections bump `last_inspected_at`, so this only
# expires candidates the promoter has actually ignored — not ones
# it's been considering and rejecting.
CANDIDATE_EXPIRE_AFTER_DAYS = 14

# v1.3-m6.3.1 (4 reviewers, Sev-1): a candidate parked in
# `review_pending` awaiting a human gets its OWN, longer TTL. A human
# review queue legitimately ages slower than the auto-gate's pending
# queue (humans aren't online 24/7), but it must NOT be immortal —
# the original m6.3 ship wired review_pending into no expiry path, so
# parked candidates accumulated forever. 30 days gives a human a
# generous window while still bounding the backlog.
REVIEW_PENDING_EXPIRE_AFTER_DAYS = 30

# Sentinel value written into `org_graphs.superseded_by` when the
# lifecycle pre-pass archives a row. The orchestrator's
# `superseded_by IS NULL` predicate excludes it from selection
# without needing a new "archived" column. Self-referencing FKs are
# satisfied because `org_graphs.id` is just a string PK and SQLite
# enforces FKs lazily — but we use a distinctive sentinel that
# WON'T collide with a real graph id so post-hoc audits can tell
# "promoted-supersede" from "lifecycle-archive" apart.
LIFECYCLE_ARCHIVED_MARKER = "lifecycle-archived"

# Tag value injected into a talent's `tags` JSON list when the
# stale-threshold trips. Idempotent: running the pre-pass twice
# does not duplicate the tag.
STALE_TAG = "stale"

# Tag values the operator can apply manually to OPT-OUT a talent
# from lifecycle transitions. Either match wins.
PIN_TAGS = frozenset({"pinned", "protected"})


# ---------------------------------------------------------------------------
# Result dataclass
# ---------------------------------------------------------------------------


@dataclass(frozen=True, kw_only=True)
class LifecycleSummary:
    """Combined counts from `apply_all_transitions`.

    `counts` is keyed by `(entity_kind, transition)` tuples — e.g.
    `("talents", "became_stale")` → 3. `total_inspected` is the
    number of ROWS the pre-pass looked at across all entities (not
    the number that transitioned). `wall_time_s` is end-to-end
    elapsed seconds, which the CLI prints + a future cron exports
    as a metric.
    """

    counts: dict[tuple[str, str], int] = field(default_factory=dict)
    total_inspected: int = 0
    wall_time_s: float = 0.0


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _utc_now() -> datetime:
    """Project-wide naive-UTC convention. Matches candidate_buffer."""
    return datetime.now(UTC).replace(tzinfo=None)


def _coerce_tags(raw: object) -> list[str]:
    """Defensively coerce a `tags` JSON cell into list[str].

    SQLAlchemy's JSON adapter normally returns a list, but a row
    written by an older code path might hold None or a dict. Treat
    anything non-list as empty; refusal is silent because a corrupt
    tags blob is a data-quality issue, not a lifecycle one.
    """
    if isinstance(raw, list):
        return [str(t) for t in raw]
    return []


def _is_pinned(tags: list[str]) -> bool:
    """A pinned/protected talent is opted out of the lifecycle."""
    return any(t in PIN_TAGS for t in tags)


def _canonical_signature_key(sig) -> str:
    """v1.3-m6 Fix #6.2 (Compounding S2.2): produce an
    insertion-order-INVARIANT hash key for task_signature_v2 dicts.
    Python's str(dict) is insertion-order-dependent — two dicts
    with the same keys+values but different insertion orders
    stringify differently, splitting the active-signature counter
    and letting BOTH copies get archived. json.dumps with
    sort_keys=True is canonical.

    Non-dict signatures (string, None) are str()-ed as before;
    only the dict path needed the fix."""
    if isinstance(sig, dict):
        try:
            return json.dumps(sig, sort_keys=True, default=str)
        except (TypeError, ValueError):
            # Fall through to str() for un-JSON-able values; the
            # bug surface is only when same-keys-different-order
            # dicts compete, which JSON canonicalization fixes.
            return str(sig)
    return str(sig)


# ---------------------------------------------------------------------------
# Talents
# ---------------------------------------------------------------------------


def apply_talent_transitions(
    engine: Engine,
    *,
    now: datetime | None = None,
    dry_run: bool = False,
) -> dict[str, int]:
    """Walk `talents`; mark stale + archive based on `updated_at`.

    Returns `{"became_stale": N, "became_archived": M, "no_change": K}`.
    `dry_run=True` runs the queries but issues no UPDATEs (used by
    the CLI's `--dry-run` flag).
    """
    current_now = now if now is not None else _utc_now()
    stale_cutoff = current_now - timedelta(days=STALE_AFTER_DAYS)
    archive_cutoff = current_now - timedelta(days=ARCHIVE_AFTER_DAYS)

    became_stale = 0
    became_archived = 0
    no_change = 0

    with engine.connect() as conn:
        rows = conn.execute(
            sa.select(
                talents.c.id,
                talents.c.tags,
                talents.c.archived,
                talents.c.updated_at,
            ).where(talents.c.archived.is_(False))
        ).all()

    for row in rows:
        tags = _coerce_tags(row.tags)
        if _is_pinned(tags):
            no_change += 1
            continue

        updated_at = row.updated_at
        if updated_at is None:
            # Defensive: a row with NULL updated_at shouldn't exist
            # (the column is NOT NULL + server_default) but if it
            # does, refuse to transition rather than archive
            # something we can't reason about.
            no_change += 1
            continue

        if updated_at < archive_cutoff:
            became_archived += 1
            if not dry_run:
                new_tags = tags if STALE_TAG in tags else [*tags, STALE_TAG]
                with engine.begin() as conn:
                    conn.execute(
                        talents.update()
                        .where(talents.c.id == row.id)
                        .values(archived=True, tags=new_tags)
                    )
        elif updated_at < stale_cutoff:
            if STALE_TAG in tags:
                # Already marked stale on a prior pass; nothing to do.
                no_change += 1
                continue
            became_stale += 1
            if not dry_run:
                new_tags = [*tags, STALE_TAG]
                with engine.begin() as conn:
                    conn.execute(
                        talents.update()
                        .where(talents.c.id == row.id)
                        .values(tags=new_tags)
                    )
        else:
            no_change += 1

    return {
        "became_stale": became_stale,
        "became_archived": became_archived,
        "no_change": no_change,
    }


# ---------------------------------------------------------------------------
# Org graphs
# ---------------------------------------------------------------------------


def _ensure_lifecycle_tombstone(engine: Engine) -> None:
    """Insert the LIFECYCLE_ARCHIVED_MARKER row if absent.

    `org_graphs.superseded_by` is a self-FK on `org_graphs.id`, and
    SQLite has `PRAGMA foreign_keys=ON` (see `store/db.py`), so
    writing the marker requires a corresponding row to exist. The
    tombstone row carries a distinctive signature so audit queries
    can recognize it as non-real and the orchestrator (which only
    pulls `superseded_by IS NULL`) never returns it from selection.
    Idempotent — inserts only when the row is missing.
    """
    with engine.connect() as conn:
        exists = conn.execute(
            sa.select(sa.func.count()).where(
                org_graphs.c.id == LIFECYCLE_ARCHIVED_MARKER
            )
        ).scalar()
    if exists:
        return
    with engine.begin() as conn:
        conn.execute(
            org_graphs.insert().values(
                id=LIFECYCLE_ARCHIVED_MARKER,
                # Tombstone signature — flagged so audit queries
                # can tell it apart from a real graph.
                task_signature_v2={
                    "embedding": None,
                    "tool_requirements": [],
                    "decision_depth": "tombstone",
                    "output_modality": "tombstone",
                    "lifecycle_tombstone": True,
                },
                runtime_config={"lifecycle_tombstone": True},
                # Self-supersede the tombstone so the
                # orchestrator's `superseded_by IS NULL` filter
                # excludes it from candidate selection.
                superseded_by=LIFECYCLE_ARCHIVED_MARKER,
                revise_reason="lifecycle-archived tombstone (auto-created)",
            )
        )


def demote_graph(
    engine: Engine,
    graph_id: str,
    *,
    reason: str = "demoted: operator excluded this graph from reuse",
) -> bool:
    """v1.5 cycle 6 (Theme D): targeted demote of ONE graph by id.

    The empirical-apply gate records a passing outcome for a kept
    mutant, which makes its graph a live matcher candidate. The
    rollback review flagged that there was NO way to undo a single
    bad-but-kept mutant short of hand-written SQL or a full snapshot
    restore. This excludes one graph from matcher reuse + Thompson
    sampling by pointing its `superseded_by` at the lifecycle
    tombstone (reusing `_ensure_lifecycle_tombstone` so the self-FK is
    satisfied) — the same exclusion the lifecycle archive uses.

    Returns True iff a LIVE row (`superseded_by IS NULL`) was demoted;
    False if the id is unknown or already superseded (idempotent-safe).
    """
    _ensure_lifecycle_tombstone(engine)
    with engine.begin() as conn:
        result = conn.execute(
            org_graphs.update()
            .where(org_graphs.c.id == graph_id)
            .where(org_graphs.c.superseded_by.is_(None))
            .values(
                superseded_by=LIFECYCLE_ARCHIVED_MARKER,
                revise_reason=reason,
            )
        )
        return result.rowcount > 0


def apply_org_graph_transitions(
    engine: Engine,
    *,
    now: datetime | None = None,
    dry_run: bool = False,
) -> dict[str, int]:
    """Walk `org_graphs`; archive old non-superseded rows via the
    `superseded_by = LIFECYCLE_ARCHIVED_MARKER` sentinel.

    The orchestrator's selection query already filters on
    `superseded_by IS NULL`, so writing the sentinel is the
    atomic-swap-compatible way to exclude the row without adding
    a new column.

    Conservative-fail: a row that is the ONLY active candidate for
    its task_signature_v2 is SKIPPED — archiving it would leave the
    matcher with no fallback at that signature.
    """
    current_now = now if now is not None else _utc_now()
    archive_cutoff = current_now - timedelta(days=ARCHIVE_AFTER_DAYS)

    became_archived = 0
    no_change = 0
    refused_last_active = 0

    with engine.connect() as conn:
        candidates = conn.execute(
            sa.select(
                org_graphs.c.id,
                org_graphs.c.task_signature_v2,
                org_graphs.c.signature_prompt_version,
                org_graphs.c.created_at,
            )
            .where(org_graphs.c.superseded_by.is_(None))
            .where(org_graphs.c.created_at < archive_cutoff)
            # Defensive: the tombstone has superseded_by != NULL so
            # this WHERE already excludes it, but be explicit.
            .where(org_graphs.c.id != LIFECYCLE_ARCHIVED_MARKER)
        ).all()

        # Count of active (non-superseded) rows per signature key.
        # We use the JSON cell's identity (str(value)) as the
        # signature key — task_signature_v2 is a small dict and
        # equality at the string level is fine for "is this the
        # only one of its kind" guard.
        #
        # v1.5 DRIFT-2: the grouping key now ALSO includes
        # `signature_prompt_version`. Without that, a post-edit row
        # and a pre-edit row that happen to share `task_signature_v2`
        # would be treated as "the same signature" and the post-edit
        # row could be archived against the pre-edit row's "last
        # active" status (or vice versa). Splitting on version keeps
        # the cohorts separate so the orchestrator's per-cohort
        # `_fetch_candidates` filter is consistent with the lifecycle
        # active-counts guard.
        active_counts: dict[tuple[str, str | None], int] = {}
        all_active = conn.execute(
            sa.select(
                org_graphs.c.task_signature_v2,
                org_graphs.c.signature_prompt_version,
            )
            .where(org_graphs.c.superseded_by.is_(None))
            .where(org_graphs.c.id != LIFECYCLE_ARCHIVED_MARKER)
        ).all()
        for ar in all_active:
            # v1.3-m6 Fix #6.2 (Compounding S2.2): str(dict) is
            # insertion-order-dependent in Python. Two semantically
            # identical task_signature_v2 dicts with different key
            # orders would produce different stringifications, and
            # the active-counts guard would treat them as separate
            # signatures — both archivable, leaving the matcher
            # with zero active candidates. json.dumps(..., sort_keys=
            # True) is canonical regardless of insertion order.
            key = (
                _canonical_signature_key(ar.task_signature_v2),
                ar.signature_prompt_version,
            )
            active_counts[key] = active_counts.get(key, 0) + 1

    # Lazy tombstone creation — only insert when we actually have
    # at least one archivable candidate, AND we're not in dry-run
    # (dry-run must not mutate ANY table, including the tombstone).
    tombstone_ready = False

    for row in candidates:
        sig_key = (
            _canonical_signature_key(row.task_signature_v2),
            row.signature_prompt_version,
        )
        if active_counts.get(sig_key, 0) <= 1:
            # Refuse — archiving this row leaves the matcher with no
            # active candidate at this signature.
            logger.warning(
                "lifecycle: refusing to archive org_graph %s "
                "(only active candidate at signature)",
                row.id,
            )
            refused_last_active += 1
            no_change += 1
            continue

        became_archived += 1
        # Mirror the post-archive count to BOTH paths (mutating +
        # dry-run) so a dry-run pass reports the same number a real
        # pass would actually perform — otherwise we'd "want to
        # archive" both rows in a 2-row group instead of one.
        active_counts[sig_key] = active_counts.get(sig_key, 1) - 1
        if not dry_run:
            if not tombstone_ready:
                _ensure_lifecycle_tombstone(engine)
                tombstone_ready = True
            with engine.begin() as conn:
                conn.execute(
                    org_graphs.update()
                    .where(org_graphs.c.id == row.id)
                    .where(org_graphs.c.superseded_by.is_(None))
                    .values(
                        superseded_by=LIFECYCLE_ARCHIVED_MARKER,
                        revise_reason="lifecycle-archived",
                    )
                )

    return {
        "became_archived": became_archived,
        "no_change": no_change,
        "refused_last_active": refused_last_active,
    }


# ---------------------------------------------------------------------------
# Candidate buffer
# ---------------------------------------------------------------------------


def apply_candidate_expiry(
    engine: Engine,
    *,
    now: datetime | None = None,
    dry_run: bool = False,
) -> dict[str, int]:
    """Flip stale candidate-buffer rows to `expired`.

    Two cohorts with two TTLs:
      - `pending` rows older than CANDIDATE_EXPIRE_AFTER_DAYS (by
        `last_inspected_at` — the promoter bumps it, so this only
        expires candidates the promoter has actually ignored).
      - `review_pending` rows older than
        REVIEW_PENDING_EXPIRE_AFTER_DAYS (by `created_at` — the
        defer transition bumps `last_inspected_at`, so it's an
        unreliable age signal for this cohort; `created_at` is the
        honest total-lifetime bound). v1.3-m6.3.1: the original m6.3
        ship wired review_pending into NO expiry path, so parked
        candidates were immortal.

    Returns `{"topology_expired": N, "talent_expired": M,
    "review_pending_expired": R, "no_change": K}`.
    """
    current_now = now if now is not None else _utc_now()
    expire_cutoff = current_now - timedelta(days=CANDIDATE_EXPIRE_AFTER_DAYS)
    review_cutoff = current_now - timedelta(
        days=REVIEW_PENDING_EXPIRE_AFTER_DAYS
    )

    topology_expired = 0
    talent_expired = 0
    review_pending_expired = 0
    no_change = 0

    with engine.connect() as conn:
        topo_rows = conn.execute(
            sa.select(
                candidate_topology_suggestions.c.id,
                candidate_topology_suggestions.c.last_inspected_at,
            ).where(candidate_topology_suggestions.c.status == STATUS_PENDING)
        ).all()
        talent_rows = conn.execute(
            sa.select(
                candidate_talent_proposals.c.id,
                candidate_talent_proposals.c.last_inspected_at,
            ).where(candidate_talent_proposals.c.status == STATUS_PENDING)
        ).all()
        review_topo_rows = conn.execute(
            sa.select(
                candidate_topology_suggestions.c.id,
                candidate_topology_suggestions.c.created_at,
            ).where(
                candidate_topology_suggestions.c.status
                == STATUS_REVIEW_PENDING
            )
        ).all()
        review_talent_rows = conn.execute(
            sa.select(
                candidate_talent_proposals.c.id,
                candidate_talent_proposals.c.created_at,
            ).where(
                candidate_talent_proposals.c.status == STATUS_REVIEW_PENDING
            )
        ).all()

    for row in topo_rows:
        last_seen = row.last_inspected_at
        if last_seen is not None and last_seen < expire_cutoff:
            topology_expired += 1
            if not dry_run:
                mark_topology_expired(
                    engine, row.id, expected_statuses=(STATUS_PENDING,)
                )
        else:
            no_change += 1

    for row in talent_rows:
        last_seen = row.last_inspected_at
        if last_seen is not None and last_seen < expire_cutoff:
            talent_expired += 1
            if not dry_run:
                mark_talent_expired(
                    engine, row.id, expected_statuses=(STATUS_PENDING,)
                )
        else:
            no_change += 1

    # review_pending cohort: longer TTL, aged by created_at, and the
    # mark is compare-and-set guarded on STATUS_REVIEW_PENDING so a
    # concurrent human approve/reject is never stomped by expiry.
    for row in review_topo_rows:
        created = row.created_at
        if created is not None and created < review_cutoff:
            review_pending_expired += 1
            if not dry_run:
                mark_topology_expired(
                    engine, row.id,
                    expected_statuses=(STATUS_REVIEW_PENDING,),
                )
        else:
            no_change += 1

    for row in review_talent_rows:
        created = row.created_at
        if created is not None and created < review_cutoff:
            review_pending_expired += 1
            if not dry_run:
                mark_talent_expired(
                    engine, row.id,
                    expected_statuses=(STATUS_REVIEW_PENDING,),
                )
        else:
            no_change += 1

    return {
        "topology_expired": topology_expired,
        "talent_expired": talent_expired,
        "review_pending_expired": review_pending_expired,
        "no_change": no_change,
    }


# ---------------------------------------------------------------------------
# Combined entry point
# ---------------------------------------------------------------------------


def apply_all_transitions(
    engine: Engine,
    *,
    now: datetime | None = None,
    dry_run: bool = False,
) -> LifecycleSummary:
    """Run all three pre-passes; return a combined LifecycleSummary.

    This is the ONE function the CLI + future cron call. Order is
    talents → org_graphs → candidate buffer, but no cross-entity
    dependency means the order is observation-equivalent.
    """
    started_at = time.monotonic()

    talent_counts = apply_talent_transitions(engine, now=now, dry_run=dry_run)
    graph_counts = apply_org_graph_transitions(engine, now=now, dry_run=dry_run)
    cand_counts = apply_candidate_expiry(engine, now=now, dry_run=dry_run)

    combined: dict[tuple[str, str], int] = {}
    inspected = 0

    for transition, n in talent_counts.items():
        combined[("talents", transition)] = n
        inspected += n
    for transition, n in graph_counts.items():
        combined[("org_graphs", transition)] = n
        inspected += n
    for transition, n in cand_counts.items():
        # candidate counts cover BOTH buffer tables — we keep them in
        # one bucket so the summary reads cleanly. The per-table
        # split is recoverable from the topology_expired vs
        # talent_expired keys.
        combined[("candidates", transition)] = n
        inspected += n

    wall_time_s = time.monotonic() - started_at
    return LifecycleSummary(
        counts=combined,
        total_inspected=inspected,
        wall_time_s=wall_time_s,
    )


__all__ = [
    "ARCHIVE_AFTER_DAYS",
    "CANDIDATE_EXPIRE_AFTER_DAYS",
    "LIFECYCLE_ARCHIVED_MARKER",
    "LifecycleSummary",
    "PIN_TAGS",
    "REVIEW_PENDING_EXPIRE_AFTER_DAYS",
    "STALE_AFTER_DAYS",
    "STALE_TAG",
    "apply_all_transitions",
    "apply_candidate_expiry",
    "apply_org_graph_transitions",
    "apply_talent_transitions",
    "demote_graph",
]
