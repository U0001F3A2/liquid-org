"""v1.3-m1 — Candidate-buffer tables.

The v1.1-m3 reflector returns TopologySuggestions and the v1.1-m4
inventor returns TalentProposals — pure-function output that
EVAPORATES the moment the caller stops holding it. The hermes-agent
synthesis (`references/hermes_synthesis.md`) exposed this as the
architectural gap that blocks any continuous self-evolution loop.

This module defines the persistent buffer where those suggestions
land. Two tables, one per suggestion class. Both follow the same
shape:

  - Composite identity (id INTEGER autoincrement) for ordering +
    cheap join-back to the run that produced them.
  - `run_id` FK back to `runs.id` so we know WHEN the suggestion
    was generated and can correlate against the outcome data the
    recorder captured for that run.
  - `source` text describing the producer (e.g. "reflector",
    "inventor"). Mirrors the v1.0 M2.1 `model_id` provenance
    pattern: who DECIDED this candidate matters as much as what
    they decided.
  - `prompt_version` + `model_id` columns mirror the v1.0 M2.1
    ClassificationResult + v1.2-m2 PickerDecision provenance
    pattern. Lets us replay a candidate under its original prompt
    if the LATEST prompt body drifts.
  - `status` is the lifecycle state — see _STATUS_VALUES. v1.3-m1
    ships with `pending`/`promoted`/`rejected`/`expired` only;
    additional states (e.g. `under_review`) can be added without
    a migration since SQLite TEXT is permissive.
  - `payload` is the FULL serialized dataclass (to_dict output) as
    JSON. The reflector's TopologySuggestion + the inventor's
    TalentProposal already expose `.to_dict()`. We do NOT split
    every field into its own column because the dataclass shape
    is allowed to evolve under prompt_version control; flattening
    would force a migration on every new field. Cohort queries that
    need a specific field can use JSON1 extraction.
  - `created_at` is provenance + drives the
    archive_after_days lifecycle transition (see v1.3-m3).
  - `last_inspected_at` is bumped by the promoter every time a
    candidate is considered. Drives `active → stale` lifecycle.

Why TWO tables, not one with a `kind` column: TopologySuggestion +
TalentProposal have different downstream consumers, different gates,
and different promotion paths. Forcing them into one table would
require a `WHERE kind = 'X'` everywhere and lose the cohort-analysis
benefit of being able to JOIN on the suggestion type directly. The
storage cost is negligible (both tables are append-mostly + bounded
by the lifecycle).
"""

from __future__ import annotations

import sqlalchemy as sa

from liquid_org.store.db import metadata

# v1.3-m1 schema. Bump when columns change in a way the buffer
# reader can't tolerate (vs adding-a-column which the JSON payload
# absorbs without a schema bump).
CURRENT_SCHEMA_VERSION = 1

# Allowed status values. Enforced at the application layer (we
# don't add a CHECK constraint because SQLite migrations don't
# rewrite check constraints cleanly and we want headroom to add
# new states without a migration).
STATUS_PENDING = "pending"
# v1.3-m6.3: intermediate state between gate-passed and live-merged.
# When `run_promotion_pass(human_review_required=True)`, candidates
# that pass the structural/judge gate land here instead of going
# straight to STATUS_PROMOTED — they wait for an explicit
# `liquid-org-promote approve --id N` (or `reject --id N`) before
# anything mutates live SEED_TALENTS / org_graphs. This is the user-
# picked δ promotion strategy and the deferred enforcement point for
# the inventor-recursion provenance filter (v1.3-m6.2.1 adv review).
STATUS_REVIEW_PENDING = "review_pending"
STATUS_PROMOTED = "promoted"
STATUS_REJECTED = "rejected"
STATUS_EXPIRED = "expired"
_STATUS_VALUES = frozenset(
    {
        STATUS_PENDING,
        STATUS_REVIEW_PENDING,
        STATUS_PROMOTED,
        STATUS_REJECTED,
        STATUS_EXPIRED,
    }
)


candidate_topology_suggestions = sa.Table(
    "candidate_topology_suggestions",
    metadata,
    sa.Column("id", sa.Integer, primary_key=True, autoincrement=True),
    # Soft FK — the runs table is in orgs/schema.py but we don't add
    # an actual ForeignKey constraint here because (a) SQLite FK
    # enforcement is opt-in per connection and (b) candidates can
    # outlive their generating run if the user explicitly preserves
    # them across a runs-table cleanup. Soft string FK preserves the
    # link without the cascading-delete surprise.
    sa.Column("run_id", sa.String(64), nullable=True, index=True),
    sa.Column("source", sa.String(32), nullable=False),
    sa.Column("source_graph_id", sa.String(64), nullable=True, index=True),
    sa.Column("kind", sa.String(32), nullable=False),
    sa.Column("status", sa.String(16), nullable=False, default=STATUS_PENDING),
    sa.Column("confidence", sa.Float, nullable=True),
    sa.Column("prompt_version", sa.String(16), nullable=False),
    sa.Column("model_id", sa.String(64), nullable=False),
    sa.Column("payload", sa.JSON, nullable=False),
    sa.Column("rationale", sa.Text, nullable=True),
    sa.Column("promotion_evidence", sa.JSON, nullable=True),
    sa.Column(
        "created_at",
        sa.DateTime,
        nullable=False,
        server_default=sa.func.now(),
    ),
    sa.Column(
        "last_inspected_at",
        sa.DateTime,
        nullable=False,
        server_default=sa.func.now(),
    ),
    # Compound index on (status, created_at) is the hot path for the
    # promoter: "give me the K oldest pending candidates."
    sa.Index(
        "ix_topology_suggestions_status_created",
        "status",
        "created_at",
    ),
)


candidate_talent_proposals = sa.Table(
    "candidate_talent_proposals",
    metadata,
    sa.Column("id", sa.Integer, primary_key=True, autoincrement=True),
    sa.Column("run_id", sa.String(64), nullable=True, index=True),
    sa.Column("source", sa.String(32), nullable=False),
    sa.Column("proximate_talent_id", sa.String(64), nullable=True, index=True),
    sa.Column("proposed_talent_id_hint", sa.String(64), nullable=True),
    sa.Column("kind", sa.String(32), nullable=False),
    sa.Column("status", sa.String(16), nullable=False, default=STATUS_PENDING),
    sa.Column("confidence", sa.Float, nullable=True),
    sa.Column("prompt_version", sa.String(16), nullable=False),
    sa.Column("model_id", sa.String(64), nullable=False),
    sa.Column("payload", sa.JSON, nullable=False),
    sa.Column("rationale", sa.Text, nullable=True),
    sa.Column("promotion_evidence", sa.JSON, nullable=True),
    sa.Column(
        "created_at",
        sa.DateTime,
        nullable=False,
        server_default=sa.func.now(),
    ),
    sa.Column(
        "last_inspected_at",
        sa.DateTime,
        nullable=False,
        server_default=sa.func.now(),
    ),
    sa.Index(
        "ix_talent_proposals_status_created",
        "status",
        "created_at",
    ),
)


__all__ = [
    "CURRENT_SCHEMA_VERSION",
    "STATUS_EXPIRED",
    "STATUS_PENDING",
    "STATUS_PROMOTED",
    "STATUS_REJECTED",
    "STATUS_REVIEW_PENDING",
    "candidate_talent_proposals",
    "candidate_topology_suggestions",
]


def is_valid_status(status: str) -> bool:
    """Pre-write guard used by the buffer module. Avoids importing
    the buffer module here (would create a cycle)."""
    return status in _STATUS_VALUES
