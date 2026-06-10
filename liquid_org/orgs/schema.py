"""Org Graph Store tables.

An org graph is a past team structure: nodes (talent refs) + edges (comm
patterns) + the task it was tried on + how it scored. Future tasks retrieve
similar past graphs as starting points.

task_signature_v2 JSON shape (4 axes; only one is an embedding):
  {
    "embedding": str | None,             # raw text passed to matcher (W2)
    "tool_requirements": [str],          # e.g. ["pytest", "ruff"]
    "decision_depth": str,               # "one-shot" | "multi-step" | "debate"
    "output_modality": str               # "code-patch" | "report" | "diff+tests"
  }
"""

from __future__ import annotations

import sqlalchemy as sa

from liquid_org.store.db import metadata

CURRENT_SCHEMA_VERSION = 1

org_graphs = sa.Table(
    "org_graphs",
    metadata,
    sa.Column("id", sa.String(64), primary_key=True),
    sa.Column("task_signature_v2", sa.JSON, nullable=False),
    sa.Column("runtime_config", sa.JSON, nullable=False),
    sa.Column("outcome_metrics_normalized", sa.JSON, nullable=True),
    sa.Column("raw_outcome", sa.JSON, nullable=True),
    sa.Column(
        "parent_graph_id",
        sa.String(64),
        sa.ForeignKey("org_graphs.id"),
        nullable=True,
    ),
    # v0.6-B (Revise): when a child graph outperforms this one on raw
    # composite, the recorder points `superseded_by` forward to that child
    # and records why in `revise_reason`. The retrieval pool excludes
    # graphs with `superseded_by IS NOT NULL`, so the matcher never sees
    # parents the project has already improved upon.
    sa.Column(
        "superseded_by",
        sa.String(64),
        sa.ForeignKey("org_graphs.id"),
        nullable=True,
    ),
    sa.Column("revise_reason", sa.Text, nullable=True),
    # v0.6-C (Thompson): Beta-Bernoulli posterior counters. Every child
    # outcome bumps the parent's alpha (child composite ≥ parent) or beta
    # (child composite < parent). The orchestrator samples from
    # Beta(alpha, beta) per row at retrieval time to pick the per-bucket
    # exploration candidate. Beta(1,1) = uniform prior for untouched rows.
    sa.Column(
        "alpha",
        sa.Integer,
        nullable=False,
        default=1,
        server_default=sa.text("1"),
    ),
    sa.Column(
        "beta",
        sa.Integer,
        nullable=False,
        default=1,
        server_default=sa.text("1"),
    ),
    sa.Column(
        "schema_version", sa.Integer, nullable=False, default=CURRENT_SCHEMA_VERSION
    ),
    # v1.5 DRIFT-2: stamp the EXTRACTION_PROMPT fingerprint that produced
    # this row's `task_signature_v2`. Editing the extraction prompt
    # produces semantically different signatures, so rows stamped with
    # different versions are NOT directly comparable in BM25/Pareto/
    # Thompson retrieval or lifecycle dedup. The orchestrator filters
    # `_fetch_candidates` to rows matching the current
    # `SIGNATURE_PROMPT_VERSION` (see
    # `liquid_org.composition.signature.SIGNATURE_PROMPT_VERSION`).
    # Nullable for back-compat: rows persisted before this column
    # existed have NULL here, which the migration back-fills with the
    # sentinel "legacy-pre-v1.5". The env override
    # `LIQUID_ALLOW_LEGACY_SIGNATURES=1` accepts non-matching rows as a
    # filter-starvation escape hatch.
    sa.Column(
        "signature_prompt_version",
        sa.String(32),
        nullable=True,
    ),
    # v1.5 ROLLBACK-1: marks a self-mod graph whose auto-merge was
    # reverted via `scripts/tools/self_mod_revert.py`. A reverted
    # self-mod is a KNOWN-BAD parent — `_fetch_candidates` excludes
    # `reverted IS TRUE` rows so the matcher never resurfaces it as a
    # starting point. Nullable with NULL == "never reverted" (legacy
    # rows + the overwhelming majority of live rows): only an explicit
    # True excludes a row, so the filter treats NULL and False
    # identically (`reverted IS NOT TRUE`). The migration
    # `v15002_org_graph_reverted` back-fills existing rows to False.
    sa.Column(
        "reverted",
        sa.Boolean,
        nullable=True,
        server_default=sa.text("0"),
    ),
    sa.Column(
        "created_at", sa.DateTime, nullable=False, server_default=sa.func.now()
    ),
    sa.Column(
        "updated_at",
        sa.DateTime,
        nullable=False,
        server_default=sa.func.now(),
        onupdate=sa.func.now(),
    ),
    # v0.9 M5.1 (Adv M5 #1 finding #4): the matcher's hot query is
    # `SELECT * FROM org_graphs WHERE superseded_by IS NULL ORDER BY
    # created_at DESC` (see orchestrator._fetch_candidates). Pre-M5.1
    # that did a full table SCAN — at 196 rows already, fine; at the
    # projected 2000+ after M5 dispatches multi-spec dogfoods, the
    # SCAN starts to violate the M6 canary's per-trial latency budget.
    # The composite index covers the WHERE + ORDER BY in one b-tree
    # walk, no SCAN regardless of row count. Cheap insert overhead
    # (~one extra b-tree write per row) for permanent query speedup.
    sa.Index(
        "ix_org_graphs_active_recency",
        "superseded_by",
        "created_at",
    ),
)

org_nodes = sa.Table(
    "org_nodes",
    metadata,
    sa.Column("id", sa.Integer, primary_key=True, autoincrement=True),
    sa.Column(
        "graph_id",
        sa.String(64),
        sa.ForeignKey("org_graphs.id", ondelete="CASCADE"),
        nullable=False,
    ),
    sa.Column(
        "talent_id",
        sa.String(64),
        sa.ForeignKey("talents.id"),
        nullable=False,
    ),
    sa.Column("node_label", sa.String(64), nullable=False),
    sa.Column("ordinal", sa.Integer, nullable=False),
    sa.UniqueConstraint("graph_id", "node_label", name="uq_org_node_label_per_graph"),
)

org_edges = sa.Table(
    "org_edges",
    metadata,
    sa.Column("id", sa.Integer, primary_key=True, autoincrement=True),
    sa.Column(
        "graph_id",
        sa.String(64),
        sa.ForeignKey("org_graphs.id", ondelete="CASCADE"),
        nullable=False,
    ),
    sa.Column("src_node_label", sa.String(64), nullable=False),
    sa.Column("dst_node_label", sa.String(64), nullable=False),
    # 'handoff' | 'broadcast' | 'debate' | 'feedback'
    sa.Column("comm_pattern", sa.String(64), nullable=False),
)


# v0.9 M6.2 (Adv M6 #3 #1 drift + #3 + #4 anti-overfit findings):
# `runs` table tracks each `scripts/real_repo_dogfood.py` invocation
# so the system can distinguish:
#   - "this row came from a run that COMPLETED" (safe to use in prior
#     pools)
#   - "this row came from a run that was BREAKER-ABORTED" (the run
#     produced partial trials; the row IS real data but the
#     distribution it sits in is biased toward early-REGISTRY specs)
#   - "this run was attempted at time T but produced zero rows
#     because every trial hit infra failure" (the AND-quorum needs
#     to see this so a sustained infra outage doesn't permanently
#     halt the loop on `no rows yet`)
#
# Per-trial association lives in `raw_outcome.run_id` (via M5-A's
# extra_metadata pipe) so we don't need a schema migration on
# org_graphs. The `runs` table is NEW — `create_all` picks it up
# on first invocation in any environment.
runs = sa.Table(
    "runs",
    metadata,
    sa.Column("id", sa.String(64), primary_key=True),
    # The script that invoked the run (e.g. 'real_repo_dogfood'). Used
    # by quorum / drift queries to filter by stream.
    sa.Column("source_script", sa.String(64), nullable=False),
    sa.Column("started_at", sa.DateTime, nullable=False, server_default=sa.func.now()),
    # ended_at + completed populate on graceful exit OR breaker abort.
    # If they're both NULL, the run is either in-flight OR was killed
    # by an external signal (Ctrl-C, SIGKILL, OOM). The recovery story
    # for those "orphan" runs is M6.2 deferred — operator manually
    # marks them via a future `scripts/mark_run_aborted.py`.
    sa.Column("ended_at", sa.DateTime, nullable=True),
    # True = ran to completion (all trials attempted, regardless of
    # individual pass/fail). False = the M6 circuit-breaker fired
    # partway through. NULL = still running OR orphaned.
    sa.Column("completed", sa.Boolean, nullable=True),
    # abort_reason carries the breaker's diagnostic when completed=False
    # (e.g. "circuit-breaker: 3 consecutive bootstrap errors"). NULL on
    # successful runs.
    sa.Column("abort_reason", sa.Text, nullable=True),
    # abort_class is the infra-error class tag (one of "bootstrap" /
    # "grader-infra" / "db-lock" / "model-output" / "auth" / ...). Used
    # by the per-class --allow-stale-external override to skip a class
    # that's known to be broken.
    sa.Column("abort_class", sa.String(64), nullable=True),
    # How many trials the run ATTEMPTED (whether they succeeded or
    # not). Combined with len(results) at end-of-run, this lets the
    # operator see the success/attempt ratio without recomputing.
    sa.Column("trials_attempted", sa.Integer, nullable=False, default=0),
    sa.Column("trials_succeeded", sa.Integer, nullable=False, default=0),
)
