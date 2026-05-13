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
    sa.Column(
        "schema_version", sa.Integer, nullable=False, default=CURRENT_SCHEMA_VERSION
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
