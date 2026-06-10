"""Talent Pool table.

A talent is one persisted agent: persona + tools + history. It survives
task boundaries. Only identity + performance_history transfer between tasks;
live conversation memory is task-bounded (memory model commit, contract 01).
"""

from __future__ import annotations

import sqlalchemy as sa

from liquid_org.store.db import metadata

CURRENT_SCHEMA_VERSION = 1

talents = sa.Table(
    "talents",
    metadata,
    sa.Column("id", sa.String(64), primary_key=True),
    sa.Column("persona_prompt", sa.Text, nullable=False),
    sa.Column("tools", sa.JSON, nullable=False),
    sa.Column("langgraph_assistant_id", sa.String(64), nullable=True),
    sa.Column("model_preference", sa.String(64), nullable=False),
    sa.Column("performance_history", sa.JSON, nullable=False),
    sa.Column("tags", sa.JSON, nullable=False),
    sa.Column("archived", sa.Boolean, nullable=False, default=False),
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
    sa.Index("ix_talents_archived", "archived"),
)
