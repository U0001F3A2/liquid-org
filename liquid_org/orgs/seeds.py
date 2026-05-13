"""Seed org topologies.

Three starting-point team shapes the composition layer picks from when
retrieval doesn't return a match (contract 03 §Algorithm).

Each topology declares slots (named node labels + role hints) and edges
(communication patterns). Members are filled at compose time from the
talent pool. Member assignment policy is on the composition layer, not here.

Seed topologies are intentionally simple in v0.1 — graph rewriting and
generative topology synthesis is v0.2 (PRD §5 risk #9).
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class SeedSlot:
    label: str  # stable node_label inside the org graph
    role_hint: str  # what role to look for in the talent pool


@dataclass(frozen=True)
class SeedEdge:
    src: str
    dst: str
    pattern: str  # 'handoff' | 'broadcast' | 'debate' | 'feedback'


@dataclass(frozen=True)
class SeedTopology:
    name: str
    description: str
    slots: tuple[SeedSlot, ...]
    edges: tuple[SeedEdge, ...]


LINEAR = SeedTopology(
    name="linear",
    description="reader -> proposer -> test-runner -> lint-auditor. "
    "Single-pass refactor pipeline; good when the task is well-defined "
    "and reviews are cheap.",
    slots=(
        SeedSlot("reader", "code-reader"),
        SeedSlot("proposer", "refactor-proposer"),
        SeedSlot("runner", "test-runner"),
        SeedSlot("auditor", "lint-auditor"),
    ),
    edges=(
        SeedEdge("reader", "proposer", "handoff"),
        SeedEdge("proposer", "runner", "handoff"),
        SeedEdge("runner", "auditor", "handoff"),
    ),
)

HUB_AND_SPOKE = SeedTopology(
    name="hub-and-spoke",
    description="planner at the hub, spokes for each specialist. "
    "Good when the task needs coordination across multiple concerns.",
    slots=(
        SeedSlot("planner", "planner"),
        SeedSlot("reader", "code-reader"),
        SeedSlot("proposer", "refactor-proposer"),
        SeedSlot("runner", "test-runner"),
        SeedSlot("auditor", "lint-auditor"),
    ),
    edges=(
        SeedEdge("planner", "reader", "handoff"),
        SeedEdge("planner", "proposer", "handoff"),
        SeedEdge("planner", "runner", "handoff"),
        SeedEdge("planner", "auditor", "handoff"),
        SeedEdge("reader", "planner", "feedback"),
        SeedEdge("proposer", "planner", "feedback"),
        SeedEdge("runner", "planner", "feedback"),
        SeedEdge("auditor", "planner", "feedback"),
    ),
)

DEBATE = SeedTopology(
    name="debate",
    description="proposer and auditor argue; planner adjudicates. "
    "Good when the right refactor is non-obvious and tradeoffs matter.",
    slots=(
        SeedSlot("proposer", "refactor-proposer"),
        SeedSlot("auditor", "lint-auditor"),
        SeedSlot("planner", "planner"),
    ),
    edges=(
        SeedEdge("proposer", "auditor", "debate"),
        SeedEdge("auditor", "proposer", "debate"),
        SeedEdge("planner", "proposer", "feedback"),
        SeedEdge("planner", "auditor", "feedback"),
    ),
)

SEED_TOPOLOGIES: tuple[SeedTopology, ...] = (LINEAR, HUB_AND_SPOKE, DEBATE)
