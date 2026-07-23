"""Seed org topologies.

Three starting-point team shapes the composition layer picks from when
retrieval doesn't return a match (contract 03 §Algorithm).

Each topology declares slots (named node labels + role hints) and edges
(communication patterns). Members are filled at compose time from the
talent pool. Member assignment policy is on the composition layer, not here.

Seed topologies are intentionally simple in v0.1 — graph rewriting and
generative topology synthesis is v0.2 (the design spec §5 risk #9).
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

# v1.1 (user-direction "max diversity") — analysis-shaped
# topologies for finance / on-chain / market-structure tasks.
# The existing 3 topologies were code-refactor-shaped (single
# producer + reviewers). Analysis tasks need:
#   - PARALLEL data-gathering then ONE synthesizer
#   - ADVERSARIAL devil's-advocate + thesis defender + judge
# These map to Mintzberg's "adhocracy" + contract-net patterns
# the research surfaced. They DON'T replace LINEAR/HUB/DEBATE —
# they EXTEND the seed catalog so the mutator + composer have
# more starting shapes.

PARALLEL_FAN_IN = SeedTopology(
    name="parallel-fan-in",
    description="N parallel analysts feed one aggregator. Good when "
    "the task needs multiple independent perspectives synthesized "
    "into one verdict — e.g. chart + fundamentals + on-chain + risk "
    "→ alpha thesis. Analysts don't see each other's output; the "
    "aggregator does the cross-referencing. Mitigates groupthink.",
    slots=(
        SeedSlot("data", "data-fetcher"),
        SeedSlot("chart", "chart-analyst"),
        SeedSlot("fundamentals", "fundamentals-analyst"),
        SeedSlot("on_chain", "on-chain-indexer"),
        SeedSlot("risk", "risk-modeler"),
        SeedSlot("aggregator", "alpha-aggregator"),
    ),
    edges=(
        # data fans out to every analyst (broadcast)
        SeedEdge("data", "chart", "broadcast"),
        SeedEdge("data", "fundamentals", "broadcast"),
        SeedEdge("data", "on_chain", "broadcast"),
        SeedEdge("data", "risk", "broadcast"),
        # analysts fan in to aggregator (handoff)
        SeedEdge("chart", "aggregator", "handoff"),
        SeedEdge("fundamentals", "aggregator", "handoff"),
        SeedEdge("on_chain", "aggregator", "handoff"),
        SeedEdge("risk", "aggregator", "handoff"),
    ),
)

ADVERSARIAL_TRIANGLE = SeedTopology(
    name="adversarial-triangle",
    description="Thesis defender + devil's advocate + judge. Good when "
    "the answer is genuinely contested (alpha calls, framework "
    "design tradeoffs, narrative-driven assets). The two analysts "
    "argue opposite cases under the same evidence; the judge "
    "synthesizes a verdict that includes the strongest opposing "
    "point as a known unknown. Distinct from DEBATE: the judge is "
    "not the planner — it's an external arbitrator.",
    slots=(
        SeedSlot("defender", "fundamentals-analyst"),
        SeedSlot("skeptic", "risk-modeler"),
        SeedSlot("judge", "alpha-aggregator"),
    ),
    edges=(
        SeedEdge("defender", "skeptic", "debate"),
        SeedEdge("skeptic", "defender", "debate"),
        SeedEdge("defender", "judge", "handoff"),
        SeedEdge("skeptic", "judge", "handoff"),
    ),
)


SEED_TOPOLOGIES: tuple[SeedTopology, ...] = (
    LINEAR,
    HUB_AND_SPOKE,
    DEBATE,
    PARALLEL_FAN_IN,
    ADVERSARIAL_TRIANGLE,
)


# ---------------------------------------------------------------------------
# v1.5 (self-dev) — topology (de)serialization
#
# Until v1.5, a composed graph persisted only its topology NAME
# (runtime_config.topology) and reuse resolved that name against the
# frozen SEED_TOPOLOGIES tuple. That made machine-MUTATED topologies
# unreusable: a mutant named e.g. "linear~edge:reader->proposer=feedback"
# isn't in the tuple, so the reuse path dropped it and the system
# "forgot" every mutation. These serializers let a graph persist its
# FULL structure (slots+edges) so any topology — seed or mutant —
# rehydrates regardless of whether its name is known in code.
# ---------------------------------------------------------------------------


def topology_to_dict(topology: SeedTopology) -> dict:
    """Serialize a SeedTopology to a JSON-safe dict (for the
    runtime_config column). Round-trips with `topology_from_dict`."""
    return {
        "name": topology.name,
        "description": topology.description,
        "slots": [
            {"label": s.label, "role_hint": s.role_hint}
            for s in topology.slots
        ],
        "edges": [
            {"src": e.src, "dst": e.dst, "pattern": e.pattern}
            for e in topology.edges
        ],
    }


def topology_from_dict(data: dict) -> SeedTopology:
    """Reconstruct a SeedTopology from a `topology_to_dict` payload.

    Raises KeyError/TypeError on a malformed payload — callers that
    treat absence/corruption as "skip this graph" (the reuse
    drift-guard) should catch and fall back rather than propagate.
    """
    return SeedTopology(
        name=data["name"],
        description=data.get("description", ""),
        slots=tuple(
            SeedSlot(label=s["label"], role_hint=s["role_hint"])
            for s in data["slots"]
        ),
        edges=tuple(
            SeedEdge(src=e["src"], dst=e["dst"], pattern=e["pattern"])
            for e in data["edges"]
        ),
    )
