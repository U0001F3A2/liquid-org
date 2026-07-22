"""End-to-end composition + run.

`compose_and_run(task_description, engine, ...)` is the v0.1 product surface:
extract signature → fetch candidates from store → (if match >= threshold,
reuse that graph's exact topology+members; else pick a fresh seed shape from
the signature, assign members from pool) → compile → run → persist the new
org graph with parent_graph_id when reused.

This wires axes 1, 2, and 3 of the "liquid" design:
  axis 1: which talent fills which slot (member assignment)
  axis 2: which past org instance gets reused (matched-graph retrieval)
  axis 3: which seed shape suits this task (decision_depth -> topology)

Axis 4 (generative shape synthesis) is v0.2.

Outcome recording is separate (see `feedback/recorder.py`).
"""

from __future__ import annotations

import uuid
from collections.abc import Callable
from random import Random

import sqlalchemy as sa
from sqlalchemy.engine import Engine

from liquid_org.composition.llm import (
    LLMCaller,
    ModelFallbackCaller,
    build_default_fallback_chain,
)
from liquid_org.composition.matcher import OrgGraphCandidate, match_signature
from liquid_org.composition.signature import TaskSignature, extract_signature
from liquid_org.orgs.schema import org_edges, org_graphs, org_nodes
from liquid_org.orgs.seeds import HUB_AND_SPOKE, LINEAR, SeedTopology
from liquid_org.runtime.compiler import (
    compile_org,
    make_initial_state_for,
)
from liquid_org.talents.schema import talents
from liquid_org.talents.seeds import TalentSeed

LLMFactory = Callable[[TalentSeed], LLMCaller]

# Topology lookup for axis-2 reuse: matched graphs store their topology name
# in runtime_config.topology, so we need to resolve it back to a SeedTopology
# object the compiler can consume.
_TOPOLOGY_BY_NAME: dict[str, SeedTopology] = {
    LINEAR.name: LINEAR,
    HUB_AND_SPOKE.name: HUB_AND_SPOKE,
}


def default_llm_factory(talent: TalentSeed) -> LLMCaller:
    """Production factory: each talent gets a fallback chain anchored at its
    preferred model, falling through to Sonnet, then Haiku.

    Rationale: Claude.ai OAuth tokens often have tier-restricted access to
    Sonnet/Opus (e.g., Max subscription with daily caps). Haiku is the
    always-available safety net. API-key users with full access still get
    their preferred model on the first attempt — the fallback is a no-op
    for them.
    """
    chain = build_default_fallback_chain(talent["model_preference"])
    return ModelFallbackCaller(chain)


def _load_talent_pool(engine: Engine) -> list[TalentSeed]:
    with engine.begin() as conn:
        rows = conn.execute(
            sa.select(talents)
            .where(talents.c.archived.is_(False))
            .order_by(talents.c.id)
        ).all()
    return [
        TalentSeed(
            id=r.id,
            persona_prompt=r.persona_prompt,
            tools=r.tools,
            model_preference=r.model_preference,
            tags=r.tags,
        )
        for r in rows
    ]


def _fetch_candidates(
    engine: Engine, *, candidate_graph_ids: set[str] | None = None
) -> list[OrgGraphCandidate]:
    if candidate_graph_ids is not None and not candidate_graph_ids:
        return []
    with engine.begin() as conn:
        query = sa.select(org_graphs)
        if candidate_graph_ids is not None:
            query = query.where(org_graphs.c.id.in_(candidate_graph_ids))
        rows = conn.execute(query).all()
    out: list[OrgGraphCandidate] = []
    for r in rows:
        composite = None
        if r.outcome_metrics_normalized:
            composite = r.outcome_metrics_normalized.get("composite")
        out.append(
            OrgGraphCandidate(
                graph_id=r.id,
                signature=r.task_signature_v2,
                outcome_z_score=composite,
            )
        )
    return out


def _assign_members(
    topology: SeedTopology,
    pool: list[TalentSeed],
    *,
    rng: Random | None = None,
) -> dict[str, TalentSeed]:
    if rng is not None:
        if len(pool) < len(topology.slots):
            raise ValueError(
                f"talent pool has {len(pool)} members but topology "
                f"{topology.name!r} needs {len(topology.slots)} unique members"
            )
        stable_pool = sorted(pool, key=lambda talent: talent["id"])
        return {
            slot.label: talent
            for slot, talent in zip(
                topology.slots, rng.sample(stable_pool, len(topology.slots))
            )
        }

    by_role = {seed["id"].removeprefix("t-"): seed for seed in pool}
    members: dict[str, TalentSeed] = {}
    for slot in topology.slots:
        match = by_role.get(slot.role_hint)
        if match is None:
            raise ValueError(
                f"talent pool has no member for role {slot.role_hint!r} "
                f"(slot {slot.label!r} in topology {topology.name!r}). "
                f"Available roles: {sorted(by_role.keys())}"
            )
        members[slot.label] = match
    return members


def _pick_seed_topology(
    signature: TaskSignature, *, rng: Random | None = None
) -> SeedTopology:
    """Axis 3: choose a starting topology from the signature's decision depth.

      one-shot   -> LINEAR (sequential pipeline, no coordinator)
      multi-step -> HUB_AND_SPOKE (planner coordinates specialists)
      debate     -> HUB_AND_SPOKE (DEBATE compiler is v0.2; fallback for now)
    """
    if rng is not None:
        # DEBATE is deliberately excluded until it has a compiler. A baseline
        # trial must always be runnable; selecting a known-unrunnable shape
        # would measure a harness fault rather than a composition choice.
        return rng.choice((LINEAR, HUB_AND_SPOKE))

    depth = signature.get("decision_depth", "multi-step")
    if depth == "one-shot":
        return LINEAR
    # multi-step and debate both use HUB until DEBATE compiler exists
    return HUB_AND_SPOKE


def _load_reusable_graph(
    engine: Engine,
    graph_id: str,
    pool: list[TalentSeed],
) -> tuple[SeedTopology, dict[str, TalentSeed]] | None:
    """Axis 2: hydrate a past org graph's exact topology + member assignments.

    Returns None (and logs nothing — caller handles the fallback) if:
      - the topology name is unknown to the current code (e.g. matched a
        graph that used DEBATE before that compiler existed);
      - any member talent_id has been archived or removed from the pool.

    Returning None on these conditions is the right call: the matched graph
    can't be reconstructed faithfully, and silently substituting a different
    talent or topology would corrupt the evolution signal.
    """
    with engine.connect() as conn:
        graph = conn.execute(
            sa.select(org_graphs).where(org_graphs.c.id == graph_id)
        ).one_or_none()
        if graph is None:
            return None
        node_rows = conn.execute(
            sa.select(org_nodes.c.node_label, org_nodes.c.talent_id).where(
                org_nodes.c.graph_id == graph_id
            )
        ).all()

    topology_name = (graph.runtime_config or {}).get("topology")
    topology = _TOPOLOGY_BY_NAME.get(topology_name)
    if topology is None:
        return None

    by_id = {t["id"]: t for t in pool}
    members: dict[str, TalentSeed] = {}
    for nrow in node_rows:
        talent = by_id.get(nrow.talent_id)
        if talent is None:
            return None  # member archived/missing -> cannot faithfully reuse
        members[nrow.node_label] = talent

    # Sanity: every slot in the topology must have a member.
    if {s.label for s in topology.slots} - members.keys():
        return None

    return topology, members


def _persist_new_graph(
    engine: Engine,
    graph_id: str,
    signature: TaskSignature,
    topology: SeedTopology,
    members: dict[str, TalentSeed],
    *,
    parent_graph_id: str | None = None,
    composition_metadata: dict | None = None,
) -> None:
    runtime_config = {"runtime": "langgraph", "topology": topology.name}
    if composition_metadata:
        runtime_config["composition"] = composition_metadata
    with engine.begin() as conn:
        conn.execute(
            org_graphs.insert().values(
                id=graph_id,
                task_signature_v2=dict(signature),
                runtime_config=runtime_config,
                parent_graph_id=parent_graph_id,
            )
        )
        for ordinal, slot in enumerate(topology.slots):
            conn.execute(
                org_nodes.insert().values(
                    graph_id=graph_id,
                    talent_id=members[slot.label]["id"],
                    node_label=slot.label,
                    ordinal=ordinal,
                )
            )
        for edge in topology.edges:
            conn.execute(
                org_edges.insert().values(
                    graph_id=graph_id,
                    src_node_label=edge.src,
                    dst_node_label=edge.dst,
                    comm_pattern=edge.pattern,
                )
            )


def compose_and_run(
    task_description: str,
    *,
    engine: Engine,
    llm_factory: LLMFactory | None = None,
    signature_client: LLMCaller | None = None,
    matcher_client: LLMCaller | None = None,
    retrieval_threshold: float = 0.7,
    retrieval_enabled: bool = True,
    random_baseline: bool = False,
    random_seed: int | None = None,
    trial_metadata: dict | None = None,
    candidate_graph_ids: set[str] | None = None,
    warmup_corpus_id: str | None = None,
) -> tuple[str, dict, TaskSignature]:
    """Compose an org for `task_description`, run it, and persist the new graph.

    Returns: (org_graph_id, final_state, signature)

    When `retrieval_enabled=True` (default), the matcher is consulted and a
    high-score match (>= retrieval_threshold) triggers axis-2 reuse: the
    matched graph's exact topology and member assignments are loaded, and
    the new graph's parent_graph_id points back for lineage.

    When `random_baseline=True`, retrieval must be disabled and `random_seed`
    is required. A local PRNG then chooses one runnable seed topology and
    unique talents, making the dogfood OFF arm reproducible and genuinely
    random rather than a deterministic signature-based fallback.

    `candidate_graph_ids`, when provided, freezes retrieval to that explicit
    historical corpus. The dogfood harness uses this to prevent either arm of
    an experiment from becoming evidence for the other as trials progress.
    """
    if random_baseline and retrieval_enabled:
        raise ValueError("random_baseline requires retrieval_enabled=False")
    if random_baseline and random_seed is None:
        raise ValueError("random_baseline requires a recorded random_seed")

    factory = llm_factory or default_llm_factory
    signature = extract_signature(task_description, client=signature_client)

    candidates = (
        _fetch_candidates(engine, candidate_graph_ids=candidate_graph_ids)
        if retrieval_enabled
        else []
    )
    matches = (
        match_signature(signature, candidates, client=matcher_client)
        if candidates
        else []
    )

    pool = _load_talent_pool(engine)

    reused_from: str | None = None
    topology_and_members: tuple[SeedTopology, dict[str, TalentSeed]] | None = None
    if matches and matches[0].score >= retrieval_threshold:
        topology_and_members = _load_reusable_graph(
            engine, matches[0].graph_id, pool
        )
        if topology_and_members is not None:
            reused_from = matches[0].graph_id

    baseline_rng = Random(random_seed) if random_baseline else None
    if topology_and_members is None:
        topology = _pick_seed_topology(signature, rng=baseline_rng)
        members = _assign_members(topology, pool, rng=baseline_rng)
    else:
        topology, members = topology_and_members

    callers = {member["id"]: factory(member) for member in members.values()}
    app = compile_org(topology, members, callers)
    final_state = app.invoke(make_initial_state_for(topology, task_description))

    graph_id = f"g-{uuid.uuid4().hex[:12]}"
    _persist_new_graph(
        engine,
        graph_id,
        signature,
        topology,
        members,
        parent_graph_id=reused_from,
        composition_metadata={
            "selection": (
                "random-baseline"
                if random_baseline
                else ("retrieved" if reused_from else "signature-seed")
            ),
            "random_seed": random_seed,
            "trial": dict(trial_metadata or {}),
            "corpus": (
                {"role": "warmup", "id": warmup_corpus_id}
                if warmup_corpus_id is not None
                else None
            ),
        },
    )

    return graph_id, final_state, signature
