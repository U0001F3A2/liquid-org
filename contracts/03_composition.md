# Contract 03 — Composition

Composition turns an incoming task into an executable org graph.

## Function Signature

```python
def compose_org_for_task(
    task: TaskRequest,
    *,
    talent_pool: TalentPool,
    org_store: OrgStore,
    seed_topologies: list[SeedTopology],
    retrieval_threshold: float = 0.0,  # frozen at W3 start
) -> ComposedOrg:
    ...
```

Returns a `ComposedOrg` ready for the runtime to compile. The function is
side-effect-free with respect to the stores (reads only) — feedback writes
happen in contract 04.

## Algorithm (v0.1)

```
1. extract task_signature_v2 from task.description
2. matched_graphs = org_store.retrieve(task_signature_v2, k=3)
3. if matched_graphs and matched_graphs[0].score >= retrieval_threshold:
       return matched_graphs[0].as_composed_org()
   else:
       seed = pick_seed_topology(task_signature_v2, seed_topologies)
       members = llm_pick_talents(seed.slots, talent_pool, task)
       return seed.with_members(members)
```

v0.1 matcher is a **stub** that always returns `[]` (no match). The
`else` branch handles every task. This is decision #3 from the plan;
real matcher lands W2.

## Invariants

1. **Idempotency.** Calling `compose_org_for_task(t, ...)` twice on the same
   inputs (same talent pool snapshot, same store snapshot, same task) returns
   the same `ComposedOrg` (up to a generated id). LLM-pick MUST be seeded.
2. **Determinism conditions.** Determinism is only guaranteed when:
   - `talent_pool` and `org_store` haven't changed.
   - The matcher is deterministic (W1 stub trivially is).
   - The LLM-pick uses `temperature=0` and a fixed seed.
3. **Fallback tree.**
   - If retrieval fails ⇒ LLM-pick from pool + seed topology.
   - If LLM-pick fails (returns no members) ⇒ raise `CompositionFailed`.
     **Never silently substitute a default org** — that hides failures.
4. **No write to stores.** Composition reads. Feedback (contract 04) writes.

## Versioning Policy

The retrieval threshold and seed-topology list are NOT contract-versioned;
they live in `pre_registration.md` (frozen at W3 start) and
`liquid_org/orgs/seeds.py` respectively. Bumping `task_signature_v2` shape
to `v3` would be a breaking change requiring a new contract revision.

## Open Questions

- **Real matcher choice** (W2 decision #1 in plan): Claude-as-matcher
  (no new deps, simplest) vs local all-MiniLM. Schema unchanged either way.
- **Seed topology synthesis** (v0.2): currently we *pick* from a fixed list.
  W3 may add minor mutations (swap a talent within an existing topology).
  Full topology generation is v0.2 territory.
- **Human-in-the-loop fallback** (PRD §1 component 3c): not implemented v0.1.
  A `CompositionFailed` exception is the v0.1 escape hatch.
