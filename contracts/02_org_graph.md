# Contract 02 — Org Graph

An **org graph** is a past team structure tried on a past task: which talents,
how they were wired, what task signature triggered it, how it scored.

## Schema

Three tables — `org_graphs`, `org_nodes`, `org_edges`. Source of truth is
`liquid_org/orgs/schema.py`.

### `org_graphs`

| Field | Type | Purpose |
|---|---|---|
| `id` | str(64) PK | UUID4. Stable. |
| `task_signature_v2` | JSON | 4-axis signature; see below. |
| `runtime_config` | JSON | Runtime-specific compile knobs (e.g. `{"runtime":"langgraph"}`). |
| `outcome_metrics_normalized` | JSON nullable | z-scores per axis (contract 04). Nullable until graded. |
| `raw_outcome` | JSON nullable | Untransformed grader output. |
| `parent_graph_id` | FK self ref | Lineage for evolution (W3+). Nullable. |
| `schema_version`, `created_at`, `updated_at` | | As contract 01. |

### `task_signature_v2` shape

```json
{
  "embedding": "free text the matcher reads (W2)",
  "tool_requirements": ["pytest", "ruff"],
  "decision_depth": "one-shot | multi-step | debate",
  "output_modality": "code-patch | report | diff+tests"
}
```

**Rule:** the `embedding` axis is one of four. Cosine similarity over
`embedding` alone is **banned** as a retrieval criterion (PRD §3 W1 + §5
risk #2). Matching must fuse all four axes (W2 decision).

### `org_nodes`

| Field | Type | Purpose |
|---|---|---|
| `id` | int PK autoincrement | Surrogate. |
| `graph_id` | FK | Owner graph. Cascade delete. |
| `talent_id` | FK | The talent assigned to this node. |
| `node_label` | str(64) | Human-readable role name (`reader`, `proposer`). Unique within graph. |
| `ordinal` | int | Position in graph (rendering / linear traversal). |

### `org_edges`

| Field | Type | Purpose |
|---|---|---|
| `id` | int PK autoincrement | Surrogate. |
| `graph_id` | FK | Owner graph. Cascade delete. |
| `src_node_label`, `dst_node_label` | str(64) | Endpoints by label, not surrogate id. Labels are stable; surrogate ids aren't. |
| `comm_pattern` | str(64) | `handoff` \| `broadcast` \| `debate` \| `feedback`. |

## Invariants

1. **Cascade delete.** Deleting an `org_graphs` row removes its nodes + edges.
   Talents are NOT deleted — they are pool members, not graph members.
2. **node_label is stable identity inside a graph.** Edges reference labels,
   not surrogate node ids. Renaming a node breaks edges (intentional).
3. **task_signature_v2 is required.** Even on first creation. Use `embedding=""`
   for tasks without yet-extracted text.
4. **raw_outcome and outcome_metrics_normalized fill atomically.** A grader
   that produces partial axes must NOT write a partial `outcome_metrics_normalized`.
5. **parent_graph_id never points back at self.** Evolution creates a new row.

## Versioning Policy

Same as contract 01. Note: the *shape* of `task_signature_v2` JSON is
versioned by its key name (`v2`). A `task_signature_v3` would be a new
column, not an in-place change.

## Open Questions

- **Edge shape, beyond `comm_pattern`.** v0.1 keeps it simple (one string).
  v0.2 may need per-edge config (max-tokens, timeout, retry policy).
- **Seed topologies** (`linear`, `hub-and-spoke`, `debate`): pinned to
  `liquid_org/orgs/seeds.py`.
- **Threshold for "similar enough to retrieve"**: configured by
  `liquid_org.orchestrator.compose_and_run` and evaluated through the
  public methodology in `references/EVAL_METHODOLOGY.md`.
