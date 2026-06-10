# Contract 01 — Talent

A **talent** is one persisted agent. It survives task boundaries.

## Schema

Mirrors `liquid_org/talents/schema.py`. Source of truth is the SQLA Core
table; this document explains *why* each field exists.

| Field | Type | Purpose |
|---|---|---|
| `id` | str(64) PK | Stable identity. UUID4. Never reused after `archived`. |
| `persona_prompt` | text | The system prompt. The atom of what this talent is *good at*. |
| `tools` | JSON list | Names of tools the talent may call. Resolved at runtime. |
| `langgraph_assistant_id` | str(64) nullable | LangGraph Platform Assistant id once W2 binds it. Nullable in W1. |
| `model_preference` | str(64) | Preferred model id (e.g. `claude-sonnet-4-6`). |
| `performance_history` | JSON list | Append-only z-scores per task class. See contract 04. |
| `tags` | JSON list | Discovery hints. Free-form; reserved tags: `seed`, `archived`. |
| `archived` | bool | True ⇒ retrieval excludes by default. Never hard-deleted. |
| `schema_version` | int | Bumped on any breaking field change. |
| `created_at` / `updated_at` | datetime | Server defaults. |

## Invariants

1. **Identity stability.** `id` is immutable. Editing `persona_prompt` or
   `tools` does NOT mint a new id — version-then-supersede is *not* the
   pattern here; talents are mutable carriers of identity. Versioning of
   *behavior* lives in LangGraph Assistants (W2), not here.
2. **Archive ≠ delete.** Archived talents stay in the table for replayability
   (success criterion 4 in proposal.md §4). Retrieval filters them out by
   default; replay is the only allowed reverse-path.
3. **performance_history is append-only.** Past z-scores are never rewritten.
   If we recompute, we append a new entry with `recomputed_at`.
4. **No live memory transfer.** See *Memory Model Commit* below.

## Memory Model Commit (load-bearing for v0.1)

`liquid-org`'s hypothesis 2 (talent pool thickens over time) requires careful
thinking about what "talent survives" means. The v0.1 commit:

- **Transferred across tasks:** `id`, `persona_prompt`, `tools`,
  `performance_history`, `tags`. These are the talent's *identity + reputation*.
- **NOT transferred across tasks:** conversation history, intermediate
  reasoning state, tool-call traces. These are stored in the LangGraph
  thread checkpoint and live only as long as that thread.
- **Why:** mixing live memory across tasks introduces cross-contamination
  (talent learns one task's context, applies it incorrectly to next) and
  reproducibility issues. v0.2 may revisit, but the v0.1 dogfood explicitly
  stays narrow.

## Versioning Policy

Bump `schema_version` (the row-level integer) when:
- A new required field is added (existing rows backfilled with a default).
- An existing field's semantics change (e.g. `tags` becomes structured).

Do NOT bump for:
- New nullable fields.
- Index additions.
- Description-only edits.

Alembic migration is required for any column-level change (see
`liquid_org/store/migrations/`). Batch mode is on for SQLite.

## Open Questions

- The 7 seed personas (`code-reader`, `refactor-proposer`, …): see
  `liquid_org/talents/seeds.py` — user-contribution checkpoint.
- v0.2: should `langgraph_assistant_id` become required once W2 binds all
  talents? Currently nullable to support pre-binding inserts.
