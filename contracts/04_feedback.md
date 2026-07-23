# Contract 04 — Feedback

Feedback turns a graded run back into store updates.

## Function Signature

```python
def record_outcome(
    org_graph_id: str,
    grader_result: GraderResult,
    *,
    task_class: str,
    org_store: OrgStore,
    talent_pool: TalentPool,
) -> NormalizedOutcome:
    ...
```

This is the **only** path that writes outcome data into either store.

## Algorithm (v0.1)

```
1. normalized = z_score_per_task_class(grader_result, task_class, prior_scores)
2. org_store.update(
       org_graph_id,
       raw_outcome=grader_result.as_dict(),
       outcome_metrics_normalized=normalized,
   )
3. for node in org_graph.nodes:
       talent_pool.append_history(node.talent_id, {
           "task_class": task_class,
           "z_score": normalized[node.node_label],
           "graph_id": org_graph_id,
           "ts": now(),
       })
4. return normalized
```

## Normalization

`z_score_per_task_class` is **user-contributed** at
`liquid_org/feedback/normalize.py`. Required contract:

- Input: a `GraderResult`, a `task_class` string, a list of prior raw
  outcomes in the same task class.
- Output: a dict `{axis_name: z_score_float}`.
- Constraints:
  - Sample stddev (`n-1`), not population.
  - When `n < 3`, return zeros (insufficient data). the design spec §4 forbids
    cross-task comparison without normalization; zeros + a flag is the
    explicit "we don't know yet" signal.
  - z-scores clipped to `[-3, +3]` to limit outlier dominance.

## Invariants

1. **Atomic write.** Either both `raw_outcome` and
   `outcome_metrics_normalized` write, or neither does. No partial state.
2. **performance_history is append-only** (cross-ref contract 01 invariant 3).
3. **task_class strings are stable.** Renaming a class invalidates
   normalization (would need a backfill migration).
4. **No retroactive re-normalization without an audit row.** If we re-z-score
   the historical population, append a new entry per talent rather than
   editing in place.

## Archive Policy (per the design spec §3 W3)

A talent is auto-archived when BOTH:
- It has been called less than 10 times AND
- Its mean z-score across all task classes is in the bottom 50%.

In v0.1 (4 weeks), the archive trigger is unlikely to fire — we record the
policy but expect zero archives. Implementation lives outside this contract
(it's a scheduled job, W3 deliverable).

## Versioning Policy

Same as contract 01. The shape of `outcome_metrics_normalized` JSON is
*not* versioned independently; it tracks the grader output schema, which
tracks the contract revision.

## Open Questions

- **task_class granularity.** v0.1 has one class: `code_refactor`. v0.2
  may split (`code_refactor:python`, `code_refactor:typescript`, …) but
  that's a v0.2 cost. See the design spec §5 risk #4.
- **Confidence intervals** (W3+): currently we report a point z-score.
  At higher N we should also publish a CI; the public evaluation method is documented in
  `references/EVAL_METHODOLOGY.md`.
- **Live memory transfer experiments** (v0.2): if v0.2 attempts live memory
  transfer, feedback must distinguish "this talent did well *because of*
  inherited memory" vs "*despite* it" — currently out of scope.
