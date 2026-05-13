# Pre-Registration — liquid-org v0.1 Dogfood Metrics

> **🔒 FREEZE AT W3 DAY 1. NO EDITS AFTER.**
>
> This document fixes the success criteria *before* we see any results.
> Editing it after dogfood has begun is p-hacking. If a metric here turns
> out to be wrong, document the lesson in `proposal.md` §5 risks for v0.2 —
> do not silently update this file.

Status: **SKELETON (W1 Day 6 draft).** Final values land at W3 Day 1.

---

## Primary metric — Retrieval Lift

**H₁:** retrieval-ON mode produces higher mean composite score than
retrieval-OFF mode on the same task set.

**H₀:** retrieval makes no difference vs random selection from the seed
topology pool.

### Protocol
- Task set: **5+ refactor tasks** drawn from `tasks/refactor/` (W3 frozen).
- Modes: `retrieval=on` and `retrieval=off` (random seed topology + random
  talent picks).
- Trials per mode per task: **N = 5**.
- Random seed per (task, mode, trial) is recorded for replayability.

### Statistic
- Composite score per trial: weighted mean of normalized z-scores across
  the three available axes — `ruff_ok`, `pytest_ok`, `ast_validation_passrate`.
- Weights: **TBD W3 Day 1** (skeleton placeholder: equal weights `[1/3, 1/3, 1/3]`).
- Test: paired Student t-test across the task set (each task is a pair:
  ON mean over 5 trials vs OFF mean over 5 trials).
- **Significance threshold: p < 0.10**.
- Direction: one-tailed (ON > OFF).

### Pass criterion
Reject H₀ at p < 0.10 with effect direction ON > OFF.

---

## Secondary metric — Composition Completeness

**Definition:** fraction of dogfood tasks completed without any human edit
of the composed org graph (no manual node swap, no manual edge rewire, no
manual talent injection).

**Pass criterion:** ≥ 80% of dogfood tasks complete with zero human graph
edits.

**Counting rule:** if a task fails composition (`CompositionFailed` from
contract 03), it counts against the rate. If a task succeeds composition
but the *run* fails for non-composition reasons (e.g. ruff config issue),
it does not count against this metric.

---

## Tertiary metric — Replayability

**Definition:** picking any one past task at random, re-running it with
the same `talent_id` and `org_graph_id` produces a composite z-score
within |Δ| < 1.0 of the original.

**Pass criterion:** ≥ 80% of replayed runs satisfy |Δ| < 1.0.

**Counting rule:** at least 3 random replays at end of W4.

---

## Reference / informational only — Pool Usage Distribution

Gini coefficient of talent invocation count compared to a random-pick
simulation over the same task set.

**Not a pass criterion** — sampling-artifact risk too high at N=5. Reported
for qualitative inspection only.

---

## Statistical Power Note

N=5 trials × 5 tasks = 25 paired observations is *modest* power. Detectable
effect size at p<0.10 is roughly Cohen's d ≈ 0.7 (large effect). Smaller
effects will not register and will look like null results. This is
**deliberate** — v0.1 is asking "does retrieval matter *a lot*?", not
"does it matter *at all*?". If the answer is "subtle effect, more N
needed", that is itself a finding.

---

## What is OUT of scope for v0.1 metrics

- Cross-domain transfer (quant / writing): v0.2.
- Live-memory-transfer ablations: out, per contract 01 memory commit.
- LLM-judge subjective quality scoring: explicitly demoted to assistant
  signal only; never a primary metric.
- Cost-per-task economic analysis: not a v0.1 criterion (PRD §5 mentions
  $200–500 budget as a resource line, not a scored axis).

---

## Edit log

W1 Day 6: skeleton drafted. **Frozen at W3 Day 1 — see top of file.**
