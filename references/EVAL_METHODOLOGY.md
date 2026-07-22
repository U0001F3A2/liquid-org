# Evaluation Methodology — The "Evaluation Valley" Problem

Working notes from the literature on **how to design tasks that produce
measurable lift** for retrieval/composition mechanisms. Triggered by the
v0.3 dogfood result: zero retrieval lift across 8 tasks at N=5, with the
task set bimodal (ceiling or floor, no variance band).

**Snapshot date:** 2026-05-14.

---

## The pattern we hit, in one sentence

Retrieval mechanisms can only show measurable lift when the OFF-baseline
*sometimes fails*. When OFF-baseline is at ceiling (all trials succeed),
there's nothing for retrieval to add; when at floor (all trials fail),
retrieval has no winning past structure to reuse. **The middle band —
30-70% baseline success — is the experimental zone.**

---

## What the literature calls this

Multiple names for closely-related phenomena:

- **Benchmark saturation** — frontier models converge to ~99%; benchmark
  loses discriminative power.
- **Ceiling/floor effects** — normalized gain metrics become meaningless
  when baseline is already at 100% or 0%.
- **Bimodal task distribution** — insufficient tasks in the discrimination
  zone; most tasks are trivial or impossible.
- **Evaluation valley** — informal name for the gap between the two modes.

**Key papers:**
- [When AI Benchmarks Plateau (arXiv:2602.16763)](https://arxiv.org/abs/2602.16763) — systematic study of saturation.
- [Efficient Benchmarking of AI Agents (arXiv:2603.23749)](https://arxiv.org/abs/2603.23749) — formal proof that the 30-70% pass-rate slice maintains rank fidelity while reducing benchmark size 44-70%.
- [Lost in Benchmarks? IRT for LLM Benchmarking (arXiv:2505.15055)](https://arxiv.org/abs/2505.15055) — Rasch/IRT models for (model, task) pass-probability prediction; AUC-ROC 0.83.
- [Agent Psychometrics (arXiv:2604.00594)](https://arxiv.org/abs/2604.00594) — separates LLM ability from scaffold ability via IRT decomposition.

---

## How other benchmarks address it

### SWE-bench (and variants)
- **Difficulty proxy: lines-of-code (LOC) changed in the gold patch.**
  Quick fixes <15 min ≈ 5 LOC; "15 min-1 hour" tier ≈ 14 LOC; "1-4 hour"
  tier ≈ 50 LOC.
- **SWE-Bench Pro** (harder variant) explicitly filters: excludes trivial
  edits (1-10 LOC), enforces multi-file changes, targets ~107 LOC median.
- **SWE-Bench Verified** achieves >70% pass@1 for frontier models;
  **SWE-Bench Pro** ≤23.3%; **SWE-EVO** 21%. Intentional difficulty tiers.
- **SWE-Bench Lite** (300 curated) preserves the difficulty spectrum;
  researchers found highest discriminative power in the "15 min-1 hour"
  sweet spot.

### RefactorBench (ICLR 2025)
- **100 handcrafted multi-file refactors** (2-31 files per task, 4 median).
- **Three instruction-clarity tiers** per task: lazy/unspecific → base →
  fully prescriptive. This scales difficulty *without changing the task
  code*.
- **Performance variance:** LLM agents solve 22% with base instructions;
  human experts solve 87% under time pressure. The wide gap proves the
  benchmark avoids saturation.
- **Design principle:** complexity comes from compositional coordination
  across files, not environmental noise.

### Terminal-Bench 2.0
- 89 real-world CLI tasks; difficulty ranges 65% (easy) → 16% (hard).
- **Explicit task-design guideline:** "Difficulty should come from the
  problem, not from the environment." Avoid resource pressure, verbose
  instructions, trick formatting.
- **Adversarial validation:** each task has a human-written solution +
  comprehensive test suite; difficulty is empirically assessed post-design.
- **Failure taxonomy:** >15% of popular terminal-agent benchmarks contain
  reward-hackable environments — screened out by their methodology.

---

## Concrete task-design patterns that produce variance

### 1. Lines-of-code filtering (SWE-bench approach)
Define lower/upper LOC bounds for candidate gold patches. Excludes
trivial edits AND categorically impossible refactors. Objective,
automatable via AST diffing.

**Apply to liquid-org:** target band could be "10-50 LOC changes,
2-4 files touched."

### 2. Adversarial task design (Terminal-Bench / RefactorBench)
- Difficulty from compositional coordination, not environmental noise.
- Human-expert validation: solvable in <5 min by an expert AND impossible
  for an agent → too easy (the agent will catch up). Unsolvable by expert
  in 30 min → invalid task.
- Trade adversarial-by-construction for explicit-by-design.

### 3. Instruction-clarity tiers (RefactorBench)
Same task at three specification levels — measure agent performance
across tiers. Tasks where all three tiers converge to the same success
rate are poorly designed (no variance comes from instruction clarity).

**Apply to liquid-org:** for each candidate task, try a "vague" version
and a "prescriptive" version. If success rate doesn't differ, the task
isn't measuring what we think it measures.

### 4. Baseline pass-rate filtering (Efficient Benchmarking, 2026)
**This is the most actionable pattern for us.** Pre-evaluate every
candidate task with the actual weak baseline (e.g., zero-shot Haiku +
retrieval OFF). Retain only tasks with 30-70% pass rate on that baseline.

The 30-70% band is empirically validated to:
- Maintain rank-order stability across models and scaffolds.
- Reduce required tasks by 44-70% (signal stays, noise drops).
- Maximize informativeness per trial.

**Cost:** N additional zero-shot baseline runs per candidate task.
**Benefit:** the variance band stops being a guessing game.

### 5. Mutation testing / oracle-determined difficulty
Generate multiple solution variants (correct, near-miss, incomplete);
verify the task distinguishes between them. Tasks where a correct and a
partially-correct solution score identically are under-specified.

### 6. IRT decomposition (Agent Psychometrics, 2026)
Newer technique: model task difficulty independently of agent ability.
Use task features (issue text, repo context, test coverage) to predict
expected difficulty before running expensive evals. Less proven than
pattern #4 but emerging quickly.

---

## Recommendations for liquid-org v0.4

In priority order:

1. **Adopt baseline pass-rate filtering as a hard rule for new tasks.**
   Before adding a task to the dogfood set, run it 5 times against
   retrieval-OFF baseline Haiku. Only keep it if success rate ∈ [30%, 70%].
   This is the single highest-leverage change. **Effort:** ~30 lines of
   script to wrap the existing dogfood harness.

2. **Backfill: re-classify the existing 8 tasks by their measured
   baseline rate.** From v0.3 N=5 data:
   - Ceiling (100% OFF): spaces, early-return, extract-helper, missing-file, parser-fix, search-return-type — REMOVE or upgrade.
   - Floor (0% OFF): multi-file-rename — REMOVE or simplify.
   - Variance band: 0/8 currently. Need to design 3-5 tasks specifically
     for 30-70% target.

3. **Stratify results by baseline-success quartile.** Don't ask "does
   retrieval help on task X?" when X is at ceiling. Ask: "On tasks where
   baseline ∈ [40%, 60%], does retrieval lift success by >10%?"

4. **Document task-design provenance per task.** For each task in the
   v0.4 set, record: target baseline rate, measured baseline rate, source
   of difficulty (instruction clarity / compositional / semantic). Makes
   later reviewers (or future-self) understand why each task is in the set.

5. **(Lower priority) Add instruction-clarity tiers per task.** Run each
   task at vague + prescriptive specs. If success rates converge, the
   task isn't measuring what we want. Filter accordingly.

---

## What this means for the v0.3 result

The zero-lift finding from v0.3 N=5 isn't a v0.3 implementation failure.
It's evidence that **the existing task set has a binary difficulty
distribution and provides no variance band for retrieval to operate in**.
Any retrieval mechanism — Pareto, RAG, naive nearest-neighbor — would
show zero lift on tasks where OFF-baseline is at ceiling.

The honest scientific move: **publish the null result as a methodology
finding** ("agent-team retrieval lift is unmeasurable without baseline-
calibrated tasks"), then implement #1 above (pass-rate filtering) and
run again on a properly-calibrated v0.4 task set.

---

## Honest gaps in the literature

- **Per-paper task-selection methodology is often in appendices, not
  abstracts.** The 5-min research scan above hit the high points but
  doesn't have full reproducible details.
- **The specific symptom "retrieval baseline at ceiling, fancier method
  has no room"** isn't documented as a named anti-pattern in the
  agentic-composition literature — only in RAG-evaluation literature.
  Could be a publishable finding.
- **IRT-based task prediction (Agent Psychometrics)** is very recent
  (2026); not yet widely adopted, implementation details sparse.

The field-proven, mature mitigations are: human-expert validation +
explicit pass-rate filtering. Both straightforward to add.

---

## Cross-reference

- `references/INDEX.md` — full bibliography
