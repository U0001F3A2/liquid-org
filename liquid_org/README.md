# `liquid_org/` — Package internal README

The importable package. ~21K LOC across 12 subsystems. For
top-level orientation see [../ONBOARDING.md](../ONBOARDING.md);
for the doc index see [../references/INDEX.md](../references/INDEX.md).

This file is the **module-level dependency reference** — what each
subsystem does, what it depends on, what depends on it. Use it
when you need to know "if I touch X, what else will I need to
update?"

---

## Subsystem dependency graph (high level)

```
                          ┌────────────────┐
                          │ orchestrator.py│ ◀─── scripts/, tests/
                          └───────┬────────┘
                                  │
       ┌──────────────────┬───────┴────────┬──────────────────┐
       ▼                  ▼                ▼                  ▼
  composition/        runtime/          eval/             feedback/
       │                  │                │                  │
       │                  │           judge_prompts/    promoter_prompts/
       │                  │                │                  │
       ▼                  │                ▼                  ▼
   talents/               │            (grader →       state/ (v1.3:
   orgs/                  │             bug_fix_grader  snapshot/lifecycle)
       │                  │             + coverage)
       └──────────────────┴─────────────────────────────┐
                                                          │
                                                          ▼
                                                       store/
                                                       (SQLite engine,
                                                        alembic,
                                                        artifacts, FTS)

  real_repo/  ◀── scripts/real_repo_dogfood.py        cli/
                  + dogfood.py self-mod path           (v1.3 CLIs)
  tasks/v1/   ◀── auto-task-generator pipeline
```

**Most-imported modules** (the central hubs):

| Module | Imported by | Why |
|---|---|---|
| `orchestrator.py` | 11+ files | Central composition entry point |
| `dogfood.py` | 10+ files | Toy-task per-trial logic |
| `feedback/recorder.py` | 9+ files | Outcome recording — every trial writes through it |
| `eval/grader.py` | 8+ files | Core multi-axis grading |
| `eval/judge.py` | 7+ files | LLM-as-judge verdict |
| `composition/llm.py` | 6+ files | AnthropicCaller + LLMCaller Protocol |

---

## Per-subsystem reference

### `talents/` — 973 LOC

Agent personas + the inventor that proposes new ones.

| File | LOC | Role |
|---|---|---|
| `seeds.py` | 294 | 14 hand-coded `TalentSeed` dicts (7 refactor + 7 analysis personas) |
| `schema.py` | 41 | `TalentSeed` TypedDict + SQLAlchemy `talents` table |
| `inventor.py` | 460 | v1.1-m4: failure-cluster-driven new persona proposals |
| `inventor_prompts/` | — | Versioned inventor prompts (`v1` = LATEST) |

**Depends on:** `composition/llm` (for the inventor's LLM call),
`security.sanitize_proposer_snapshot` (for failure-excerpt
sanitization).
**Depended on by:** orchestrator (composes teams from talents),
composition/picker (maps `talent_id_hint` → talent), promoter
(v1.3-m4 writes inventor-proposed talents into the live table).

### `orgs/` — 2,466 LOC (companies.py is 2,114 of those)

Org graphs + the CompanyTemplate catalog.

| File | LOC | Role |
|---|---|---|
| `seeds.py` | 167 | 5 seed topologies (LINEAR, HUB, DEBATE, PARALLEL_FAN_IN, ADVERSARIAL_TRIANGLE) |
| `schema.py` | 185 | `OrgGraph` + `OrgNode` + `OrgEdge` + `runs` SQLAlchemy tables |
| `companies.py` | 2,114 | 7 `CompanyTemplate` instances (subset of the 24 in the references catalog) — **flagged for YAML externalization in v1.4-m8** |

**Depends on:** `talents/seeds` (talent_id_hint references),
`composition/extractor` for the consumer pattern.
**Depended on by:** composition/picker, composition/extractor,
orchestrator, every test of composition.

### `composition/` — 2,756 LOC

Picking + matching + extracting + mutating + reflecting on
teams.

| File | LOC | Role |
|---|---|---|
| `signature.py` | 123 | `TaskSignature` Protocol (4-axis fingerprint) |
| `matcher.py` | 173 | LLM-as-matcher: rank past org_graphs by signature similarity + outcome z-score |
| `picker.py` | 304 | v1.2-m1: LLM-as-template-picker — top-K (template, hint) for a free-text task |
| `extractor.py` | 237 | v1.2-m1: `extract_subteam(template, task_type, pool)` → SeedTopology + members |
| `mutator.py` | 534 | v1.1: 5 random-mutation operators (random_role_swap, random_role_drop, etc.) |
| `reflector.py` | 433 | v1.1-m3: post-trace topology-edit suggestions |
| `ablation.py` | 201 | v1.2-m1.3: random-hint ablation harness (signal ii) |
| `judge_runner.py` | 145 | Thin wrapper around eval/judge — runs the gate + returns verdict |
| `llm.py` | 302 | `AnthropicCaller` + `LLMCaller` Protocol + .env auto-load + Sonnet→Haiku fallback |
| `picker_prompts/` + `reflector_prompts/` | — | Versioned prompts |

**Depends on:** talents/, orgs/, security/ (for sanitization).
**Depended on by:** orchestrator (uses matcher + picker as
composition paths), runtime/compiler (consumes the SeedTopology +
members output), every test.

### `runtime/` — 715 LOC

Compiling SeedTopology + members into runnable LangGraph + applying
the resulting patches.

| File | LOC | Role |
|---|---|---|
| `compiler.py` | 593 | LINEAR + HUB + DAG (v1.2-m1.1) compilers. The DAG compiler is the v1.2 default for ad-hoc shapes. |
| `patch_apply.py` | 83 | Unified-diff application via `git apply --recount` |
| `langgraph_adapter.py` | 39 | Minimal LangGraph integration; mostly a passthrough |

**Depends on:** composition (consumes its output), orgs/schema.
**Depended on by:** orchestrator, dogfood (toy + real-repo paths).

### `eval/` — 2,624 LOC

Grading + judging.

| File | LOC | Role |
|---|---|---|
| `grader.py` | 451 | Multi-axis composite grader (ruff + pytest + AST + coverage) — `grade()` entry |
| `bug_fix_grader.py` | 532 | Real-repo bug-fix grader (worktree + regression subset) — **flagged for merge with grader.py in v1.4-m5** |
| `coverage.py` | 300 | Per-changed-line coverage axis |
| `judge.py` | 230 | `JudgeVerdict` + `judge_diff()` LLM-as-judge entry |
| `ast_validator.py` | 120 | Python AST sanity check on diffs |
| `thresholds.py` | 45 | Judge gate threshold constants |
| `judge_prompts/` | — | 4 prompt versions (`v4` = LATEST; `v1`–`v3` retained as replayability anchors) |

**Depends on:** runtime/patch_apply (to apply candidate diffs),
composition/llm.
**Depended on by:** dogfood, real_repo/dogfood, recorder (writes
grade axes), promoter (uses judge as the talent-promotion gate),
every grading test.

### `feedback/` — 2,806 LOC

Recording outcomes + promoting candidates + significance.

| File | LOC | Role |
|---|---|---|
| `recorder.py` | 816 | Per-trial outcome recording — **flagged for split in v1.4-m7** |
| `runs.py` | 171 | Trial run metadata (iteration tracking) |
| `normalize.py` | 103 | z-score normalization vs task-class prior pool |
| `significance.py` | 275 | Wilcoxon signed-rank + bootstrap CI (v0.9.2) |
| `candidate_buffer.py` | 409 | v1.3-m1: persistence for reflector/inventor outputs |
| `candidate_buffer_schema.py` | 168 | SQLAlchemy tables for the buffer |
| `promoter.py` | 707 | v1.3-m4: judge-gated atomic swap buffer → live |
| `promoter_prompts/` | — | v1.3-m6.1 dedicated persona-quality gate prompt |

**Depends on:** store/ (SQLAlchemy engine), eval/judge (for the
promoter's gate), state/ (for promoter's lifecycle pre-pass +
snapshot), composition/reflector + talents/inventor (consumes
their output dataclasses).
**Depended on by:** orchestrator (records outcomes), CLI promote,
every recorder/promoter test.

### `state/` — 1,149 LOC

v1.3 persistence-layer primitives.

| File | LOC | Role |
|---|---|---|
| `lifecycle.py` | 552 | Pure-Python FSM: active → stale → archived. v1.3-m3. |
| `snapshot.py` | 596 | tar.gz snapshot + rollback. WAL-safe via `_checkpoint_wal` (v1.3-m6.1). |

**Depends on:** store/ (engine + schema), feedback/candidate_buffer
(lifecycle transitions touch buffer rows), talents/schema +
orgs/schema (lifecycle transitions touch talents + org_graphs).
**Depended on by:** feedback/promoter (pre-flight lifecycle +
snapshot), cli/lifecycle + cli/rollback.

### `store/` — 1,316 LOC

Persistence layer.

| File | LOC | Role |
|---|---|---|
| `db.py` | 79 | SQLAlchemy engine + `_sqlite_on_connect` (WAL + busy_timeout=30s) + `metadata.create_all()` |
| `artifacts.py` | 318 | Per-graph artifact write (`liquid_artifacts/<graph_id>/`) |
| `fts_index.py` | 306 | SQLite FTS5 for patch_diff full-text search (v0.7 M0) |
| `migrations/` | — | Alembic versions: e07060d (initial), v06000, v07000, v09001, v13001 |

**Depends on:** none (it's the base).
**Depended on by:** every module that needs persistence.

### `tasks/v1/` — 1,226 LOC

v1.0 auto-task-generator pipeline.

| File | LOC | Role |
|---|---|---|
| `sources.py` | 603 | `CandidateSource` Protocol + `SwebenchLiteSource` + `GitHubSearchSource` — **flagged for sources/ package split in v1.4-m6** |
| `quality_classifier.py` | 391 | v1.0 M2: LLM-as-classifier rubric gate (5 criteria → AND-shape decision) |
| `classifier_prompts/` | — | v1 = LATEST |

**Depends on:** composition/llm, security/sanitize.
**Depended on by:** scripts/judge_calibration, real_repo/registry
(consumes filtered candidates).

### `real_repo/` — 1,468 LOC

v0.9 real-OSS infra.

| File | LOC | Role |
|---|---|---|
| `spec.py` | 253 | `RepoSpec` (pinned SHA + bug_repro_tests + regression subset + bug_category) |
| `bootstrap.py` | 322 | git clone + cache + SHA re-verify + security checks (`safe_git_clone_flags`) |
| `registry.py` | 315 | REGISTRY of curated specs + diversity validator |
| `dogfood.py` | 523 | Per-trial event loop for real-repo tasks — **flagged for rename → trial_runner.py in v1.4-m4** (avoids collision with liquid_org/dogfood.py) |

**Depends on:** security/ (clone allowlist + env scrub), eval/
(bug_fix_grader), runtime/, feedback/recorder.
**Depended on by:** scripts/real_repo_dogfood, scripts/tools/real_repo_smoke.

### `cli/` — 496 LOC

v1.3 console_scripts entry points (declared in `pyproject.toml`
`[project.scripts]`).

| File | LOC | Role | CLI name |
|---|---|---|---|
| `rollback.py` | 268 | Snapshot list / take / restore / prune | `liquid-org-rollback` |
| `lifecycle.py` | 103 | Apply lifecycle transitions | `liquid-org-lifecycle` |
| `promote.py` | 124 | Run one promotion pass (lifecycle + snapshot + gate) | `liquid-org-promote` |

**Depends on:** state/, feedback/promoter, feedback/candidate_buffer,
store/.

### Root-level modules

| File | LOC | Role |
|---|---|---|
| `orchestrator.py` | 541 | Central hub: `compose_and_run` end-to-end |
| `dogfood.py` | 643 | Toy-task per-trial logic + `ConsecutiveInfraFailureError` |
| `self_mod.py` | 719 | Self-modification loop (worktree → gate stack → merge) — **flagged for move to orchestration/ in v1.4-m4** |
| `security.py` | 269 | clone_url allowlist + subprocess env scrub + prompt sanitization (v0.9.1) |
| `watchdog.py` | 89 | Per-attempt timeout wrapper (v0.9.2) — **v1.4-m4: combining with budget.py into runtime/safety.py** |
| `budget.py` | 173 | Wall-clock + $ budget cap (v0.9.2) — same as above |
| `feature_flags.py` | 43 | Env-var gates — **v1.4-m4: moving to config/feature_flags.py** |

---

## Versioned prompts (registry pattern)

Five subsystems use the same versioned-prompts pattern:

| Subsystem | Path | Versions | LATEST |
|---|---|---|---|
| Judge | `eval/judge_prompts/` | v1, v2, v3, v4 | v4 |
| Quality classifier | `tasks/v1/classifier_prompts/` | v1 | v1 |
| Picker | `composition/picker_prompts/` | v1 | v1 |
| Reflector | `composition/reflector_prompts/` | v1 | v1 |
| Inventor | `talents/inventor_prompts/` | v1 | v1 |
| Promoter | `feedback/promoter_prompts/` | v1 (NEW in v1.3-m6.1) | v1 |

The `__init__.py` in each directory follows the same shape:
re-exports `LATEST` constant + `get_prompt(version)` + `available_versions()`.
Adding a new version: drop a `vN.py` next to the existing files,
add to `_REGISTRY` dict, bump `LATEST`. **Older versions are
NEVER deleted** — they're replayability anchors for the
`prompt_version` provenance stamped on every `JudgeVerdict` /
`ClassificationResult` / `PickerDecision` / etc.

---

## Naming / convention conventions

- **`*_schema.py`** — SQLAlchemy table definitions.
- **`*_prompts/`** — versioned-prompts subdirectory pattern.
- **`*_loader.py`** (v1.4-m8 incoming) — YAML/JSON catalog loaders.
- **Talent ids start with `t-`** — `_assign_members` strips the
  prefix to match `role_hint`.
- **Frozen + kw_only dataclasses** are the project default for
  all return-value types (`JudgeVerdict`, `ClassificationResult`,
  `PickerDecision`, `TopologySuggestion`, `TalentProposal`,
  `ExtractionResult`, `PromotionResult`, `Snapshot`, etc.).
- **Conservative-fail discipline** — any LLM error or parse
  failure returns the structured "no-change" / "no-decision" form
  rather than raising. The downstream consumer treats `decision=
  False` (or equivalent) as the gate-refuse signal.
- **Pure Python lifecycle transitions before LLM calls** —
  hermes-pattern; cheap deterministic pre-pass that shrinks the
  candidate set the LLM has to reason about.
