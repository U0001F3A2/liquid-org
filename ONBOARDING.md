# Onboarding — `liquid-org` for new contributors

Last refreshed: 2026-05-27 (v1.4-m9.1 cleanup fix bundle).

A 10-minute orientation. By the end you should know where each
subsystem lives, what the load-bearing terms mean, and how to add
the most common new units of work (a talent, a template, a prompt
version, a test).

If you only have 2 minutes: read §1 (module map) + §2 (glossary).
Everything else is reference.

---

## §1 — Module map

Top-level layout:

```
liquid-org/
├── liquid_org/          Importable package; this is the system itself.
├── tests/               Pytest suite — 843 tests; injects fake LLMCallers; fully hermetic.
├── scripts/             Entry points + CLI demos + dogfood drivers.
├── references/          Design docs (active in references/, superseded in archive/).
│   ├── papers/          26 academic PDFs + BIBLIOGRAPHY.md reading guide.
│   ├── archive/         Superseded design docs by milestone (v0.9, v1.0, v1.1, v1.2).
│   ├── INDEX.md         Doc index — start here.
│   ├── ARCHIVE.md       What's archived + why-superseded.
│   ├── RISK_REGISTER.md Consolidated v1.2+v1.3 risk register.
│   ├── NOTES.md         Deep-dive notes on the 7 must-read papers.
│   └── EVAL_METHODOLOGY.md  Judge + grader methodology.
├── contracts/           Four component contracts (schema, invariants). Don't touch lightly.
├── liquid_artifacts/    Gitignored. Per-graph execution traces from dogfood runs.
├── README.md            Top-level overview + quickstart.
├── CHANGELOG.md         Per-version diffs (v0.x through v0.9.1 maintained; v1.x narrative is in commits + RISK_REGISTER).
├── pyproject.toml       Deps + console_scripts entry points (`liquid-org-rollback` etc.).
└── alembic.ini          SQLAlchemy migration config.
```

`liquid_org/` internal layout:

```
liquid_org/
├── orchestrator.py      Central hub: compose_and_run end-to-end. 11+ imports.
├── dogfood.py           Toy-task per-trial logic (synthetic + canonical tasks).
├── security.py          clone_url allowlist + env scrub + prompt sanitization (v0.9.1).
├── config/              Env-var gates + runtime config.
│   └── feature_flags.py LIQUID_V1_2_EXTRACTOR_ENABLED, etc. (was at package root pre-v1.4-m4).
├── orchestration/       Orchestrator-adjacent flow logic.
│   └── self_mod.py      Self-mod loop: worktree → gate stack → merge (was at package root pre-v1.4-m4).
├── runtime/
│   ├── compiler.py      LINEAR + HUB + DAG (v1.2-m1.1) compilers.
│   ├── patch_apply.py   Unified-diff application.
│   ├── safety.py        Watchdog + budget cap (combined in v1.4-m4 from watchdog.py + budget.py).
│   └── langgraph_adapter.py  Minimal LangGraph bridge.
├── talents/             Talent personas — the "people" in the team.
│   ├── seeds.py         14 hand-coded TalentSeed instances.
│   ├── schema.py        TalentSeed TypedDict + SQLAlchemy talents table.
│   ├── inventor.py      v1.1-m4: proposes new talents from failure clusters.
│   └── inventor_prompts/  Versioned inventor prompts (v1 = LATEST).
├── orgs/                Org graphs — the "team shapes".
│   ├── seeds.py         5 seed topologies: LINEAR, HUB, DEBATE, PARALLEL_FAN_IN, ADVERSARIAL_TRIANGLE.
│   ├── schema.py        OrgGraph + OrgNode + OrgEdge + runs SQLAlchemy tables.
│   ├── companies.py     CompanyTemplate dataclass schema + named-constant re-exports.
│   └── companies_loader.py  Loads 7 templates from references/data/company_templates.yaml at import (v1.4-m8).
├── composition/         Picking + composing + mutating teams.
│   ├── signature.py     TaskSignature Protocol (decision_depth × output_modality × ...).
│   ├── matcher.py       LLM-as-matcher: ranks past org graphs by signature similarity + outcome z-score.
│   ├── picker.py        v1.2-m1: LLM-as-template-picker — chooses (template, hint) for a task.
│   ├── extractor.py     v1.2-m1: extract_subteam(template, task_type, pool) → SeedTopology + members.
│   ├── mutator.py       v1.1: 5 random-mutation operators (random_role_swap, etc.).
│   ├── reflector.py     v1.1-m3: post-trace topology-edit suggestions.
│   ├── ablation.py      v1.2-m1.3: random-hint ablation harness (signal ii).
│   ├── judge_runner.py  Thin wrapper around eval/judge.
│   ├── llm.py           AnthropicCaller + LLMCaller Protocol + .env auto-load + fallback.
│   ├── picker_prompts/  Versioned picker prompts (v1).
│   └── reflector_prompts/  Versioned reflector prompts (v1).
├── eval/                Grading + judging.
│   ├── grader.py        Multi-axis composite grader + bug-fix grader (merged in v1.4-m5).
│   ├── judge.py         JudgeVerdict Protocol + judge_diff() entry point.
│   ├── coverage.py      Coverage axis (per-changed-line).
│   ├── ast_validator.py  AST sanity check on Python diffs.
│   ├── thresholds.py    Judge gate threshold constants.
│   └── judge_prompts/   v1, v2, v3, v4 (v4 = LATEST; v1–v3 retained for replay).
├── feedback/            Recording outcomes + promoting candidates.
│   ├── recorder/        Per-trial outcome recording (split in v1.4-m7: axes.py + persistence.py).
│   ├── runs.py          Trial run metadata (iteration tracking).
│   ├── normalize.py     z-score normalization vs task-class prior pool.
│   ├── significance.py  Wilcoxon + bootstrap CI (v0.9.2).
│   ├── candidate_buffer.py + candidate_buffer_schema.py  v1.3-m1.
│   ├── promoter.py      v1.3-m4: judge-gated atomic swap from buffer → live.
│   └── promoter_prompts/  Versioned promoter prompts (v1).
├── state/               v1.3 persistence-layer primitives.
│   ├── lifecycle.py     Pure-Python FSM: active → stale → archived (v1.3-m3).
│   └── snapshot.py      tar.gz snapshot + rollback (v1.3-m2). WAL-safe (v1.3-m6.1).
├── store/               Persistence layer.
│   ├── db.py            SQLAlchemy engine + WAL mode + metadata.create_all().
│   ├── artifacts.py     Per-graph artifact write/read.
│   ├── fts_index.py     SQLite FTS5 for patch_diff full-text search.
│   └── migrations/      Alembic versions (v0.6, v0.7, v0.9, v1.3).
├── tasks/               Auto-task-generator pipeline.
│   └── v1/
│       ├── sources/     CandidateSource Protocol + SwebenchLite + GitHubSearch (split into a package in v1.4-m6: base/swebench/github + __init__ re-exports).
│       ├── quality_classifier.py  v1.0 M2: LLM-as-classifier rubric gate.
│       └── classifier_prompts/  v1.
├── real_repo/           v0.9 real-OSS infra.
│   ├── spec.py          RepoSpec (pinned SHA + bug_repro_tests + regression subset).
│   ├── bootstrap.py     git clone + cache + SHA re-verify.
│   ├── registry.py      REGISTRY of curated specs + diversity validator.
│   └── dogfood.py       Per-trial event loop for real-repo tasks.
└── cli/                 v1.3 console_scripts entry points.
    ├── rollback.py      liquid-org-rollback (snapshot/restore CLI).
    ├── lifecycle.py     liquid-org-lifecycle (apply lifecycle transitions CLI).
    └── promote.py       liquid-org-promote (run promotion pass CLI).
```

---

## §2 — Glossary

- **Talent** (= persona, = role). A `TalentSeed` is one agent's
  `id`, `persona_prompt`, `tools` list, `model_preference`,
  `tags`. Lives in `liquid_org/talents/seeds.py`. The current 14
  are 7 refactor + 7 analysis personas.
- **Org / Team / Topology.** The graph of talents + edges that
  defines how a task gets solved. Seed shapes live in
  `liquid_org/orgs/seeds.py`.
- **CompanyTemplate.** v1.2's higher-level abstraction: a
  real-world org (Goldman / Linux kernel / etc.) encoded as units
  + roles + communication patterns + extraction hints. 7 templates
  in `liquid_org/orgs/companies.py`.
- **ExtractionHint.** A pre-curated recipe inside a
  CompanyTemplate: "for task_type=stock_thesis, pull these
  roles and instantiate these patterns."
- **Picker.** The LLM-as-template-picker. Replaces the v1.2-m1
  hand-curated 1:1 task→template mapping with an LLM call that
  ranks top-K (template, task_type) for a free-text task.
- **Mutator.** Random structural perturbation of a topology
  (swap a role, drop an edge, etc.). v1.1.
- **Reflector.** Post-trace LLM that suggests a topology edit
  ("add a feedback edge from B to A"). v1.1-m3. Output is
  `TopologySuggestion`; lands in the v1.3 candidate buffer.
- **Inventor.** Failure-cluster LLM that proposes a new
  `TalentSeed`. v1.1-m4. Output is `TalentProposal`; lands in
  the v1.3 candidate buffer.
- **Candidate buffer.** v1.3-m1 SQLite tables
  (`candidate_topology_suggestions`, `candidate_talent_proposals`)
  where reflector + inventor outputs accumulate.
- **Promoter.** v1.3-m4 judge-gated atomic swap from candidate
  buffer → live talents / org_graphs. Runs lifecycle pre-pass +
  snapshot before each pass.
- **Snapshot / rollback.** v1.3-m2. tar.gz the SQLite DB +
  sidecar WAL/SHM (v1.3-m6.1) before any mutating operation.
  One-command rollback via `liquid-org-rollback to <id>`.
- **Lifecycle.** v1.3-m3 pure-Python FSM: rows transition
  active → stale (30d no use) → archived (90d no use). Runs
  before every promoter pass.
- **TaskSignature.** The 4-axis fingerprint of a task
  (decision_depth × output_modality × ...) the matcher uses for
  graph lookup.
- **Judge.** LLM-as-judge that grades a diff vs a task
  description. `judge_diff()` in `liquid_org/eval/judge.py`. 4
  prompt versions; v4 is LATEST; v1–v3 retained for replay.
- **Grader.** Multi-axis composite that grades a diff via ruff +
  pytest + AST + coverage. `grade()` in `liquid_org/eval/grader.py`.
- **Z-score.** All grade axes are normalized to z against a
  task-class prior pool by `feedback/normalize.py` before the
  bandit + Pareto frontier consume them.
- **Pareto frontier.** v0.3+ retention policy: keep all
  non-dominated graphs in `(raw_composite, context_tokens_used)`.
- **Thompson sampling.** The bandit that picks among
  matcher-ranked candidates. Posteriors live in the `org_graphs`
  table.
- **AND-quorum.** The `self_evolve_loop.py` invariant — self-mod
  cannot run if any external task class (code_refactor,
  real_repo_bug_fix) hasn't been exercised within its per-class
  freshness budget.

---

## §3 — How to add a new X

### A new talent (persona)

1. Add a `TalentSeed` dict to `liquid_org/talents/seeds.py` —
   prefix the id with `t-`, default `model_preference` to
   `claude-opus-4-7` (see
   `~/.claude/projects/.../memory/talent-model-preference.md`).
2. Add the talent's role to whatever seed topology references it
   (`liquid_org/orgs/seeds.py`) OR rely on the v1.2 extractor +
   add a `talent_id_hint` to a `CompanyRole` in
   `liquid_org/orgs/companies.py`.
3. Pytest: the existing `test_seeds.py` will validate id + prompt
   shape. Add scenario tests only if the talent has special
   behavior beyond persona_prompt.
4. Commit. Don't include `pinned` or `protected` in `tags` —
   the v1.3-m6.1 producer-side validator rejects those (anti
   self-immortalization).

### A new CompanyTemplate

1. Edit `references/data/company_templates.yaml` and add a new
   template entry following the existing YAML shape (v1.4-m8 moved
   the templates out of Python; `companies.py` is now just the
   dataclass schema + the loader call). Use human-readable role
   labels (NOT insider jargon — see
   `~/.claude/projects/.../memory/template-role-naming.md`; the
   reason `pod_*` got renamed to `quant_*` in v1.2-m1.6).
   For a NEW named-constant export
   (e.g. `MY_NEW_COMPANY = template_by_name("my_new_company")`),
   add that line to `liquid_org/orgs/companies.py` too.
2. Each `CompanyRole.talent_id_hint` must reference an existing
   `TalentSeed.id`. The validator at template-construction time
   enforces this.
3. Add 2–3 `ExtractionHint` entries — these are the curated
   recipes the picker chooses from.
4. Add the template to `SEED_COMPANY_TEMPLATES`.
5. Run `uv run pytest tests/test_company_templates.py` — the
   parametrized drift guards will exercise the new template.

### A new prompt version

The pattern is the same across all prompt registries
(`judge_prompts/`, `classifier_prompts/`, `picker_prompts/`,
`reflector_prompts/`, `inventor_prompts/`, `promoter_prompts/`):

1. Add `vN.py` next to the existing `vN-1.py`. Export `PROMPT` as
   a string with `.format()` placeholders.
2. Update `__init__.py`: add `from . import vN`, append to
   `_REGISTRY`, bump `LATEST = "vN"`.
3. Do NOT delete or modify prior versions. They're replayability
   anchors — calibration provenance is stored in `raw_outcome.
   judge_verdict.prompt_version` and the older version must
   remain importable.
4. Add a calibration entry (e.g. via
   `scripts/judge_calibration.py`) so the new version has on-file
   baseline performance.

### A new test file

1. Name: `tests/test_<module>.py` mirrors `liquid_org/<module>.py`.
2. Use fake LLMCallers (see `tests/test_picker.py::_FakeCaller`
   for the canonical pattern) — no real network calls in tests.
3. If exercising the SQLite-backed layer: use the fixture
   pattern in `tests/test_candidate_buffer.py::engine`
   (in-memory or per-tmp_path DB + `create_all`).
4. Run `uv run pytest tests/test_<module>.py` + `uv run ruff
   check .` before committing.

### A new milestone

This project's milestones follow the practice memory at
`~/.claude/projects/.../memory/adversarial-review-on-milestone.md`:
**5 parallel adversarial reviewers per milestone**, each from one
of {compounding errors, Goodhart's law, distribution drift,
anti-overfit/closed-loop, rollback cost}. The synthesis lands at
`references/v<X>_adversarial_review_synthesis.md`; the fix bundle
that addresses Sev-1 findings ships as `v<X>-m<N>.1` (e.g. the
v1.3-m6.1 fix bundle pattern).

---

## §4 — Test conventions

- Tests are hermetic — no network, no LLM calls. Fakes injected
  via `client=<fake>` parameter.
- Fixtures live in `tests/conftest.py` (if shared) or inline
  (per-file, when only one file needs them).
- Test files mirror module names; one test file per production
  module is the norm. Large modules (recorder.py at 816 LOC,
  orchestrator.py at 541 LOC) accordingly have large test files
  (1,696 + 1,284 LOC respectively) — that's a known smell flagged
  for v1.4-m9 split.
- `@pytest.fixture` for shared setup; `parametrize` for
  table-driven cases.
- Frozen+kw_only dataclass tests use the
  `tests/test_candidate_buffer.py::test_buffered_dataclasses_are_frozen`
  pattern.

---

## §5 — Milestone naming convention

Milestone numbers are `v<MAJOR>.<MINOR>[-m<N>[.<X>]]` where:

- `v<MAJOR>.<MINOR>` is the architectural era (v1.0 = auto-task
  generator, v1.1 = composition mutator/reflector/inventor, v1.2 =
  CompanyTemplate composer, v1.3 = persistence layer, v1.4 =
  cleanup).
- `m<N>` is a milestone within the era (m1, m2, ...).
- `.<X>` is a fix-bundle iteration (e.g. m1.1 = fix bundle after
  m1's adversarial review).

Examples in commit log:
- `v1.3-m4` = the m4 promoter milestone of the v1.3 era
- `v1.3-m6.1` = the m6.1 fix bundle of the v1.3 era
- `v1.4-m2` = the m2 references-archive milestone of the v1.4
  cleanup era

CHANGELOG.md is maintained through v0.9.1; the v1.x cleanup and
later work are summarized there and in the module docstrings.
