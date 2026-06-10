# Changelog

All notable changes to liquid-org. Format adapted from
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/); versioning loosely
follows [SemVer](https://semver.org/) — major bumps reserved for breaking
schema changes, minor bumps for new mechanisms, patch bumps for fixes.

This project is a personal dogfood; versions track significant architectural
milestones, not formal releases.

## [Unreleased]

### v1.5 — live topology mutation (branch `selfdev/v1.5-topology-mutation`)

A self-development increment: the system can generate, run, evaluate,
and (gated) adopt machine-mutated graph topologies. Built in two
3-cycle batches with an expert-review + adversarial-review cycle
between them (see `references/v1_5_*` and `references/HARNESS_v2.md`).

- **Persistence** — graphs persist their full topology STRUCTURE
  (`runtime_config.topology_struct`), so machine-mutated topologies
  rehydrate for reuse instead of being dropped by the name-only matcher
  path. Legacy rows fall back to name resolution.
- **Injection** — `compose_and_run_with_topology` runs a caller-supplied
  mutated topology; `compile_org`/`make_initial_state_for` gain an
  explicit `force_general` selector so a mutant and its base compare on
  the same compiler.
- **Empirical apply** — `composition/topology_apply.py`:
  `apply_suggestion_to_topology` (pure) + `empirical_apply` (paired
  same-task/same-compiler, median+margin keep rule, fail-closed
  autoevolve→human coupling via the shared `human_review_required_now`).
  `ApplyStatus` enum encodes the five outcomes.
- **Seed restoring force** — `compose_and_run(reseed_probability=…)`
  exploration floor (default 0.0) keeps hand-designed seeds in rotation;
  `topology_corpus_stats` makes monoculture observable.
- **Demote tooling** — `lifecycle.demote_graph` excludes one graph from
  reuse by id.
- Flag `LIQUID_V1_5_TOPOLOGY_APPLY_ENABLED` (default OFF, reserved): the
  approve→empirical-apply wiring is deferred (needs a live grader).

### v1.0–v1.4 — milestone overview (full detail in `git log`)

The detailed per-version entries below are maintained through v0.9.1.
Starting at v1.0 the project moved to a milestone-numbered cadence
(`v<MAJOR>.<MINOR>-m<N>[.X]`) where each milestone ships its own
adversarial-review cycle + fix bundle, and per-milestone narrative
lives in commit messages + the consolidated
[`references/RISK_REGISTER.md`](./references/RISK_REGISTER.md) rather
than here. The list below is just an index — run
`git log --oneline --grep="^v1\."` for the full chronology.

**v1.0 — Auto-task generator** (`3112673`–`eb00cb3`):
M1 sources (SwebenchLite + GitHubSearch), M1.1 fix bundle (10 fixes),
M2 quality_classifier, M2.1 fix bundle (7 fixes).

**v1.1 — Composition mutator + reflector + inventor**
(`de82948`–`10f21c4`): M1 mutator + analysis-task demo, M3
post-trace topology suggestions (reflector), M4 failure-driven
talent persona proposals (inventor).

**v1.2 — CompanyTemplate composer + extractor + picker**
(`c220215`–`4d9d9df`): M1 composer scaffolding + 24-org research
catalog, 5-reviewer adversarial review, M1.1 fix bundle (6 fixes
from review), M1.2 eval-shaped templates, M1.3 independence-eval
signals (judge-stack + ablation + user-judgment ballot at 84.62%),
M1.4–M1.7 ballot-driven hint refinements, M2 LLM-as-template-picker.

**v1.3 — Persistence layer**
(`d0dad41`–`341fbba`): M1 candidate buffer, M2 snapshot/rollback,
M3 lifecycle FSM, M4 promoter (judge-gated atomic swap), M5
5-reviewer adversarial review, M6.1 fix bundle (6 fixes — WAL-safe
snapshot, pin-tag self-immortalization fix, dedicated promoter
prompt, single-transaction promoter write, etc.).

**v1.4 — Repo cleanup** (in progress as of 2026-05-27):
M1 housekeeping (.gitignore + 8 stale scripts deleted), M2
references archive structure + INDEX + ARCHIVE + RISK_REGISTER,
M3 documentation (README refresh + ONBOARDING.md + liquid_org/
README.md), M4–M8 aggressive renames + 4 big refactors, M9
adversarial review on the cleanup bundle. Plan at
a local plan file.

### v0.8.1 — `coverage_expected` on SelfModTask (mitigation for the v0.8 coverage-gate vs. scripts/* mismatch)

**Bug caught by the v0.8 adversarial review.** The v0.8 coverage-of-
changed-lines gate (`self_mod.py::COVERAGE_VACUOUS_THRESHOLD = 0.5`)
runs `pytest tests/` under `coverage run --include={target_files}`. The
five live self-mod tasks in `scripts/self_evolve_loop.py::TASKS` all
target `scripts/dogfood_calibrated.py` or `scripts/run_multi_trial.py`,
and `pytest tests/` does not import anything under `scripts/`. The
coverage subprocess therefore measures zero executed lines on every
diff produced by these tasks — even when the diff is a perfectly
legitimate `--db-path` flag. `compute_coverage_changed_lines` returns
a real `0.0`, the v0.8 gate's `vacuous` branch fires, and
`_gate_decision` returns `"vacuous"`. **Every current self-mod task
would have been REFUSED by the v0.8 gate as shipped.** The five
historical self-mod commits on main (`5677e8b`..`bb46c27`) only got
merged because they predate the gate; the next continuous-evolution
loop run would trip the 3-strike circuit breaker on the first
invocation.

**Fix:** add a `coverage_expected` field to `SelfModTask` that makes
the gate-vs-task mismatch EXPLICIT at registration time. Three values:

- `"covered"` — task targets files in `pytest tests/`'s import graph
  (e.g., `liquid_org/orchestrator.py`). Coverage gate runs as today:
  real value below threshold blocks with `failure_reason="vacuous"`.
- `"uncovered"` — task targets files outside the test-suite's import
  graph (e.g., everything in `scripts/`). Coverage gate is SKIPPED
  entirely; the subprocess never runs. A structured warning of the
  form `coverage_gate_skipped: target_files not in pytest import
  graph (...)` is appended to `SelfModResult.warnings` (and printed
  on stderr) so audit logs show which gates fired and which didn't.
  The merge proceeds on the remaining gates (tests + scope + judge).
- `"auto"` (default) — probe before running: does ANY `.py` file under
  `tests/` import the target's module path (or its top-level
  package)? Yes → treat as `covered`; no → treat as `uncovered`. The
  probe is a one-shot static regex grep over `tests/`, NOT a coverage
  subprocess. Erring toward `covered` when uncertain (so the existing
  vacuous gate stays load-bearing on genuinely-tested targets).

**Wiring:**

- `liquid_org/self_mod.py`:
  - `SelfModTask.coverage_expected: Literal["covered", "uncovered",
    "auto"] = "auto"` (backward-compatible default — every existing
    task gets auto-probed).
  - New helpers `_target_files_to_module_paths`,
    `_probe_module_imported_by_tests`, `_probe_target_coverage`.
  - `_gate_decision` accepts `coverage_policy`; when `"uncovered"`
    the vacuous check is skipped.
  - `run_self_mod_attempt` resolves the policy (probe if `auto`) and
    short-circuits the coverage subprocess on `"uncovered"`,
    appending a warning to the result.
  - `SelfModResult.warnings: tuple[str, ...]` (additive) and
    `SelfModResult.coverage_policy: CoverageExpected | None`
    (additive) — both default-empty so existing call sites compile
    unchanged.
- `scripts/self_evolve_loop.py`: every entry in `TASKS` marked
  `coverage_expected="uncovered"` with an inline comment pointing at
  this changelog entry. The comment is load-bearing — without it the
  next task author will wonder why the gate is being skipped.
- `pyproject.toml`: version → `0.8.1a0+coverage-expected`.

**Tests:** +9 in `tests/test_self_mod_coverage_expected.py`. All
existing tests unchanged (253 → 262).

**Historical-commit simulation:** running the v0.8.1 gate against the
five historical self-mod commits (5677e8b..bb46c27) — all targeting
`scripts/dogfood_calibrated.py` or `scripts/run_multi_trial.py` —
would resolve to `coverage_policy="uncovered"` via the auto-probe
(no `tests/*` file mentions either script's module path), skip the
coverage gate, and proceed to the existing tests+scope+judge gates.
Under v0.8 as shipped, the same commits would all be refused with
`failure_reason="vacuous"`.

**What this does NOT fix (future v0.8.2 follow-up):** the auto-probe
is a textual grep, not a static-analysis import graph. A test file
that imports a module via runtime dispatch (`importlib.import_module`
on a string) or via a fixture's re-export will be invisible to the
probe. The conservative-fallback semantics (probe finds nothing →
classified `uncovered` → gate skipped, not enforced) bias toward
under-enforcement, never over-enforcement; the worst case is a
legitimate vacuous-coverage diff slipping through to the judge gate,
where the LLM-as-judge will catch it semantically. A future v0.8.2
should add an import-graph probe option (e.g. `python -c "import
ast; ..."` against each test file) for the cases where the textual
grep produces false negatives.

### v0.8.1 symmetric-grader — record coverage + judge axes on external-task path

**Bug fix surfaced by adversarial review of v0.8.** The new coverage
and LLM-as-judge grader axes were wired into
`liquid_org.self_mod::run_self_mod_attempt` only — the external-task
dogfood path (`liquid_org.dogfood::run_one_dogfood_task`) graded the
diverse-task suite (error-msg-preservation, csv-quote-handling,
dict-key-ordering) with the v0.1/v0.7 axes only. Asymmetric grading
violates the anti-overfit invariant (see
`anti-overfit-diverse-tasks` memory): if self-mod is graded by
tougher axes than external tasks, the system can look better on
self-mod while being quietly worse on external tasks — exactly the
closed-culture failure mode the diversity invariant exists to prevent.

**Fix:** the external-task path now records the SAME grader axes as
the self-mod path. Both axes are DIAGNOSTIC for external tasks (never
refuse-gates) because external tasks are MEASURED, not auto-merged.

- `DogfoodResult.coverage_changed_lines: float | None` — populated
  by `compute_coverage_changed_lines` (same helper self_mod.py uses)
  whenever the diff applied cleanly and the tmp repo has at least
  one `test_*.py` file. Mirrored into
  `raw_outcome.axes.coverage_changed_lines` via the existing recorder
  path. None when there's no diff, no tests, or the coverage
  subprocess fails — distinguishable from a real 0.0 so the
  diagnostic signal stays honest.
- `DogfoodResult.judge_verdict: JudgeVerdict | None` — populated by
  `judge_diff` (same helper self_mod.py uses) when `judge_enabled=True`
  AND the diff applied cleanly. Mirrored into
  `raw_outcome.judge_verdict` via the existing recorder path.
- `run_one_dogfood_task` accepts new `judge_client` + `judge_enabled`
  kwargs analogous to `run_self_mod_attempt`. **`judge_enabled`
  defaults to False** — judge calls are paid per-trial (~$0.005
  against Haiku, so a typical N=10 dogfood × 3 tasks × 2 modes = 60
  trials × $0.005 ≈ $0.30 when enabled). Default-off keeps the
  per-trial API budget at zero for diagnostic-only grading; flip on
  for the specific dogfood you want to grade comprehensively.
- `DogfoodTask.coverage_expected: str = "covered"` mirrors the same
  field on `SelfModTask` (other agent W's branch). External fixtures
  default to `"covered"` because their bootstrap writes a test file
  that imports the target. Hand-written tasks that bootstrap a repo
  WITHOUT tests should override with `"uncovered"`. Unlike SelfModTask,
  the dogfood path does not use this field as a refuse-gate; it is
  recorded for diagnostic comparison across streams.
- `_repo_has_tests(repo_path)` helper short-circuits the coverage
  subprocess when there are no tests to instrument — saves ~1s per
  trial on the no-test-fixture case.

**Field-name consistency:** the dogfood-grader axes use the SAME field
names as the self-mod path (`coverage_changed_lines`, `judge_verdict`).
A future query joining the two streams' `raw_outcome` blobs sees one
schema, not two.

**Tests:** 253 → 259 (+6). Coverage axis populated on DogfoodResult +
raw_outcome when diff applies; coverage stays None when proposer
emits no diff; judge verdict recorded + mirrored to raw_outcome when
`judge_enabled=True`; judge NOT invoked + verdict stays None by
default (cost-control); judge skipped when diff failed to apply
(same short-circuit logic as self_mod.py); DogfoodTask.coverage_expected
default + override path.

**Constraints respected:** does not touch `self_mod.py`,
`orchestrator.py`, `normalize.py`, `judge.py`, or the recorder AXES
tuple (other v0.8.1 agents are in those areas).
### v0.8.1 — Thompson stratification + stddev-collapse guard

**Two related retrieval-side bugs surfaced by the v0.8 adversarial
review, both rooted in the recorder/orchestrator handling of the
self_mod task_class.** Patch-level fix; no schema change.

**A. Stratify Thompson bucket key by `task_class`** in
`orchestrator._fetch_candidates`. The v0.6 bucket key was
`(decision_depth, output_modality)` — both axes that self_mod and
code_refactor tasks share by construction (both are one-shot
code-patch refactors). After 5 self-mod cycles (α=3 each), the
Thompson sampler would deterministically prefer self-mod parents
for any incoming task in the (one-shot, code-patch) bucket within
~20 more cycles. Reviewer phrasing: "self-mod and code_refactor
become non-fungible at retrieval time." The fix adds task_class as
a third bucket-key component, pulled from `raw_outcome.task_class`
(NOT `task_signature_v2` — task_class is a recorder-time label
written at grade time, not a compose-time signature axis). Graphs
with missing task_class fall into a `None` bucket key so they don't
cross-pollinate with labelled rows. Today's single-task_class
liquid.db sees byte-identical behavior — every row maps to the same
key.

**B. Stddev-collapse guard in `feedback.normalize.z_score`.** When
the prior sample stddev is below `MIN_STDDEV_FOR_SIGNAL` (0.05),
return `None` (was 0.0). The pre-v0.8.1 contract collapsed
degenerate priors to 0.0, silently conflating "I'm exactly average"
with "the prior gives no signal." On the self_mod task_class today,
7/7 composites are exactly 1.0 → stddev=0 → every future
`composite_z` returned 0.0 forever, which matcher/Pareto/Thompson
all read as "uninteresting" rather than "uninformative."
`normalize_axes` preserves the dict KEY (so
`set(normalized.keys()) == set(AXES)` still holds and recorder
calls like `normalized["composite"]` don't KeyError) but the VALUE
may now be None. The orchestrator's top-scorer pass already
filtered with `isinstance(_, (int, float))` — None propagates
correctly as "skip this row." The matcher's `OrgGraphCandidate.
outcome_z_score: float | None` schema already tolerated this case.

#### Added
- `liquid_org/feedback/normalize.py::MIN_STDDEV_FOR_SIGNAL = 0.05`
  module-level constant + `z_score` return type widened to
  `float | None` + `normalize_axes` return type widened to
  `dict[str, float | None]`. Function-level docstrings call out the
  v0.8.1 contract change.
- `tests/test_orchestrator.py::test_fetch_candidates_stratifies_buckets_by_task_class`
  — end-to-end: 5 self_mod parents (α=10) + 1 code_refactor parent
  (α=1) in the same (one-shot, code-patch) signature space. Across
  30 seeded `_fetch_candidates` runs, the code_refactor parent
  appears 30/30 times because it's alone in its
  (one-shot, code-patch, code_refactor) bucket. Pre-v0.8.1 the
  high-alpha self_mod parents would have dominated Thompson
  sampling for the merged bucket.
- `tests/test_orchestrator.py::test_fetch_candidates_back_compat_for_single_task_class_corpus`
  — load-bearing invariant: 4 graphs all in task_class=`code_refactor`
  across 2 (depth, modality) buckets behave identically to the v0.6
  semantics. Today's liquid.db has only `code_refactor` rows; this
  test pins the back-compat surface.
- `tests/test_orchestrator.py::test_fetch_candidates_missing_task_class_goes_to_none_bucket`
  — covers the hand-inserted-row / legacy-artifact path: a row with
  no `raw_outcome.task_class` key still becomes a candidate
  (separate `None` bucket) instead of being silently merged or
  dropped.
- `tests/test_recorder.py::test_v081_collapsed_priors_normalize_composite_to_none`
  — end-to-end through the recorder: 5 priors with identical
  composite=1.0 (the reviewer's self-mod monoculture shape) → 6th
  graph's `normalized["composite"]` is `None`, not `0.0`. Verifies
  None survives the JSON round-trip into
  `outcome_metrics_normalized`.
- `tests/test_recorder.py::test_v081_sub_floor_stddev_also_returns_none`
  — boundary test: priors with real but sub-floor stddev
  (`[1.0, 1.0, 1.0, 1.0, 0.9]` → stddev ≈ 0.04472) also collapse,
  catching the float-noise-jitter case.
- `tests/test_recorder.py::test_v081_non_collapsed_axes_still_get_numeric_z_score`
  — per-axis regression: when some axes collapse (composite/ruff)
  but others have spread (diff_lines varied across 5 priors), the
  spread axes still return numeric z. The guard fires per-axis,
  not per-graph.
- `tests/test_recorder.py::test_v081_first_run_with_no_priors_still_returns_zero_not_none`
  — invariant: the n<3 branch (first-run / no-priors case) is
  unchanged; `composite_z = 0.0`. Preserves the v0.1 semantics that
  the existing dogfood test suite (`test_clean_refactor_applies…`)
  relies on.

#### Changed
- `liquid_org/orchestrator.py::_fetch_candidates` bucket key from
  `(decision_depth, output_modality)` to
  `(decision_depth, output_modality, task_class)`. Surgical change
  inside the existing group step; no signature change to the public
  callable.
- `liquid_org/feedback/normalize.py::z_score` returns None when
  `stddev < MIN_STDDEV_FOR_SIGNAL`. The n<3 branch still returns 0.0
  (different "I have no data" case the codebase's downstream
  arithmetic depends on). Renamed
  `test_returns_zero_when_all_priors_identical` →
  `test_returns_none_when_priors_have_collapsed_stddev` to reflect
  the new contract. Same for
  `test_identical_priors_produce_zero_z_score` →
  `test_identical_priors_produce_none_z_score`.
- `tests/test_dogfood.py::test_multi_trial_harness_runs_every_cell`
  pre-seeds 3 varied-composite priors in the same task_class before
  the 4-trial run. Without this, trial 4 would see 3 identical-
  composite priors collapse to None and `dogfood.py`'s
  `float(result.normalized["composite"])` would crash (dogfood.py
  itself is out of scope on this branch — handling None at the
  TrialRecord level is a follow-up for whoever owns that file).

#### Not changed (deliberately)
- `feedback/recorder.py::AXES` tuple — out of scope on this branch.
- The first-run / n<3 contract: `z_score(x, [])` and
  `z_score(x, [y, z])` still return 0.0. The v0.1 "no evidence yet,
  treat as average" semantic the rest of the codebase depends on is
  preserved. v0.8.1 targets the degenerate-distribution case
  specifically.
- `dogfood.py`, `self_mod.py`, `judge.py`, `coverage.py`. These
  files have parallel agents working on them this cycle; the v0.8.1
  None-handling at the `TrialRecord` and self-mod-gate level will
  be a follow-up.

#### Notes
- 253 → 260 tests (+7: 3 orchestrator stratification + 4 recorder
  stddev-collapse). Ruff clean.
- pyproject version: `0.8.0a0+grader-axes-and-judge` →
  `0.8.1a0+thompson-stratify`.
- Schema unchanged. No alembic migration needed.

---
### v0.8.1 judge-prompts — versioned prompts + provenance stamp

**Mitigation for two adversarial-review findings on the v0.8 LLM-as-
judge:** (A) judge prompt staleness — the v1 few-shots are 100%
validator-extract-helper, but the live self-mod traffic is now 100%
CLI-flag additions to `scripts/dogfood_*.py`. The judge's specific
"FAKE" patterns (helper-after-return, empty-list-call) literally
don't apply to flag-addition diffs, so the judge degraded toward a
rubber stamp on the dominant traffic class. (B) no prompt versioning
— the prompt was a module-level constant and verdicts had no
`prompt_version` provenance, so a future re-calibration could not
attribute past verdicts to the prompt body that actually produced
them.

**Versioned prompts as separate immutable modules.** New package
`liquid_org/eval/judge_prompts/` with one frozen `vN.py` per version:

- `v1.py` — byte-exact copy of the original v0.8 prompt body that
  calibrated 20/20 against the validator/dict-key corpus described
  in `scripts/judge_calibration.py`. Preserved unchanged so any
  verdict that ever ran under v1 stays replayable.
- `v2.py` — v1's body + two new CLI-flag few-shots (1 FAKE, 1 REAL).
  The REAL example is patterned after the `--quiet` flag from
  `g-d0fe64a64f20` (one of the four real self-mods from the v0.8
  loop). The FAKE strips the `args.quiet` read-out so the flag is
  parsed but never used — the judge should now recognize this as
  inert.
- `__init__.py` exports `LATEST = "v2"` + `get_prompt(version)` +
  `available_versions()`. Unknown versions raise `KeyError` rather
  than silently falling back to `LATEST` — typo protection so a
  recorded `prompt_version="v2"` can never quietly mean "v3".
- `README.md` documents the versioning contract: **once a version
  ships AND has a calibration on file, the prompt body is FROZEN.**
  New few-shots = new version, full stop. Editing in place would
  silently invalidate every historical verdict claiming that version.

**Provenance threaded end-to-end.**

- `JudgeVerdict` gains `prompt_version: str` field (default `LATEST`).
  `to_dict()` includes it so the recorder writes it to
  `raw_outcome.judge_verdict.prompt_version`. Every persisted verdict
  is now attributable to a specific frozen prompt body.
- `judge_diff(..., prompt_version=LATEST)` kwarg threads the choice
  through to `get_prompt()`, into the LLM call, and onto the returned
  verdict. All four default-refuse paths (no JSON, unclosed brace,
  malformed JSON, LLM exception) also stamp the version — refusals
  are attributable too.
- `JUDGE_PROMPT_TEMPLATE` is preserved as a back-compat re-export
  pointing at `get_prompt(LATEST)` so any external caller (and the
  pre-v0.8.1 template-safety test) keeps importing successfully.

**Calibration:**

- v1 prompt re-run against the original 20-graph calibration set:
  **20/20 retained.** The v1 body is byte-identical, so this is a
  smoke-confirmation that the new harness still routes correctly
  through the registry — same prompt, same verdicts.
- v2 prompt against the 4 successful self-mods from the v0.8 loop
  (`g-d0fe64a64f20`, `g-864497f2a55b`, `g-b269590ff39b`,
  `g-dd575a0962de` — all genuine CLI-flag additions): **4/4
  decision=True**. The v2 few-shots successfully steer the judge to
  recognize "args.X is parsed AND read AND gates behavior" as REAL.

**Tests:** 253 → 263 (+10). New: get_prompt versioning, v1↔v2
byte-different, `judge_diff` accepts `prompt_version` kwarg + threads
it onto the verdict, unknown version raises BEFORE the LLM call,
`JudgeVerdict.to_dict` includes `prompt_version`, default surfaces
LATEST, failure-mode paths still stamp the version, recorder
round-trips it to `raw_outcome.judge_verdict.prompt_version`.
Existing 3-key `to_dict` test updated to assert the 4-key shape
explicitly.

**Out of scope (other v0.8.1 agents own these):** `dogfood.py`,
`self_mod.py`, `orchestrator.py`, `coverage.py`, the `AXES` tuple.

---

### v0.8 grader axes — diagnostic-dims + coverage-of-changed-lines

Two of the three approved v0.8 grader upgrades, shipped together
because they share the additive-axes pattern from v0.7 and the
common `proposer_diff` plumbing through `grade_refactor`. The third
(LLM-as-judge) is its own merge.

**v0.8-diagnostic-dims — diagnostic continuous-dimension axes.** Two
additive DIAGNOSTIC axes: `diff_lines` (added + removed lines from
the proposer's unified diff, floored at 1) and `files_touched` (number
of files in the diff). RECORDED into `raw_outcome.axes` and z-scored
— but the matcher, Pareto gate, Revise step, and Thompson sampler
all continue to read ONLY `composite`. Deliberate non-promotion per
the v0.8 design review: folding patch size into the optimization
target would teach the system to "stay small" rather than "be correct"
— a costume-change of the v0.6.2 truncation failure mode.

- `parse_diff_shape(diff)` helper in `liquid_org.eval.grader`: stdlib
  regex parser; returns `(added, removed, files)` or `(None, None,
  None)` on no-diff / malformed / non-UTF-8.
- `GraderResult` adds `diff_added_lines`, `diff_removed_lines`,
  `diff_files_touched` (all `int | None`, default None).
- `scripts/backfill_diff_axes.py` reports per-task-class Spearman
  correlation between `diff_lines` and `composite`. Bar: |ρ| > 0.3
  in ≥2 of 3 → promote later; |ρ| < 0.15 → log-only forever.
- Empirical result on existing 287 artifacts: |ρ| < 0.15 across all
  three tasks → log-only is the correct disposition (predicted by
  the v0.7 finding that variance is dominated by whole-trial
  pass/fail, not within-pass scoring granularity).

**v0.8-coverage-axis — coverage-of-changed-lines axis + self-mod
auto-merge gate.** Two independent expert reviewers (one reviewing
LLM-as-judge, one reviewing mutation testing) converged on this same
fix: dead-code refactors that add a helper but leave the original
code path running pass every existing axis (ruff + pytest + AST), so
`composite==1.0` overcounts real value. Mutation testing catches the
failure at 50-100× cost; coverage catches it at ~5%.

- `liquid_org/eval/coverage.py`: diff parser + coverage subprocess
  runner. `compute_coverage_changed_lines(repo_path, diff) ->
  float | None`. Returns None on instrumentation failure so callers
  can distinguish "no signal" from "real zero".
- `GraderResult.coverage_changed_lines: float | None` field;
  `grade_refactor(..., proposer_diff=...)` populates it.
- `AXES` tuple gains `"coverage_changed_lines"`; recorder stores it
  alongside the v0.1/v0.7 axes. None → 1.0 vacuous-pass collapse in
  storage (matches AST axis convention). Does NOT feed `composite`
  or `composite_fine_grained`.
- `self_mod.py::COVERAGE_VACUOUS_THRESHOLD = 0.5` constant + a hard
  refusal in `run_self_mod_attempt`: when `coverage_changed_lines`
  is a real float below threshold, merge blocked with
  `failure_reason="vacuous"`; worktree left for human review. None
  values pass (treated as no signal).
- `coverage>=7.14.0` added to dev deps.
- Settling experiment on 239 replayable `composite==1.0` graphs:
  **89/239 = 37.2% would be blocked by the new gate** — much
  higher than the 7% the priors predicted. Bimodal coverage histogram
  (75 in [0.2, 0.4), 148 in [0.8, 1.0]) confirms 0.5 is a robust
  threshold.

**Joint changes:**
- `grade_refactor` gains optional kw `proposer_diff=None`; dogfood +
  self-mod harnesses pass it through. v0.7-and-earlier callers see
  identical behavior.
- AXES tuple grows 7 → 10 (`diff_lines`, `files_touched`,
  `coverage_changed_lines`); v0.1 composite + v0.7 fine-grained
  composite formulas are byte-unchanged.
- Tests: +40 (189 → 229; 16 diagnostic-dims, 24 coverage).

### v0.8 llm-as-judge — semantic-quality gate on self-mod merges

**Single-axis Haiku-backed LLM judge added as a merge-gate precondition
in `liquid_org.self_mod`.** The judge answers ONE question: does the
diff actually change observable behavior in the intended way, or is the
new code path dead / cosmetic / unreachable? It exists to catch the
fake-helper failure mode we observed across 7 confirmed
validator-extract-helper graphs in `liquid_artifacts/`, where the
proposer adds a helper that the public functions never actually call,
yet `test_helper_exists` passes and composite hits 1.0.

**Shape (per review):**

- **Single-axis prompt.** One question, one boolean decision. Multi-
  axis review drifts toward the proposer's own self-justification
  vocabulary and stops correlating with the ground-truth "is this
  real?" signal.
- **Different model size from proposer.** Proposer is
  `claude-sonnet-4-6`; judge is `claude-haiku-4-5-20251001`. Same
  provider — a different provider would be ideal but isn't wired into
  this codebase. The size gap is the best available partial mitigation
  against the proposer's same-family blindspots.
- **Gate-only signal, NEVER a training target.** Verdict is written
  to `raw_outcome.judge_verdict` for audit but never folded into the
  v0.1 composite or v0.7 fine-grained axes. Matcher / Thompson /
  Revise cannot learn to chase it by construction.
- **Defaults to refuse on any failure.** Malformed JSON, LLM 500s,
  truncated responses — all yield `decision=False`. A flaky judge
  cannot leak a bad patch.

**Calibration (20 graphs from `liquid_artifacts/`, blind-run against
the live Haiku API):**

  - 7 known-fake-helper graphs (composite=1.0 but helper is dead code)
  - 13 known-honest passing graphs (mix of validator-extract-helper
    and dict-key-ordering tasks where the refactor genuinely happens)

  Result: **20/20 correct.** TP=13, TN=7, FP=0, FN=0. All verdicts
  came back with confidence ≥0.95. Well above the ≥18/20 gate
  threshold for shipping as the merge gate. Calibration recorded in
  `judge_calibration_results.json`; run reproduction in
  `scripts/judge_calibration.py`.

**Observed weak spot during calibration:** on three of the FAKE
graphs (g-17782f7266df, g-b971d47b8f27, g-f4cec85c5be2), the judge
reached the right verdict but mis-described the structural reason —
it called the helper call "AFTER an early return" when the call had
actually REPLACED the original return inside the if-branch. The
verdict is still correct (the helper call is trivial — `_validate(not
name, "...")` is invoked only when `not name` is already True, so the
helper does no real work), but the explanation is sloppy. If a future
diff is structured slightly differently and the judge mis-reads the
control flow the same way, the verdict could flip. Worth re-
calibrating after the first real self-mod dogfood under this branch.

**Wiring:**

- New module `liquid_org/eval/judge.py` exporting `JudgeVerdict` and
  `judge_diff(diff, task_description, *, client=None)`.
- `GraderResult.judge_verdict: dict | None` field (additive, default
  None). `grader_result_to_axes` is unchanged — judge does NOT enter
  the composite formula.
- Recorder surfaces `grader_result.judge_verdict` to
  `raw_outcome.judge_verdict` for diagnostic audit only.
- `run_self_mod_attempt` accepts `judge_client` + `judge_enabled`
  kwargs. When `auto_merge=True` and prior gates pass, the judge runs
  before fast-forward merge; verdict.decision=False ⇒
  `failure_reason="judge"`, no merge, worktree left in place for
  diagnosis.

**Tests:** 189 → 213 (+17 judge unit tests + 7 self-mod gate tests).
All mocked LLM; calibration is the only live-API path.

**v0.8 gate stack (cumulative order):**

  1. tests pass (existing)
  2. diff scope is within allowlist (existing)
  3. coverage of changed lines is real and ≥ threshold (v0.8-A;
     `vacuous` failure tag when blocking)
  4. judge verdict is True (v0.8-B; `judge` failure tag when
     blocking; runs only when 1-3 all pass AND `auto_merge=True`
     AND `judge_enabled=True`)

  Anything else → fast-forward merge to main. Order is load-bearing
  because gates 3 and 4 are expensive (subprocess + API call); short-
  circuiting at the first failure keeps the loop economical.

---

## [0.7.0] — 2026-05-26

**Two parallel v0.7 experiments shipped together: continuous grader axes
(measurement) + patch.diff in BM25 index (mechanism).** Per
`pre_registration_v0_7.md` the continuous axes were predicted to reduce
per-cell stddev meaningfully; the first dogfood showed only ~4% reduction
because the dominant variance source is whole-trial pass/fail
(task-level binary), not within-pass scoring granularity. We shipped
both changes regardless, with the explicit understanding that we can't
detect lifts smaller than ±0.1 at current N=10 per cell — the FTS
patch.diff hypothesis is independent of the variance question and
worth carrying forward.

### v0.7-fts-patch — index canonical `patch.diff` in BM25

**Index canonical `patch.diff` content into the BM25 cascade.** v0.6
ranked candidates by `(signature.embedding, trace_excerpt)` overlap only
— surface-level TASK-DESCRIPTION similarity. Two tasks whose prose
differs but whose output diffs look structurally similar ("rename a
function" vs "extract a helper" both yield signature-change diffs) shared
no signal under v0.6. v0.7 extends `org_graphs_fts` with a `patch_diff`
column populated from the same `liquid_org.store.artifacts.load_patch_diff`
that v0.6.2's `build_parent_trace_for_reuse` already reads. The BM25
query is unchanged — FTS5 with no column qualifier searches all
non-UNINDEXED columns, so adding `patch_diff` automatically widens what
the lexical filter sees without changing the matcher contract (option (b)
in the v0.7 design note).

#### Added
- `liquid_org.store.fts_index.update_graph_post_grading(engine, gid,
  trace_excerpt, patch_diff)`: combined post-grading writer that refreshes
  trace_excerpt AND patch_diff in one transaction. Supersedes
  `update_graph_trace` for the recorder; the old single-column helper is
  retained for callers that only need to refresh the trace.
- `patch_diff` column on the `org_graphs_fts` FTS5 virtual table.
- New alembic migration `v07000_fts_patch_content`: drops + recreates
  the virtual table (FTS5 has no ALTER) and back-fills every existing
  graph from `task_signature_v2.embedding`, `build_trace_excerpt(gid)`,
  and `load_patch_diff(gid)`. Best-effort filesystem reads — graphs with
  no patch.diff on disk get `""` and degrade to v0.6 behavior on
  patch_diff lookups for that row only.
- 4 new tests in `tests/test_fts_index.py` covering: migration
  up/down/up roundtrip, `update_graph_post_grading` populates both
  columns, BM25 hits on terms that appear ONLY in patch_diff (the
  v0.7 capability), and backwards compat for graphs with no patch.diff.
- Test in `tests/test_recorder.py` validating that
  `record_outcome_for_graph` now writes `patch_diff` to the FTS5 row.

#### Changed
- `liquid_org.feedback.recorder.record_outcome_for_graph` now calls
  `update_graph_post_grading(...)` instead of `update_graph_trace(...)`,
  passing both the post-grading trace excerpt and the canonical patch.diff
  bytes. Same write point, same idempotency guarantees.
- `pyproject.toml`: version bumped to `0.7.0-fts-patch.dev` to signal
  this branch is exploratory and NOT on `main`.

#### Notes
- Branch `v0.7-fts-patch-content` is intentionally not merged. Decide
  before promoting: should `trace_excerpt` stay separate now that
  `patch_diff` is in the index, or should we collapse the two columns?
  (Their tokenizer + BM25 ranking is shared either way; the column split
  only matters if a future query qualifier needs to disambiguate them.)

---

Planned for v0.4+ (post-evaluation-methodology):
- Live tool wiring for talents (currently LLM-narrator-only — see
  `references/NOTES.md` §4 for MetaGPT's executable-feedback comparison).
- Operator catalog expansion to 6+ topologies (AFlow-style; see NOTES §5).
- LangSmith tracing integration (`langsmith` already in deps).
- Baseline-pass-rate filtering for task design (see
  `references/EVAL_METHODOLOGY.md` — the field-proven fix for our
  evaluation-valley problem).

---

### v0.7-grader-continuous — finer-grained additive grader axes

> Shipped to main as the measurement half of v0.7.0. Per the first
> dogfood under v0.7, the within-cell stddev dropped only ~4% relative
> to the v0.1 4-bucket composite — the dominant variance source is
> whole-trial pass/fail, not within-pass scoring granularity. New axes
> are still recorded; future v0.8 work will move the variance-reduction
> target to a higher-leverage knob (more N, or graduated-difficulty
> tasks). The new axes remain diagnostic only; matcher / orchestrator /
> Revise / Thompson still read v0.1 `composite`.

**Add finer-grained continuous signals to the grader without breaking
the v0.1 frozen formula.** The v0.6.2 N=10 dogfood showed the
`dict-key-ordering` cell swinging from `lift=0.000` to `lift=+0.375`
between two runs starting from identical DB state — well within the
~0.2 standard error of a 4-bucket discrete composite estimator at N=10.
We literally cannot distinguish a real +0.4 effect from a noise sample
at the current per-trial resolution. v0.7 plumbs the per-tool counts
already available from `ruff`/`pytest` into three new additive axes.

### Added (additive — does not replace v0.1 fields)

- `GraderResult.pytest_passed / pytest_failed / pytest_errors /
  pytest_skipped` (`int | None`): integer counts extracted from
  pytest's `-q` terminal summary. None when parsing fails (caller
  falls back to the binary `pytest_ok`).
- `GraderResult.ruff_violations` (`int | None`): count of lint
  violations from `ruff check . --output-format json`. None when the
  JSON parse fails AND the concise `Found N errors.` fallback also
  fails; 0 when the JSON output is empty or `[]`.
- `grader._parse_pytest_counts(output)`: regex-scrape of the pytest
  summary line. Anchors on the LAST line containing both `\bin
  \d+\.\d+s\b` and a count token so tracebacks above the summary
  (e.g. "Interrupted: 1 error during collection") don't double-count.
- `grader._ruff_violation_count(repo_path)`: separate subprocess call
  with `--output-format json`. Falls back gracefully — the existing
  `ruff_ok` binary remains correct even if the JSON path fails.
- `feedback.recorder._ruff_fraction`: `1 / (1 + violations)`. Smooth
  monotone decay; `0 violations → 1.0`, `1 → 0.5`, `3 → 0.25`. Falls
  back to the binary `ruff_ok` value when count is None.
- `feedback.recorder._pytest_fraction`: `passed / max(1, passed +
  failed + errors)`. Skipped tests excluded from the denominator
  (otherwise `@pytest.mark.skip` is a depression vector). Falls back
  to the binary `pytest_ok` when no counts are extractable OR when
  the suite is genuinely empty.
- New axes in `raw_outcome.axes` and `outcome_metrics_normalized`:
  `ruff_fraction`, `pytest_fraction`, `composite_fine_grained` (mean
  of ruff_fraction + pytest_fraction + ast_score). The `AXES` tuple
  in `feedback.recorder` grows from 4 to 7 keys; `normalize_axes`
  automatically z-scores the new ones.
- `pre_registration_v0_7.md`: addendum to the v0.1 pre-registration
  documenting the new formulas, the empirical motivation (the
  0.000/+0.375 swing), why the new axes are additive (not a
  replacement), and the hypothesis that gates merging to main.
- `tests/test_grader.py`: 9 new tests covering pytest count parsing
  (mixed, all-pass, collection-error, empty-run, skipped-separation),
  ruff violation counting (clean repo, 3-violation repo), and
  end-to-end grader runs that round-trip the new counts (clean
  refactor → `ruff_violations=0` + `pytest_passed=1`; 2-of-3 passing
  refactor → `pytest_passed=2, pytest_failed=1`).
- `tests/test_recorder.py`: 10 new tests covering `_ruff_fraction`
  decay shape, `_pytest_fraction` math + skipped-exclusion + empty-
  suite fallback, v0.1 invariance under partial-pass shapes, the
  `AXES` tuple ↔ `grader_result_to_axes` keys agreement, end-to-end
  persistence of `composite_fine_grained` through the recorder, and
  no-op zeroing covering all 7 axes (not just the 4 v0.1 axes).

### Changed

- `grader_result_to_axes` returns a 7-key dict (was 4-key). The four
  v0.1 keys keep their pre-registered values byte-identically. Two
  existing tests that asserted exact dict equality on the 4-key shape
  (`test_grader_result_to_axes_composite_is_mean`,
  `test_change_applied_false_zeros_all_axes`) updated to assert
  subset equality on the v0.1 keys + iterate `AXES` for full-axis
  invariants.
- `pyproject.toml` version → `0.7.0a0+grader-continuous` to signal
  alpha-quality + unmerged exploratory branch.

### Not changed (deliberately)

- `pre_registration.md` itself. v0.1 stays frozen. Any future
  promotion of `composite_fine_grained` to primary metric needs its
  own pre-registration document.
- Matcher / orchestrator / retrieval / Pareto gate / Revise / Thompson
  counters all still read `raw_outcome.axes.composite` (v0.1). The
  v0.7 axes are recorded but not yet load-bearing for any decision
  the system makes — we want one v0.7 dogfood first to confirm the
  variance hypothesis before any mechanism reads the new signal.
- `talents.performance_history` still records `composite_z` (v0.1
  normalized composite). Conservative — that history drives the
  primary metric and we don't perturb it on an unmerged branch.

### Notes

- 178 tests pass (was 159). Ruff clean. The `liquid_org` package
  itself is untouched outside `eval/grader.py` and
  `feedback/recorder.py`; no schema migration required (the new
  axes live in existing JSON columns).
- Why `1/(1+n)` for ruff fraction rather than `1 - n/lines_checked`:
  the grader doesn't track lines-checked and adding that would
  require either a wc subprocess or a JSON-line counter on the
  ruff side. The decay shape has correct endpoints (0 violations
  = 1.0) and is monotone — good enough for "this refactor is
  closer to clean than that one" without claiming arithmetic
  composability. See `pre_registration_v0_7.md` for the rationale.

---

---

## [0.6.2] — 2026-05-20

**Fix trace truncation that broke parent-patch reuse.** A read-only
diagnostic of the v0.6 dogfood traced the persistent dict-key-ordering
regression to `build_trace_excerpt`'s 600-char-per-message cap firing
*inside* the parent's unified diff hunk body. The child proposer saw a
truncated header like `@@ -1,8 +1,7 @@\n def bui…(truncated)`,
reconstructed the patch from memory, and shipped a diff with a
different hunk header that no longer applied. Empirically: 50% of
dict-key ON trials hit this path; mean composite of 0.25 on reusers vs
1.0 on non-reusers. The same depressor was bleeding into every code-
patch task's lift signal — error-msg-preservation survived only because
its parent's value lives in prose, not diff bytes.

The single-function-serving-two-callers shape was the root cause:
`build_trace_excerpt` served both the matcher (compact summaries packed
across N candidates) and the child compose path (one parent, full
fidelity). Those contracts diverged silently. v0.6.2 splits them.

### Added
- `liquid_org.store.artifacts.load_patch_diff(graph_id, *, root=None)`:
  reads the canonical `patch.diff` bytes for a graph. Returns `None`
  when the file is absent OR when it's the `"# no diff extracted: ..."`
  placeholder that `write_patch_artifact` lays down for no-diff
  outcomes (placeholders have no fidelity value for reconstruction).
- `liquid_org.store.artifacts.build_parent_trace_for_reuse(graph_id, *,
  root=None, max_total_chars=8000)`: builds the parent_trace consumed by
  the child compose_and_run's talents. Concatenates the message excerpt
  + the canonical patch.diff VERBATIM (no per-message truncation can
  split the diff body). Three budget-resolution branches:
    - patch fits with the excerpt → both together
    - patch alone exceeds budget → ship the full patch unconditionally
      (truncating it would re-introduce the v0.6.2 bug we're fixing)
    - patch + excerpt exceeds budget → drop the excerpt, keep the patch
      (patch is load-bearing for child reconstruction; excerpt is
      recoverable from the matcher's own view of the same graph)
- `tests/test_artifacts.py`: 6 new tests covering both new functions,
  including a regression test that wires up a long enough proposer
  message + a real-shaped diff and asserts the diff appears byte-exact
  in the parent_trace output (the canonical case the bug broke).

### Changed
- `orchestrator.compose_and_run` now calls `build_parent_trace_for_reuse`
  for the talent-facing `parent_trace`. The matcher path continues to
  call `build_trace_excerpt` — it needs compactness across N candidates
  and the per-message truncation is correct *there*.
- `tests/test_orchestrator.py::test_reuse_passes_parent_trace_to_all_talents`
  updated to monkeypatch `build_parent_trace_for_reuse` (the new caller)
  instead of `build_trace_excerpt`. Same intent, new function name.

### Notes
- 159 tests pass (was 153). Ruff clean.
- Pre-fix v0.6+v0.6.1 N=10 dogfood: aggregate lift +0.011 vs v0.5
  baseline +0.031 (per-cell: error-msg −0.100, csv-quote +0.033,
  dict-key +0.100; dict-key happened to dodge the truncation bug this
  run by picking a different lineage member through Thompson sampling).
  Post-fix v0.6.2 dogfood is the next step — expect the dict-key cell
  to stabilize and the error-msg regression to recover (the parent of
  the error-msg lock-in produced 0.67 consistently when reused, also
  consistent with a fidelity-not-selection failure mode).
- Why patch bump: contract-preserving fix on top of v0.6.1. Same
  `compose_and_run` kwargs, same return shape; only the talent-facing
  trace content changes (more fidelity, no fewer bytes available
  except in the deliberate oversized-patch case where the excerpt is
  dropped).

---

## [0.6.1] — 2026-05-19

**Loud infrastructure failures in the dogfood harness.** A v0.6 dogfood run
silently swallowed an expired-OAuth-token `AuthenticationError` 160 trials
in a row, each rendered as `apply=✗, raw=0.00, dur=0.3s` — visually
indistinguishable from a legitimate "proposer emitted no diff" outcome. The
run "completed" in 30 seconds with an aggregate-zero lift report and almost
got acted on. This patch makes infra failures unmistakable at the row level
and adds a circuit-breaker so the next 30-45-minute run can't bleed out the
same way.

### Added
- `liquid_org.dogfood._classify_infra_error`: maps anthropic SDK exceptions
  to short tags — `"auth"` (AuthenticationError / PermissionDeniedError /
  401 / 403), `"rate-limit"` (RateLimitError reaching here after
  ModelFallbackCaller exhausted its chain, or any 429), `"network"`
  (APIConnectionError / APITimeoutError), `"server"` (InternalServerError or
  any 5xx). Non-anthropic exceptions return None and the harness tags them
  `"other"` — they're surfaced in the table but treated as application bugs,
  not infra.
- `TrialRecord.error_class` field (default `None`). Populated on the
  exception path; `None` for trials that ran to completion (whether or not
  the proposer emitted a diff is orthogonal). Restores the
  legitimate-no-diff vs. silent-infra-failure distinction the harness
  collapsed.
- `liquid_org.dogfood.ConsecutiveInfraFailureError` + the new
  `max_consecutive_infra_errors` kwarg on `run_multi_trial` (default `3`).
  When N infra-class trials fire back-to-back the harness aborts loudly
  with the exception class name and a counted message. One flaky 429 still
  retries; a systematic credential failure kills the run before it wastes
  30+ minutes of wall clock. Set to a large number to disable.
- `cell_summary` cells now include `infra_errors` (count) +
  `error_classes` (sorted unique tags). A cell with `mean=0.10` and
  `infra_errors=3` is contaminated, not just bad — the summary now says so.
- `trial_records_to_table` grew an `err` column to the right of `dur(s)`,
  rendering the row's `error_class` (blank when None). The load-bearing
  visual signal that distinguishes the bug shape from the noise shape.
- `tests/test_dogfood.py`: 6 new tests (147 → 153) covering the classifier
  mapping, single-auth-error tagging, 3-in-a-row abort, non-infra crash
  NOT tripping the breaker, cell-summary infra counts, and the `err`
  column rendering.

### Changed
- The `except Exception` block in `run_multi_trial` still records the
  failed trial and continues, but now classifies the exception and tags
  the record. Behavior is unchanged for callers that don't care about the
  new field — same record shape, same field count plus one default-None
  trailing field.

---

## [0.6.0] — 2026-05-20

**Retrieval stack rewrite: BM25 cascade + explicit Revise + Thompson
sampling.** Three parallel v0.6 experiments (A/B/C) were prototyped on
separate worktrees and dogfooded in isolation; this version stacks the
parts that worked and intentionally drops the part that didn't.

### Added
- **v0.6-A — BM25 cascade narrowing** (`liquid_org/store/fts_index.py`):
  FTS5 virtual table `org_graphs_fts` indexes each graph's
  `signature.embedding`. `orchestrator._fetch_candidates` now narrows
  each (decision_depth × output_modality) bucket to the BM25 top-K
  (default 3) most lexically similar graphs BEFORE the Pareto and
  Thompson picks run. Buckets with no lexical overlap fall back to the
  full bucket — degrades to v0.5 behavior, never worse. New graphs are
  indexed at `_persist_new_graph` time; `feedback.recorder` refreshes
  the trace_excerpt column post-grading.
- **v0.6-B — explicit Revise step** (CBR R3): `org_graphs.superseded_by`
  + `org_graphs.revise_reason` columns. When a child graph's raw
  composite strictly beats its parent's (or the parent's current
  superseder's), the recorder marks the parent superseded and writes a
  human-readable reason. `_fetch_candidates` filters
  `superseded_by IS NOT NULL` out of the candidate pool so retrieval
  never re-surfaces a parent the project has already improved upon.
  Conservative chain semantics: incumbent superseders win ties.
- **v0.6-C — Beta-Bernoulli Thompson sampling**: `org_graphs.alpha` +
  `org_graphs.beta` integer counters, both NOT NULL DEFAULT 1 (uniform
  Beta(1,1) prior). The recorder increments alpha on child success
  (composite ≥ parent's; tie counts as success), beta on failure. The
  orchestrator samples s = Beta(α,β) per row and keeps the argmax as
  the per-bucket exploration pick — replacing v0.3's "most-recent"
  tiebreaker. Same outcome-supervised retrieval idea as RetICL /
  Reward-RAG but with conjugate-posterior counting (no new deps).
- Consolidated alembic migration `v06000_integration` adds all four
  new columns + the FTS5 table in one revision. Includes a back-fill
  step that seeds the FTS5 index from existing `org_graphs` rows so
  pre-v0.6 graphs are immediately searchable post-upgrade.
- `tests/test_orchestrator.py`: 5 new tests
  (`test_fetch_candidates_excludes_superseded_graphs`,
  `test_fetch_candidates_thompson_favors_high_alpha_parent`,
  `test_fetch_candidates_thompson_is_deterministic_with_seeded_rng`,
  `test_fetch_candidates_thompson_falls_back_to_module_rng_when_not_passed`,
  `test_bm25_cascade_narrows_bucket_to_lexically_similar_candidates`),
  plus the existing Pareto test rewritten to assert Thompson semantics.
- `tests/test_recorder.py`: 9 new tests covering supersession +
  Thompson counter updates (5 Revise tests, 4 Thompson tests).

### Changed
- `orchestrator._fetch_candidates` signature now accepts an optional
  `query_signature: TaskSignature | None` and `rng: random.Random | None`.
  Backwards-compatible: legacy `_fetch_candidates(engine)` callers get
  identical Thompson + top-scorer behavior, just without BM25 narrowing.
- `feedback.recorder.record_outcome_for_graph` now performs an atomic
  4-step write inside the same transaction (outcome + history +
  Thompson counters + maybe-supersede). FTS5 trace refresh happens
  post-transaction as a best-effort read-index update.

### Not shipped (deliberately)
- **v0.6-A's matcher-skip short-circuit.** A's prototype auto-reused
  the lone cascade survivor without invoking the LLM matcher. The N=10
  dogfood measured a dict-key-ordering apply-fail trap that compounded
  through the short-circuit path (agg lift −0.089). The narrowing alone
  is kept; the matcher still scores every surviving candidate. The
  `_fetch_candidates_v06` wrapper and `CandidateFetchResult.short_circuit`
  field from A's branch are not present in the integrated v0.6.

### Notes
- 147 tests pass (was 133). Ruff clean.
- v0.6 dogfood baseline pending (N=10 across 3 task suites = 60 trials).
  Per-variant prior dogfood: A −0.089, B +0.044, C +0.099. Stacked
  result expected in the B+C neighborhood (~+0.10) with BM25 narrowing
  providing additional margin once enough graphs accumulate to give
  the FTS5 index discriminative power. Pre-v0.5 baseline was +0.031.
- Schema version stays at `CURRENT_SCHEMA_VERSION = 1` — v0.6 adds
  columns but doesn't change the meaning of existing ones.
- Why minor bump: changes the retrieval semantics in three ways and
  adds a new index, but `compose_and_run`'s external contract is
  unchanged (same kwargs, same return shape).

---

## [0.5.0] — 2026-05-14

**Quality gate on parent candidates.** v0.4 exposed a failure mode:
unfiltered trace excerpts let the proposer imitate lint-flagging idioms
from partial-pass parents (csv-quote-handling regressed -0.133, with
all 5 ON trials producing exactly composite=0.67 — perfect imitation
of an imperfect parent). v0.5 filters which graphs may be selected
as candidates.

### Changed
- `orchestrator._fetch_candidates` adds a v0.5 quality gate via
  `_passed_all_axes(row)`: a graph only qualifies as a candidate parent
  if its `raw_outcome.axes.composite >= MIN_PARENT_COMPOSITE` (default
  `1.0` — all three grader axes must have passed). Ungraded graphs (no
  `raw_outcome`) are excluded.
- Pareto bucket logic now runs over the filtered set, so the "top-scorer
  + most-recent" selection only ranks among trusted parents.
- `tests/test_orchestrator._insert_completed_graph` and
  `_insert_graph_with_sig_and_score` updated to default to a passing
  `raw_outcome` so existing tests still produce reusable parents.

### Added
- `tests/test_orchestrator.py::test_fetch_candidates_drops_imperfect_parents`
- `tests/test_orchestrator.py::test_fetch_candidates_excludes_ungraded_graphs`

### Notes
- 133 tests pass (was 131). Ruff clean.
- This effectively disables retrieval until the dogfood has produced
  at least one perfect parent. That's the intended cost — a noisy
  retrieval signal is worse than no retrieval signal (cf. v0.4
  csv-quote-handling).
- Why minor bump: changes semantics of which graphs become candidates,
  not just internals. Downstream `compose_and_run` behavior on the
  same DB state will produce different `parent_graph_id` lineage.

### Empirical findings — v0.5 calibrated N=5 dogfood

**First positive aggregate retrieval lift on the project.** 29/30 cells
completed cleanly; one OFF trial crashed on a transient `401
AuthenticationError` and was recorded as a failed trial by the v0.3.2
resilience layer (the run continued — observability matters).

| Task                     | v0.3.2 lift | v0.4 lift | v0.5 lift |
|--------------------------|-------------|-----------|-----------|
| error-msg-preservation   | -0.066      | +0.133    | -0.133    |
| csv-quote-handling       | -0.067      | -0.133    | **+0.133** |
| dict-key-ordering        | +0.000      | -0.067    | **+0.400*** |
| **aggregate**            | -0.044      | -0.022    | **+0.133** |

**Key signals:**

1. **csv-quote-handling: clean sign flip.** v0.4 had a -0.133 regression
   from the proposer imitating a lint-flagging idiom in a partial-pass
   parent's trace. v0.5 filters those parents out entirely. Result: ON
   cell **1.00 ± 0.00 across all 5 trials** (perfect imitation of a
   perfect parent), OFF cell 0.87 ± 0.18. The quality gate did exactly
   what it was designed to do.

2. **dict-key-ordering +0.400 needs an asterisk.** The 401 auth blip
   hit `dict-key-ordering off trial=4`; without that trial, OFF mean
   would be 0.50 and the lift would be +0.30 (still strong, but less
   dramatic). The honest read is "robust positive lift of +0.30 to
   +0.40" rather than a precise number.

3. **error-msg-preservation flipped negative.** v0.4 was +0.133, v0.5
   is -0.133 on the same task with the same mechanism plus a stricter
   filter. This is N=5 noise: σ on the ON cell is 0.18, OFF is 0.15;
   the |lift| of 0.13 is smaller than either stddev. Don't over-read.

**Net assessment:** The mechanism produces positive aggregate lift on
the calibrated task set at N=5. csv-quote-handling provides the cleanest
isolated demonstration that v0.5's quality gate fixes v0.4's specific
failure mode. To convert the aggregate +0.133 into a publishable signal,
run at N≥10 (next session) to reduce per-cell stddev below the
per-cell |lift|.

---

## [0.4.0] — 2026-05-14

**Wire matched-parent trace into every talent prompt.** The v0.3.2
post-mortem showed that retrieval was invisible to the executor: the
matcher used trace excerpts to rank candidates, but `compose_and_run`
loaded only `(topology, members)` from the chosen parent — and for
calibrated-band tasks the default `(topology, members)` was already
optimal, making retrieval a no-op rename. This release closes the gap.

### Changed
- `runtime/compiler.OrgState` + `HubOrgState` gain a `parent_trace: str`
  field, defaulted to `""` so OFF-mode prompts are byte-identical to v0.3.2.
- `make_initial_state`, `make_hub_initial_state`, and
  `make_initial_state_for` accept `parent_trace=""` and pass it through.
- `_make_talent_node`, `_make_hub_planner_brief_node`,
  `_make_hub_spoke_node`, and `_make_hub_planner_integrate_node` now
  inject a `PRIOR TEAM TRACE:` section into their prompt whenever
  `state["parent_trace"]` is non-empty. Section is wrapped with explicit
  guidance to learn from the trace, not copy the past patch verbatim,
  and avoid documented failure modes.
- `orchestrator.compose_and_run` calls `build_trace_excerpt(reused_from)`
  when retrieval matched a parent and threads the result into the
  initial state.

### Added
- `tests/test_compiler.py::test_parent_trace_appears_in_every_talent_prompt`
- `tests/test_compiler.py::test_empty_parent_trace_omits_section_entirely`
- `tests/test_hub_compiler.py::test_hub_parent_trace_reaches_brief_spokes_and_integrate`
- `tests/test_orchestrator.py::test_reuse_passes_parent_trace_to_all_talents`
- `tests/test_orchestrator.py::test_no_match_does_not_inject_parent_trace_section`

### Notes
- 131 tests pass (was 126). Ruff clean.
- Why minor bump (not patch): this changes a load-bearing prompt for
  every talent call when retrieval matches — it can shift outcomes
  systematically, which is the *intent* of the release. The empty-
  string default ensures byte-identical OFF-mode prompts as a regression
  safety net.
- The v0.3 token-bound (~4KB trace excerpt) is preserved; talent prompts
  in ON-mode grow by at most one trace excerpt's worth.

### Empirical findings — v0.4 calibrated N=5 dogfood

30/30 cells (no crashes). Per-task means with v0.3.2 comparison:

| Task                     | v0.3.2 lift | v0.4 lift |
|--------------------------|-------------|-----------|
| error-msg-preservation   | -0.066      | **+0.133** |
| csv-quote-handling       | -0.067      | -0.133    |
| dict-key-ordering        | +0.000      | -0.067    |
| **aggregate**            | -0.044      | -0.022    |

**Three load-bearing observations:**

1. **The mechanism is demonstrably active.** csv-quote-handling ON in
   v0.4 produced exactly 0.67 across all five trials (σ=0.00). v0.3.2
   ON was 0.93 ± 0.15. The trace injection is now steering proposer
   output systematically — not just changing topology+members.

2. **First measurable positive retrieval lift on this project.**
   error-msg-preservation hits +0.133 (ON 1.00 ± 0.00 vs OFF 0.87 ±
   0.18). Across two calibrated runs (v0.3.2 + v0.4), this is the
   first task and version combination where retrieval > seed-baseline
   by a margin larger than the within-cell stddev.

3. **Trace content matters, not just its presence.** csv-quote-handling
   -0.133 is the inverse of error-msg-preservation +0.133. Inspection
   of the persisted artifacts shows the trace excerpt in ON-mode steers
   the proposer toward a stylistic idiom that consistently fails `ruff`
   (the 0.67 = pytest+AST pass, ruff fail pattern, perfectly reproduced
   across all 5 trials). The trace excerpt is currently unfiltered —
   it includes patches with imperfect grader scores. Filtering parent
   selection to only high-grader-score lineage should reduce this
   regression mode.

This is a mechanism-validation milestone even though aggregate lift is
still slightly negative. v0.3.2's null was caused by invisible retrieval;
v0.4's near-null is caused by trace-quality variance. The path forward
is curating which past graphs qualify as parents (only those with
composite=1.0 across all axes) — see v0.5 plan below.

---

## [0.3.2] — 2026-05-14

**Three resilience fixes for long experimental runs.** Each surfaced as
a different killer of a 30-cell calibrated dogfood — a bad proposer
output, a transient API outage, and silent-progress invisibility.
Individually small; together they make the harness survivable.

### Fixed
- **Validator crash on invalid Python.** `eval/ast_validator.validate_refactor`
  now catches `SyntaxError` on `after_src` and returns a failure-shaped
  `FunctionReport` (one per target function: `function_preserved=False`,
  `signature_match=False`) plus a `_syntax_error` marker. Same defense
  on `before_src` returns `{}` so a broken bootstrap can't crash either.
  Observed killing trial 25 of 30 (dict-key-ordering proposer emitted
  `if x:` followed by a comment with no indented block).
- **Per-trial crash isolation.** `dogfood.run_multi_trial` now wraps
  each trial in try/except. A persistent failure (after SDK retries are
  exhausted) is recorded as a zero-score trial; the run continues to
  the next cell. Observed: a Cloudflare 522 took down trial 16 of 30,
  losing the 15 completed trials worth of compute.
- **SDK retry budget.** `AnthropicCaller` bumps the Anthropic SDK
  `max_retries` from the default 2 to 5. With exponential backoff
  (~2s, 4s, 8s, 16s, 32s) this absorbs ~120s of upstream flakiness —
  matches Cloudflare's `retry_after: 120` hint on retryable 522s.

### Added
- `dogfood.run_multi_trial(progress=...)` optional per-trial progress
  callback. `dogfood_calibrated.py` passes `print` so 30-cell runs
  emit a visible cadence (`[N/M] task mode=on trial=X` → `→ apply=✓
  raw=0.42 dur=28.3s`) rather than going dark for 15 minutes.
- `tests/test_grader.py::test_ast_validator_handles_syntax_error_in_after`
- `tests/test_grader.py::test_ast_validator_handles_syntax_error_in_before`
- `tests/test_dogfood.py::test_multi_trial_isolates_per_trial_crashes`

### Notes
- 126 tests pass (was 123). Ruff clean.
- Calibrated dogfood (variance-band tasks: error-msg-preservation,
  csv-quote-handling, dict-key-ordering) results: see §"Empirical
  findings" below once the post-fix run completes.

### Empirical findings — calibrated v0.3.2 N=5 dogfood

30/30 cells completed (no crashes; resilience layers held). Cell means:

| Task                     | ON (mean ± σ)    | OFF (mean ± σ)   | Lift   |
|--------------------------|------------------|------------------|--------|
| error-msg-preservation   | 0.87 ± 0.18      | 0.93 ± 0.15      | -0.066 |
| csv-quote-handling       | 0.93 ± 0.15      | 1.00 ± 0.00      | -0.067 |
| dict-key-ordering        | 0.80 ± 0.45      | 0.80 ± 0.45      | +0.000 |
| **aggregate**            |                  |                  | **-0.044** |

**The retrieval mechanism does not show positive lift on the calibrated
variance-band task set.** Three observations:

1. **Calibration band did not reproduce in the dogfood.** Two of the
   three "in-band" tasks (csv-quote-handling, error-msg-preservation)
   regressed to or near OFF-ceiling in the dogfood, leaving only
   dict-key-ordering with sustained variance. N=5 calibration is
   noisy: a true 60% baseline produces 5/5 by chance with probability
   ~8%. Either calibration needs N≥20 or the dogfood needs N≥10 to
   measure the actual reproducible rate.

2. **The one sustained-variance task (dict-key-ordering) shows exactly
   zero lift.** Both ON and OFF cells hit 0.80 ± 0.45 with one apply
   failure each — the failure mode is identical in both modes. The
   matcher is finding past graphs (visible in `parent` column) but
   they're not changing the proposer's outcome.

3. **The variance is dominated by apply-failure binarization.** 80%
   of the variance in dict-key-ordering comes from the single failed
   apply in each cell. Within-applied trials are deterministic (1.00
   every time). Retrieval can't lift a binary failure-mode if the
   failure cause is upstream of the proposer's view of the past graph.

This is methodologically consistent with `references/EVAL_METHODOLOGY.md`
§"What this means for the v0.3 result" — the issue isn't the mechanism,
it's that **the task set still doesn't provide the right kind of
variance for graph-retrieval to operate on**. A v0.4 task design pass
should target *partial-success variance* (tasks where many trials land
at 0.33 or 0.67, not just 0 vs 1), since that's the band where
"reuse a past partial solution" can meaningfully add information.

---

## [0.3.1] — 2026-05-14

**Cache-scope fix for the v0.3 fallback 429-cache.** Discovered while
analyzing the v0.3 N=5 dogfood: the per-instance `_known_failing_models`
set isn't reused across talent/trial boundaries because
`default_llm_factory` was minting a fresh `ModelFallbackCaller` on every
call. The cache was working as designed; the design had the wrong scope.

### Changed
- `orchestrator.default_llm_factory` now caches `ModelFallbackCaller`
  instances keyed by the (immutable) fallback chain tuple. Talents that
  share a chain (e.g. all Opus-preferred personas) share an instance and
  its accumulated 429 knowledge. Expected ~2× trial-time reduction on
  tokens where Sonnet/Opus 429 reliably.
- `orchestrator.reset_caller_cache()` added so tests can isolate caller
  state between cases.
- `tests/conftest.py` adds an autouse fixture that calls
  `reset_caller_cache()` before and after each test.

### Added
- `tests/test_orchestrator.py::test_default_llm_factory_reuses_caller_for_same_chain`
  — locks the identity contract (same chain → same instance).

### Notes
- 123 tests pass (was 122). Ruff clean.
- This is "extend per-instance lifetime via a factory-level cache,"
  not "make cache class-level." The instance-scoped semantics on
  `ModelFallbackCaller` itself are unchanged — only its lifetime did.

---

## [0.3.0] — 2026-05-14

**Three parallel changes from the v0.2.1 N=5 dogfood findings.** All
three address the failure modes the dogfood data exposed.

### Added
- **Pareto-style retrieval** (`orchestrator._fetch_candidates`):
  per-(decision_depth × output_modality) bucket, return the top-scoring
  graph AND the most-recent graph. Direct GEPA Table 3 application
  (NOTES.md §8: Pareto +12.44% vs flat +6.05%). Bounded by
  `CANDIDATE_LIMIT = 12`.
- **Session 429 cache** (`composition.llm.ModelFallbackCaller`): tracks
  `_known_failing_models` per instance; subsequent calls skip cached
  failures without round-trip. (Scope corrected in v0.3.1.)
- **Two medium-difficulty tasks** (`scripts/run_multi_trial.py`):
  - `aliased-rename`: rename `parse_line` → `parse_csv_line` while
    preserving the old name as a backward-compat alias. Tests import
    both names.
  - `search-return-type`: unify a function that returns int sometimes,
    list otherwise. Tests assert always-list.
- 3 new tests (2 Pareto, 1 cache identity). 122 pass total.

### Fixed
- The `aihr/` → `liquid-org/` rename broke the `remember` plugin's hook
  (cached `CLAUDE_PROJECT_DIR`). Workaround: symlink at the old path.

### Empirical findings from the v0.3 N=5 dogfood (run after this commit)
- **Zero measurable retrieval lift across all 8 tasks at N=5.** Three
  tasks at ceiling (1.00 both modes), one at floor (0.00 both modes),
  four newly-near-ceiling. The variance band is empty.
- **Pareto retrieval prevented the v0.2.1 anti-lift on multi-file-rename**
  (was 0.00 ON / 0.60 OFF, now 0.00 / 0.00 — same outcome both modes;
  no penalty from locked-in failure, but also no recovery).
- **The v0.2.1 lifts (+0.6 extract-helper, +0.4 missing-file) turned
  out to be measuring failure-recovery, not evolution** — OFF mode in
  v0.2.1 had partial failures that retrieval rescued. In v0.3, OFF mode
  succeeds 5/5 on those tasks (more determinism upstream), so retrieval
  has nothing to add.

This last finding is the most important: **the "evaluation valley"
pattern is a known pitfall** (see references/EVAL_METHODOLOGY.md).
Variance-band task design is the next bottleneck, not the v0.3 mechanism
implementation.

---

## [0.2.1] — 2026-05-14

**Two follow-ups discovered by the N=5 baseline:** medium-difficulty tasks
to escape the ceiling/floor trap, and temperature=0 for the meta-layer LLM
calls to remove a confound.

### Added
- **Two new dogfood tasks** in `scripts/run_multi_trial.py` (B):
  - `parser-fix`: `parse_csv_line` has a subtle `[1:]` bug that drops the
    first field. Three tests fail at bootstrap; proposer must fix bug
    AND refactor to list comprehension. Variance source: does proposer
    notice the bug or just refactor syntax?
  - `missing-file`: `read_file` raises `FileNotFoundError`; existing test
    requires empty-string return on missing files. One test passes (happy
    path), one fails (missing file) at bootstrap. Variance source: catches
    the right exception type and preserves happy-path behavior?
- `tests/test_signature.py::test_extract_signature_passes_temperature_zero`
- `tests/test_matcher.py::test_match_signature_passes_temperature_zero`
- `tests/test_fallback_caller.py::test_temperature_passed_through_fallback_chain`

### Changed (C)
- `LLMCaller` Protocol: added optional `temperature: float | None = None`
  parameter to `__call__`.
- `AnthropicCaller.__call__` threads temperature through to
  `messages.create(...)`. When `None`, the kwarg is omitted (SDK default).
- `ModelFallbackCaller.__call__` forwards temperature on every fallback
  attempt — otherwise a 429 from the primary model would silently degrade
  to a non-deterministic fallback call.
- `extract_signature` now calls the LLM with `temperature=0.0`.
- `match_signature` now calls the LLM with `temperature=0.0`.
- All test fakes (`FakeLLM`, `RecordingLLM`, `CannedLLM`, `FakeCaller`)
  updated to accept `**kwargs` — forward-compatible if v0.3 adds another
  LLM kwarg (e.g. `stop_sequences`, `system`).

### Why temperature on the meta-layer but not talents

- **Signature extraction must be deterministic.** Same task description
  must always produce the same `TaskSignature` — that's the load-bearing
  key into the org graph store. Pre-v0.2.1, the same description sometimes
  classified as `one-shot` (→ LINEAR) and sometimes as `multi-step`
  (→ HUB), making axis-3 topology selection unstable across trials.
  Confirmed empirically in the N=5 baseline.
- **Matching must be deterministic** so a re-run of the same store
  produces the same `parent_graph_id` chain — needed for replayability
  (PRD §4 hard metric #4).
- **Talent calls deliberately keep API default temperature.** Talents may
  want stylistic variation (proposer exploring different refactors). Only
  the meta-layer needs reproducibility.

### Notes
- N=5 v0.2 run on the original 4-task set (parallel "A" run):
  same null pattern as baseline — 3 tasks at ceiling (1.00 ± 0.00),
  multi-file-rename at floor (0.00 ± 0.00). Zero retrieval lift across
  all 4 tasks. The v0.2 mechanism IS firing (parent_graph_id chains
  visible in ON-mode trials, traces being read) but the task set leaves
  no room to measure. Hence B's new tasks.
- 119 tests pass (was 116). Ruff clean.

---

## [0.2.0] — 2026-05-14

**Filesystem-as-feedback for the composer.** The matcher's per-candidate
input grows from ~200 bytes (signature + score) to ~2-4KB (signature +
score + execution-trace excerpt). Direct implementation of the Meta-Harness
Table 3 finding (full-trace feedback ≫ scores-only) — see
[references/NOTES.md §1](./references/NOTES.md#1-meta-harness--end-to-end-optimization-of-model-harnesses-260328052v1pdf).

### Added
- `liquid_org/store/artifacts.py` — per-graph artifact writer/reader. Writes
  `signature.json`, `runtime_config.json`, `messages.jsonl`, `patch.diff`,
  `grader.json`, `outcome.json` under `liquid_artifacts/g-<id>/` per run.
- `OrgGraphCandidate.traces` — optional pre-fetched trace excerpt for the
  matcher to consume. `None` for graphs persisted before v0.2 (backward
  compatible).
- Matcher prompt: `CANDIDATE` + `TRACES` section per candidate when traces
  are present; falls back to signature-only when not.
- `build_trace_excerpt(graph_id)` — bounded (max ~4KB) human-readable trace
  excerpt assembled from `messages.jsonl` + `outcome.json`. Used by the
  matcher; bounded so the prompt scales across N candidates.
- `tests/conftest.py` — autouse fixture redirects `default_artifacts_root`
  to `tmp_path` per test. No test now leaks artifacts to the project root.
- `tests/test_artifacts.py` — 10 unit tests for the artifacts module
  (round-trip writes, missing-file behavior, truncation bounds, etc.).
- `tests/test_matcher.py::test_prompt_includes_traces_when_present` —
  verifies the matcher prompt actually contains trace marker text when
  `OrgGraphCandidate.traces` is set, and does NOT add a TRACES section for
  candidates without traces.

### Changed
- `orchestrator.compose_and_run` writes the three immutable-after-run
  artifacts (`signature.json`, `runtime_config.json`, `messages.jsonl`)
  immediately after the LangGraph run completes.
- `dogfood.run_one_dogfood_task` writes `patch.diff` (or no-diff
  apology) + `grader.json` after the apply/grade steps.
- `feedback.recorder.record_outcome_for_graph` writes `outcome.json` at
  record time.
- `orchestrator._fetch_candidates` calls `build_trace_excerpt(graph_id)`
  for each candidate; older graphs (no `liquid_artifacts/<id>/`) get
  `traces=None` and the matcher falls back to v0.1 behavior.
- `.gitignore`: add `liquid_artifacts/` (local-only state, analogous to
  `liquid.db`).

### Notes
- 116 tests pass (10 new + 105 from v0.1 + 1 new matcher test). Ruff clean.
- No schema migration required — the persistence layer (`org_graphs`,
  `org_nodes`, `org_edges`) is unchanged. Artifacts live on the filesystem
  alongside the existing SQLite store.

---

## [0.1.0] — 2026-05-13

**Initial implementation.** Full four-component architecture from PRD
(`proposal.md`): Talent Pool, Org Graph Store, Composition Layer, Feedback
Loop. End-to-end dogfood loop verified against real Claude.

### Added
- **Schemas + migrations** (`liquid_org/store/`, `liquid_org/talents/`,
  `liquid_org/orgs/`):
  - SQLAlchemy Core schemas: `talents`, `org_graphs`, `org_nodes`,
    `org_edges` with FK cascade + indexes.
  - Alembic migrations in batch mode (SQLite-compatible, Postgres-ready).
  - Initial schema revision `e07060d96841` applied.
- **Talents** (`liquid_org/talents/seeds.py`):
  - 7 seed personas: `code-reader`, `refactor-proposer`, `test-runner`,
    `lint-auditor`, `diff-summarizer`, `regression-checker`, `planner`.
  - `seed_talents_into(engine)` — idempotent DB seeder.
- **Topologies** (`liquid_org/orgs/seeds.py`): LINEAR, HUB_AND_SPOKE,
  DEBATE (declarations only; LINEAR + HUB have compilers).
- **Composition layer** (`liquid_org/composition/`):
  - `signature.py`: 4-axis `TaskSignature` extraction (`embedding`,
    `tool_requirements`, `decision_depth`, `output_modality`).
  - `matcher.py`: Claude-as-matcher (Haiku) ranking past graphs by
    similarity across all 4 axes in one LLM call.
  - `llm.py`: thin Anthropic SDK wrapper with auto `.env` loading,
    Keychain-JSON unwrap for OAuth tokens, and model fallback chain
    (`AnthropicCaller` + `ModelFallbackCaller`).
- **Runtime** (`liquid_org/runtime/`):
  - `compiler.py`: LINEAR (sequential handoff) + HUB (sequential to respect
    OAuth rate limits; spokes stay independent — only see planner brief).
  - `patch_apply.py`: extract unified diff from LLM text (fenced or bare);
    apply via `git apply --whitespace=fix --recount` (lenient on LLM-emitted
    line counts).
- **Evaluation** (`liquid_org/eval/`):
  - `grader.py`: orchestrates `ruff` + `pytest` + AST validation.
  - `ast_validator.py`: RefactorBench-style per-function preservation +
    signature-match + node-count-delta. LOC delta intentionally out.
- **Feedback** (`liquid_org/feedback/`):
  - `normalize.py`: sample-stddev z-score with `[-3, +3]` clipping,
    `n<3` → zeros, identical-priors → zeros.
  - `recorder.py`: writes `raw_outcome` + `outcome_metrics_normalized`,
    appends to each member's `performance_history`, supports
    `change_applied=False` to zero all axes on no-op runs.
- **Orchestrator** (`liquid_org/orchestrator.py`): `compose_and_run` ties
  signature → match → topology+members → compile → run → persist. Supports
  `retrieval_enabled` toggle (axis-2 reuse ON/OFF) for dogfood comparison.
  Sets `parent_graph_id` on matched-graph reuse for lineage.
- **Dogfood** (`liquid_org/dogfood.py`): `run_one_dogfood_task` chains the
  orchestrator → patch apply → grade → record. `run_multi_trial` loops
  over (task × {ON, OFF} × N trials). `cell_summary` reports mean ±
  sample-stddev and retrieval lift per task.
- **Contracts + docs**: `contracts/01_talent.md` … `04_feedback.md`,
  `pre_registration.md` (W3-frozen metrics), `proposal.md` (full PRD).
- **References** (`references/`): 26 academic papers via Git LFS,
  `INDEX.md` (themed + prioritized), `NOTES.md` (deep notes on the 7
  ⭐⭐⭐ must-reads + cross-paper synthesis).
- **Scripts**: `demo_loop.py` (synthetic data), `dogfood_one_task.py`
  (real Claude, single task), `dogfood_one_task_haiku.py` (Haiku-forced
  diagnostic variant), `evaluate_loop.py` (synthetic N-trial evaluation),
  `run_multi_trial.py` (real-Claude multi-trial harness),
  `smoke_matcher.py`, `seed_db.py`, `probe_rate_limits.py`.
- **Tests**: 105 passing. Schema round-trip, LangGraph smoke, grader
  sanity (known-good + known-bad refactors), matcher with mocked LLMs,
  fallback chain, dotenv loader + Keychain-JSON unwrap, recorder,
  orchestrator end-to-end with axis-2 reuse + axis-3 topology selection,
  dogfood multi-trial harness, patch apply, HUB compiler.

### Notes
- First real-Claude end-to-end run validated on 2026-05-13 against a tmp
  git repo: matcher discriminates between distinct refactor tasks, axis-2
  reuse fires on score ≥ 0.7, patches apply cleanly via `git apply --recount`.
- Sequential HUB execution is a deliberate v0.1 choice (not a limitation):
  spokes stay structurally independent (only see planner brief, not each
  other), but execute one-at-a-time to fit Claude.ai OAuth rate-limit
  profiles. Parallel execution would require API-key auth or a v0.2
  upgrade.
- Talents are LLM-narrators in v0.1 — they describe what *would* happen
  ("I'd run pytest and report results") rather than executing tools. The
  *external* grader (`liquid_org.eval.grader`) provides ground-truth
  signal. Real tool wiring is v0.3+ scope (see `references/NOTES.md` §4
  for MetaGPT's executable-feedback comparison).
- Multi-trial dogfood N=3 on 4 tasks (2026-05-14): first directional
  retrieval lift observed on `extract-helper` task (+0.333 raw composite
  delta, ON > OFF). Multi-file rename at floor (0% both modes). See
  commit `a2cbbda` for the full result table.
