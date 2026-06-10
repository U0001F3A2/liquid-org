"""v0.9 M5-B — per-trial bug-fix dogfood for real OSS repos.

`run_one_real_repo_trial(spec, *, engine, ...)` is the bug-fix analogue
of `liquid_org.dogfood.run_one_dogfood_task` for the real-repo path:

  1. Bootstrap the repo at `spec.commit_sha` (cached after the first
     trial for the same spec — see `bootstrap_repo`).
  2. Build a proposer task description that names the failing tests,
     lists the allowlist, and includes snapshots of the allowlisted
     files (so the proposer has source context for the bug).
  3. Compose + run via the orchestrator with `task_class` propagated
     to the recorder later — same composition stack as the toy
     dogfood, no new talents.
  4. Extract the proposer's diff and grade via `grade_bug_fix`
     (which runs the M3.2 worktree apply + repro + regression
     subset flow).
  5. Optional judge invocation (diagnostic only — bug-fix path uses
     the M3 `repro_red_to_green` axis as the authoritative pass
     signal, not the judge).
  6. Persist via `record_outcome_for_graph` with
     `task_class="real_repo_bug_fix"` AND `extra_metadata` carrying
     `bug_category`, `repo_key`, and `commit_sha` so per-category
     lift analysis (a v0.9 design doc deliverable) is queryable.

The diff-application side effect lives INSIDE `grade_bug_fix` (in a
git worktree on a temp dir). The dogfood doesn't touch the cached
checkout — the M3.2 invariant about cache cleanliness is preserved.

CLI wrapping (selection, multi-trial loops, summary tables) is M5-C
work in `scripts/real_repo_dogfood.py`.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from sqlalchemy.engine import Engine

from liquid_org.composition.llm import LLMCaller
# v0.9 M5.1 (Adv M5 #5 finding #4): single source of truth for the
# proposer talent id. Pre-M5.1 this string was re-declared here AND
# in `liquid_org/dogfood.py` — renaming one would silently break the
# other's `state["artifacts"][PROPOSER_TALENT_ID]` lookup (every trial
# would emit `proposer_emitted_diff=False` with no exception). Import
# from the canonical location instead.
# v0.9 M6: also reuse the existing `_classify_infra_error` (anthropic
# 4xx/5xx/network classifier) + `ConsecutiveInfraFailureError`
# (circuit-breaker exception) from `liquid_org.dogfood` so the
# real-repo CLI's circuit-breaker matches the toy harness's semantics
# byte-for-byte.
from liquid_org.dogfood import (
    PROPOSER_TALENT_ID,
    ConsecutiveInfraFailureError,
    _classify_infra_error,
)
from liquid_org.eval.grader import BugFixGraderError, grade_bug_fix
from liquid_org.eval.grader import GraderResult
from liquid_org.eval.judge import JudgeVerdict, judge_diff
from liquid_org.feedback.auto_evolve import (
    load_topology_for_graph,
    reflect_and_buffer,
)
from liquid_org.feedback.recorder import record_outcome_for_graph
from liquid_org.orchestrator import LLMFactory, compose_and_run
from liquid_org.real_repo.bootstrap import BootstrapError, bootstrap_repo
from liquid_org.real_repo.spec import RepoCheckout, RepoSpec
from liquid_org.runtime.patch_apply import extract_diff
from liquid_org.store.artifacts import write_grader_artifact, write_patch_artifact


# v0.9 M5.1 (Adv M5 #5 finding #2): the three keys M5-A's
# `extra_metadata` writes onto every real_repo_bug_fix raw_outcome.
# Downstream analytics (per-category lift queries, per-repo dashboards)
# read these — exporting as a constant makes the contract grep-able
# so renames trigger compile-time noise instead of silent breakage.
REAL_REPO_METADATA_KEYS = ("bug_category", "repo_key", "commit_sha")


@dataclass(kw_only=True)
class RealRepoTrialResult:
    """Per-trial outcome for the bug-fix dogfood.

    Mirrors the public surface of `liquid_org.dogfood.DogfoodResult`
    but with the bug-fix-specific axes the M3.1 grader produces.
    Callers (M5-C CLI, future M6 canary integration) use this for
    summary tables + per-spec pass/fail accounting.
    """

    graph_id: str
    spec_key: str
    bug_category: str | None
    proposer_emitted_diff: bool
    apply_ok: bool
    apply_message: str
    # M3.1 bug-fix axes (None when the diff didn't apply).
    repro_red_to_green: float | None
    regression_subset_green: float | None
    pytest_ok: bool
    ruff_ok: bool
    # Whole-pipeline z-scored axes (per-axis dict, M3.3 cold-start
    # semantics apply for the first 3 trials per task_class).
    normalized: dict[str, float | None]
    # Diagnostic (optional, populated only when judge_enabled=True).
    judge_verdict: JudgeVerdict | None = None


def _snapshot_allowlisted_files(
    checkout: RepoCheckout,
) -> dict[str, str]:
    """Read the current contents of every allowlisted file. Skips
    binary / unreadable entries silently — the proposer can still
    operate on partial context, and missing-file errors should
    surface from the grader's `git apply` step, not here.

    Used to populate the `<repo-context>` block in the proposer's
    task description.

    v0.9.1 (Security reviewer P0 #1): each snapshot is sanitized
    via `sanitize_proposer_snapshot` — capped at 64KB AND any
    `</repo-context>` fence variant escaped — so a malicious OSS
    file can't close the prompt block and inject instructions to
    the proposer LLM.
    """
    from liquid_org.security import sanitize_proposer_snapshot
    snapshots: dict[str, str] = {}
    for path_str in checkout.spec.allowlist:
        full_path = checkout.path / path_str
        if not (full_path.exists() and full_path.is_file()):
            continue
        try:
            raw = full_path.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        snapshots[path_str] = sanitize_proposer_snapshot(raw)
    return snapshots


def _build_real_repo_task_description(checkout: RepoCheckout) -> str:
    """Render the proposer's task brief for a real-repo bug fix.

    The brief MUST include:
      - what to fix (the failing tests + their nodeids)
      - the boundary (allowlist files)
      - the regression constraint (subset tests that must stay green)
      - the source context (snapshots of allowlisted files)
      - an explicit output-format instruction (unified diff)

    The instruction format kept terse on purpose — the M3.1 v4 judge
    calibration corpus has 8 few-shots that anchor the proposer's
    output shape. Long preambles confuse the v3-era proposer; the
    extract_diff helper handles fence-block + raw-diff variants both.

    Output-format-instruction note: the v0.6.2 signature-extractor
    fix (see CHANGELOG) sanitizes prompts before passing to the
    signature LLM, so the "Emit ONLY a unified diff" instruction
    here doesn't leak into the JSON signature parser.
    """
    spec = checkout.spec
    snapshots = _snapshot_allowlisted_files(checkout)
    snapshot_block = "\n".join(
        f"--- {path} ---\n{content}"
        for path, content in snapshots.items()
    ) or "(no allowlisted files readable in the checkout)"

    bug_tests = "\n".join(f"  - {t}" for t in spec.bug_repro_tests)
    allowlist = "\n".join(f"  - {f}" for f in spec.allowlist)
    if spec.regression_subset:
        reg_tests = "\n".join(f"  - {t}" for t in spec.regression_subset)
    else:
        reg_tests = "  (none pinned; whole-suite fallback active)"

    return (
        f"Fix a bug in the repository {spec.key} (at commit "
        f"{spec.commit_sha[:12]}).\n\n"
        f"Failing tests (must PASS after your fix):\n{bug_tests}\n\n"
        f"You may only modify these files (the allowlist — strictly "
        f"enforced by the grader's M3.1 gate):\n{allowlist}\n\n"
        f"Regression-subset tests that must STAY passing:\n{reg_tests}\n\n"
        f"Current contents of the allowlisted files:\n"
        f"<repo-context>\n{snapshot_block}\n</repo-context>\n\n"
        f"Emit ONLY a unified diff against the allowlist files. "
        f"No prose, no commentary outside the diff."
    )


def _empty_grader_result(apply_message: str) -> GraderResult:
    """The GraderResult shape for the 'no diff emitted' path. Mirrors
    what `grade_bug_fix` returns when the apply step fails, so the
    recorder writes identical no-op axes regardless of which arm of
    the pipeline drops the trial."""
    return GraderResult(
        ruff_ok=False,
        pytest_ok=False,
        ast_validation={},
        raw={"apply": apply_message},
        repro_red_to_green=0.0,
        regression_subset_green=0.0,
    )


def run_one_real_repo_trial(
    spec: RepoSpec,
    *,
    engine: Engine,
    cache_dir: Path | None = None,
    llm_factory: LLMFactory | None = None,
    signature_client: LLMCaller | None = None,
    matcher_client: LLMCaller | None = None,
    signature_cache: "object | None" = None,
    retrieval_enabled: bool = True,
    judge_client: LLMCaller | None = None,
    judge_enabled: bool = False,
    timeout_per_test: int = 120,
    timeout_total: int = 600,
    run_id: str | None = None,
) -> RealRepoTrialResult:
    """Run ONE real-repo bug-fix trial against `spec`.

    Side effects:
      - Clones (and caches) the repo under `cache_dir` (defaults
        to `.claude/real_repo_cache/` per `bootstrap_repo`).
      - Composes + runs an org in the engine's DB.
      - Persists a `org_graphs` row with the bug-fix axes +
        `bug_category` metadata.
      - Writes patch/grader artifacts under the graph's
        `liquid_artifacts/<graph_id>/` directory.

    Does NOT mutate the cached checkout — `grade_bug_fix` applies
    the diff in a git worktree on a temp dir (v0.9 M3.2 invariant).

    `judge_enabled=False` by default — the v0.9 design treats
    `repro_red_to_green` as the authoritative pass signal; the judge
    is diagnostic-only on the bug-fix path. Flip on for the specific
    trial you want graded comprehensively (cost: ~$0.005 against
    Haiku per invocation).

    `cache_dir`: optional override for the bootstrap cache root.
    Tests pass a `tmp_path / "cache"` so isolation is full per-test.
    Production callers leave this None (uses
    `.claude/real_repo_cache/`).
    """
    # Stage 1: bootstrap (cached after first call for the same spec).
    checkout = bootstrap_repo(spec, cache_dir=cache_dir)

    # Stage 2: build the proposer brief from the cached checkout.
    task_description = _build_real_repo_task_description(checkout)

    # Stage 3: compose + run. Same orchestration stack the toy
    # dogfood uses; the real-repo specialization lives entirely in
    # the task description + the grader.
    graph_id, state, _signature = compose_and_run(
        task_description,
        engine=engine,
        llm_factory=llm_factory,
        signature_client=signature_client,
        matcher_client=matcher_client,
        signature_cache=signature_cache,
        retrieval_enabled=retrieval_enabled,
    )

    # Stage 4: extract the proposer's diff.
    proposer_output = state.get("artifacts", {}).get(
        PROPOSER_TALENT_ID, ""
    )
    diff = extract_diff(proposer_output)

    # Stage 5: grade (or short-circuit when no diff was emitted).
    if diff is None:
        grader_result = _empty_grader_result("proposer emitted no diff")
        apply_ok = False
        apply_message = "proposer emitted no diff"
    else:
        grader_result = grade_bug_fix(
            checkout, diff,
            timeout_per_test=timeout_per_test,
            timeout_total=timeout_total,
        )
        # v0.9 M5.1 (Adv M5 #1 finding #3): apply_ok now comes from
        # the typed `GraderResult.apply_ok` field (True / False / None
        # for "didn't run"). Pre-M5.1 this read `raw["apply"]` and
        # asked `startswith("applied")` — a brittle string contract
        # that would silently flip every successful trial to
        # change_applied=False if the grader's message text ever
        # drifted. Catastrophic-if-it-fires risk; typed field eliminates
        # the drift window.
        #
        # `apply_message` still comes from raw[] for human-readable
        # audit — but the boolean signal that flows to the recorder
        # (change_applied=) is now from the typed field.
        raw = grader_result.raw
        if "allowlist" in raw:
            apply_message = f"allowlist gate refused diff: {raw['allowlist']}"
        elif "apply" in raw:
            apply_message = raw["apply"]
        else:
            apply_message = "grader returned no apply / allowlist status"

        # Translate typed apply_ok: True → ok, False/None → not ok.
        # None (allowlist gate fired pre-apply) is structurally
        # equivalent to False here — both mean "the diff didn't land,"
        # which is what change_applied measures.
        apply_ok = grader_result.apply_ok is True

    # Stage 6: optional judge (diagnostic only on bug-fix path).
    judge_verdict: JudgeVerdict | None = None
    if judge_enabled and apply_ok and diff is not None:
        judge_verdict = judge_diff(
            diff, task_description, client=judge_client,
        )
        grader_result.judge_verdict = judge_verdict.to_dict()

    # Persist the patch + grader-side artifacts. M5-C's CLI surface
    # may print these paths for human inspection.
    write_patch_artifact(
        graph_id, diff=diff, apply_ok=apply_ok, apply_message=apply_message,
    )
    write_grader_artifact(
        graph_id,
        ruff_ok=grader_result.ruff_ok,
        pytest_ok=grader_result.pytest_ok,
        ast_validation=grader_result.ast_validation,
        raw=grader_result.raw,
    )

    # Stage 7: persist via the recorder. extra_metadata carries the
    # spec context M5-A added — per-category lift analysis reads these.
    # v0.9 M5.1: keys assembled from REAL_REPO_METADATA_KEYS so the
    # contract is grep-able. The values come from spec.* attributes;
    # the constant + this dict comprehension keep both sides in sync.
    # v0.9 M6.2: also include `run_id` (when provided by the caller)
    # so M5.2's drift detection can filter on completed-runs-only
    # priors (`completed_run_ids`).
    spec_metadata_source = {
        "bug_category": spec.bug_category,
        "repo_key": spec.key,
        "commit_sha": spec.commit_sha,
    }
    assert set(spec_metadata_source) == set(REAL_REPO_METADATA_KEYS), (
        "REAL_REPO_METADATA_KEYS and the dict assembled here diverged; "
        "downstream analytics will silently miss the renamed key."
    )
    if run_id is not None:
        spec_metadata_source["run_id"] = run_id
    normalized = record_outcome_for_graph(
        graph_id,
        grader_result,
        task_class="real_repo_bug_fix",
        engine=engine,
        change_applied=apply_ok,
        no_op_reason=(None if apply_ok else apply_message),
        extra_metadata=spec_metadata_source,
    )

    # v1.3-m6.2: reflector hook. Per-trial side effect — feeds a
    # TopologySuggestion into the candidate buffer if the reflector
    # has an actionable edit to propose. Conservative-fail wrapped:
    # any LLM / DB failure inside reflect_and_buffer is swallowed +
    # logged so the trial's foreground result is unaffected.
    # No-op when LIQUID_V1_3_M6_2_AUTOEVOLVE_ENABLED is unset.
    _reflect_topology = load_topology_for_graph(engine, graph_id)
    if _reflect_topology is not None:
        # outcome_decision: pass on bug_fix tasks = repro went red→green
        # AND regression subset stayed green. Mirror the grader's own
        # binary judgment.
        _outcome_pass = (
            grader_result.repro_red_to_green == 1.0
            and grader_result.regression_subset_green == 1.0
        )
        reflect_and_buffer(
            engine,
            run_id=run_id,
            source_graph_id=graph_id,
            task_description=task_description,
            topology=_reflect_topology,
            trace_messages=list(state.get("messages", [])),
            outcome_decision=_outcome_pass,
        )

    return RealRepoTrialResult(
        graph_id=graph_id,
        spec_key=spec.key,
        bug_category=spec.bug_category,
        proposer_emitted_diff=diff is not None,
        apply_ok=apply_ok,
        apply_message=apply_message,
        repro_red_to_green=grader_result.repro_red_to_green,
        regression_subset_green=grader_result.regression_subset_green,
        pytest_ok=grader_result.pytest_ok,
        ruff_ok=grader_result.ruff_ok,
        normalized=normalized,
        judge_verdict=judge_verdict,
    )


def _classify_watchdog_timeout(exc: BaseException) -> str | None:
    """v0.9.2: WatchdogTimeoutError (outer wall-clock cap exceeded)
    is infra — the trial didn't return a model verdict, it stalled.
    Import is lazy + try-guarded to avoid a watchdog→dogfood circular
    import when watchdog itself is being unit-tested."""
    try:
        from liquid_org.runtime.safety import WatchdogTimeoutError
        if isinstance(exc, WatchdogTimeoutError):
            return "watchdog"
    except ImportError:
        pass
    return None


def classify_real_repo_infra_error(exc: BaseException) -> str | None:
    """v0.9 M6: classify an exception raised by `run_one_real_repo_trial`
    as infrastructure (string tag) or model/data failure (None).

    Mirrors `liquid_org.dogfood._classify_infra_error` (anthropic
    4xx/5xx/network/auth) and adds the real-repo-specific cases:
      - BootstrapError → "bootstrap" (clone failed, SHA mismatch,
        dep install error)
      - BugFixGraderError → "grader-infra" (worktree creation
        failure, pytest crashed the runner itself, aggregate budget
        exceeded — note: budget-exceeded is a class of infra because
        the spec is too slow for the configured budget; the operator
        can either raise the budget or trim the spec)
      - sqlalchemy.exc.OperationalError → "db-lock" (SQLite lock
        contention from concurrent dogfoods, schema migration in
        flight — added in v0.9 M6.1 per Adv M6 #1 + #2 finding:
        non-anthropic systematic outages were the silent-burn mode
        the breaker was supposed to catch but didn't)
      - json.JSONDecodeError → "model-output" (LLM returned 200 OK
        with malformed JSON body — also v0.9 M6.1; either rate-limit
        retry served a truncated response, or a prompt-injection
        attack on the proposer corrupted every reply)

    The string tag is what M5-C's circuit-breaker reads. In M6.1
    (also Adv M6 #2 finding), the counter resets when a DIFFERENT
    class appears — a sequence like [bootstrap, anthropic-rate,
    bootstrap] is 1+1+1 (three classes), not 3-consecutive. The
    motivation: a mixed-class sequence reflects 3 distinct root
    causes (each transient by itself) while a same-class run
    reflects ONE systematic outage that's worth halting on. The
    caller (M5-C loop) implements the reset; this function just
    returns the tag for THAT call.

    First-match-wins on isinstance order (v0.9 M6.1 per Adv M6 #5):
    BootstrapError → BugFixGraderError → OperationalError →
    JSONDecodeError → anthropic. Do NOT multiply-inherit infra base
    classes; the first match in this list captures the tag.

    Returns None for non-infra exceptions (which the caller records
    as "other" and counts as a failed trial, NOT an infra failure
    — `ValueError`, `KeyError`, `UnboundLocalError` from caller
    code, etc.).
    """
    # Real-repo-specific classes first (cheaper isinstance checks).
    if isinstance(exc, BootstrapError):
        return "bootstrap"
    if isinstance(exc, BugFixGraderError):
        return "grader-infra"
    # v0.9.2: watchdog timeout (outer wall-clock cap exceeded). Add
    # BEFORE the M6.1 broader checks so the more-specific class wins.
    watchdog_tag = _classify_watchdog_timeout(exc)
    if watchdog_tag is not None:
        return watchdog_tag
    # v0.9 M6.1: catch non-anthropic systematic outages the M6
    # reviewers flagged as the breaker's blind spot.
    try:
        import sqlalchemy.exc as sa_exc
        if isinstance(exc, sa_exc.OperationalError):
            return "db-lock"
    except ImportError:
        pass
    import json as _json
    if isinstance(exc, _json.JSONDecodeError):
        return "model-output"
    # Delegate to the toy classifier for anthropic / network errors.
    return _classify_infra_error(exc)


def prior_per_category_pass_rate(
    engine: Engine, *, lookback_n: int = 100, completed_runs_only: bool = True,
) -> dict[str | None, tuple[int, int]]:
    """v0.9 M5.2 (Adv M5 #4 finding #2): drift-detection input for the
    CLI summary. Read the last `lookback_n` real_repo_bug_fix rows
    from `org_graphs` and group by `bug_category`. Returns a mapping
    of category → (n_pass, n_total) for the prior window.

    v0.9 M6.2 (Adv M6 #3 finding #1): `completed_runs_only` (default
    True) excludes rows from runs that were breaker-aborted. Partial-
    abort distributions over-represent early-REGISTRY specs and
    would poison the baseline — the drift column would then report
    "↓ -40%" against a structurally-biased baseline. Setting this
    False restores the pre-M6.2 behavior (every row, including
    partials) — for debugging or when no `runs` rows exist.

    Returns empty dict when there are no prior real_repo rows
    (first M5 dispatch on a fresh DB).
    """
    import sqlalchemy as sa

    from liquid_org.feedback.runs import completed_run_ids
    from liquid_org.orgs.schema import org_graphs

    with engine.connect() as conn:
        rows = conn.execute(
            sa.select(org_graphs.c.raw_outcome)
            .where(
                sa.func.json_extract(
                    org_graphs.c.raw_outcome, "$.task_class"
                ) == "real_repo_bug_fix"
            )
            .order_by(org_graphs.c.created_at.desc())
            .limit(lookback_n)
        ).all()

    # v0.9 M6.2 filter: keep rows whose run_id is in the completed
    # set OR whose run_id is null (legacy pre-M6.2 rows — fall back
    # to including them since pre-M6.2 had no run tracking, and
    # excluding them all would silently empty the prior pool on a
    # fresh-from-pre-M6.2 DB upgrade).
    if completed_runs_only:
        ok_ids = completed_run_ids(engine)
        rows = [
            r for r in rows
            if (r.raw_outcome or {}).get("run_id") in ok_ids
            or (r.raw_outcome or {}).get("run_id") is None
        ]

    per_cat: dict[str | None, list[bool]] = {}
    for r in rows:
        outcome = r.raw_outcome or {}
        cat = outcome.get("bug_category")
        axes = outcome.get("axes") or {}
        # pytest_ok is the authoritative pass signal for bug-fix
        # trials (= repro fully red→green AND no regression).
        # We read the binary `pytest` axis (1.0 → pass; the recorder
        # writes it from grader_result.pytest_ok).
        pytest_axis = axes.get("pytest")
        if pytest_axis is None:
            continue
        per_cat.setdefault(cat, []).append(pytest_axis >= 1.0)
    return {
        cat: (sum(passes), len(passes))
        for cat, passes in per_cat.items()
    }


__all__ = [
    "RealRepoTrialResult",
    "PROPOSER_TALENT_ID",
    "REAL_REPO_METADATA_KEYS",
    "ConsecutiveInfraFailureError",
    "run_one_real_repo_trial",
    "prior_per_category_pass_rate",
    "classify_real_repo_infra_error",
]
