"""v0.9.1: continuous self-evolution loop.

Cycles through a small registry of self-modification tasks, attempts each
one via `liquid_org.orchestration.self_mod.run_self_mod_attempt`, and auto-merges on
success. Skips tasks whose predicate already holds.

Safety knobs:
  --max-attempts N        cap total attempts per invocation (default 10)
  --max-consec-failures N halt after N consecutive failures (default 3)
  --sleep S               seconds between attempts (default 5)
  --dry-run               don't run any attempts; just list what would happen

Anti-overfit invariant: this is ONE task stream. The diverse external-
task dogfood (`scripts/tools/dogfood_calibrated.py`) is preserved unchanged.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

from liquid_org.orchestration.self_mod import (
    SELF_MOD_LEDGER_RELPATH,
    SelfModTask,
    cleanup_worktree,
    make_string_in_file_predicate,
    run_self_mod_attempt,
)
from liquid_org.store.db import DEFAULT_DB_URL, create_all, make_engine
from liquid_org.talents.seeds import seed_talents_into

REPO_ROOT = Path(__file__).parent.parent.resolve()

# v0.8.1: max acceptable drift between on-disk artifacts and DB rows.
# Above this, the single-source-of-truth invariant is broken and the loop
# should refuse to run. 5% is generous (accounts for ungraded mid-run
# artifacts that legitimately exist on disk before their DB write completes).
_MAX_ARTIFACT_DB_DRIFT = 0.05


def _check_artifact_db_drift(engine) -> tuple[bool, str]:
    """Return (ok, message). Loop must halt when ok=False.

    Counts on-disk graph artifact dirs vs DB org_graphs rows. The two
    should be approximately equal (the recorder writes both per trial).
    Significant skew means one source of truth has diverged from the
    other — usually because liquid.db was wiped or backed-up-and-
    restored without cleaning liquid_artifacts/.
    """
    import sqlalchemy as sa
    artifact_root = REPO_ROOT / "liquid_artifacts"
    if not artifact_root.exists():
        on_disk = 0
    else:
        on_disk = sum(1 for p in artifact_root.iterdir() if p.is_dir() and p.name.startswith("g-"))
    with engine.connect() as conn:
        from liquid_org.orgs.schema import org_graphs
        in_db = conn.execute(sa.select(sa.func.count()).select_from(org_graphs)).scalar() or 0
    if on_disk == 0 and in_db == 0:
        return True, "both empty"
    denom = max(on_disk, in_db, 1)
    drift_pct = abs(on_disk - in_db) / denom
    if drift_pct > _MAX_ARTIFACT_DB_DRIFT:
        return False, (
            f"artifact dirs ({on_disk}) vs DB rows ({in_db}) drift = "
            f"{drift_pct:.1%}; max allowed {_MAX_ARTIFACT_DB_DRIFT:.1%}. "
            f"single source of truth is broken — investigate before "
            f"running more evolution cycles."
        )
    return True, f"{on_disk} dirs ≈ {in_db} rows ({drift_pct:.1%} drift)"


# v0.8.3 (Adv #4 anti-overfit): max time since the last external-task
# dogfood run before the self-evolve loop refuses to continue.
# The legacy global cap. v0.9 M5.1 replaces this in
# `_max_hours_for_class` with a per-class budget; this constant stays
# as the default fallback for any class not explicitly listed.
_MAX_HOURS_SINCE_EXTERNAL_DOGFOOD = 24.0

# v0.9 M5.1 (Adv M5 #3 finding A — drift): per-class recency budget.
# Real-repo trials clone full repos + run real pytest suites + the
# proposer composition — easily 10-30 min each, vs <1s per
# code_refactor toy trial. The 24h global cap was set for toys; real-
# repo trial round-trips at 5-spec scale can take hours, and any infra
# error (rate limit, network) defers the whole class. An operator
# running self_evolve overnight while real_repo_dogfood sits in a
# failed queue would hit the AND-quorum HALT at hour 24 — the only
# escape being `--allow-stale-external`, which is exactly the failure
# mode the quorum was built to prevent (per the v0.9 M2.1 motivation).
# Per-class budget gives each stream room appropriate to its trial
# cost. Numbers are deliberately round; M5.2 may tune them based on
# observed wall-clock distributions.
_MAX_HOURS_PER_CLASS: dict[str, float] = {
    "code_refactor": 24.0,        # toy trials, fast — keep the legacy cap
    "real_repo_bug_fix": 72.0,    # real-repo trials, 10-30 min each
}


def _max_hours_for_class(task_class: str) -> float:
    """Per-class recency budget with a global fallback. New external
    task classes can ship without touching the quorum code path —
    they inherit the global cap until tuned."""
    return _MAX_HOURS_PER_CLASS.get(
        task_class, _MAX_HOURS_SINCE_EXTERNAL_DOGFOOD
    )

# v0.9 M2.1 / M4.1 history (see git log v0.8.3..v0.9-m4.1):
# The quorum guard expanded from "code_refactor was hardcoded ALWAYS,
# real_repo_bug_fix was REGISTRY-conditional." That asymmetry was
# called out by the v0.9 M5 anti-overfit reviewer (finding #1) — if
# the toy task suite ever broke or was deprecated, the loop would
# halt forever on `code_refactor=no rows yet` with no escape but the
# global `--allow-stale-external` kill-switch (which silences the
# real_repo recency check too).
#
# v0.9 M5.2 fix: per-class LIVE-CATALOG check. A task class is part
# of the AND-quorum invariant ONLY when there's something for it to
# dispatch. The check is per-class:
#   - real_repo_bug_fix: REGISTRY non-empty (M4.1 contract)
#   - code_refactor: `calibration_results.json` has at least one
#     in_variance_band task OR the file doesn't exist (the file is
#     produced by `scripts/calibrate_tasks.py`; missing file =
#     pre-calibration loop, which is the v0.8 default — keep
#     the legacy active-by-default behavior here)
# Future classes inherit "active by default unless they register a
# `_live_catalog_check_X`" — see `_class_has_live_catalog`.
_KNOWN_EXTERNAL_TASK_CLASSES: frozenset[str] = frozenset({
    "code_refactor",         # the original toy task suite
    "real_repo_bug_fix",     # v0.9 M3+ real-repo bug-fix shape
})


def _class_has_live_catalog(task_class: str) -> bool:
    """Per-class: does this task class have any specs to dispatch?

    Used by `_active_external_task_classes` to decide whether the
    class should be part of the AND-quorum invariant. If a class
    has NO live catalog (e.g. registry empty for real_repo_bug_fix,
    or calibration produced zero in-band tasks for code_refactor),
    halting on its recency is pointless — the operator literally
    can't make it produce a row, and the only escape is the global
    `--allow-stale-external` flag which silences EVERY class's
    recency check.

    Returns True for unknown classes (default-active) so new external
    task classes ship without touching the quorum code.
    """
    if task_class == "real_repo_bug_fix":
        # Lazy import: keep self_evolve_loop module load independent
        # of registry's import-time validation.
        from liquid_org.real_repo.registry import REGISTRY
        return len(REGISTRY) > 0
    if task_class == "code_refactor":
        # Catalog lives in `calibration_results.json` (produced by
        # `scripts/calibrate_tasks.py`). Missing file → pre-calibration
        # loop, legacy active-by-default. Empty `in_variance_band` →
        # no dispatchable tasks; gracefully drop the class from the
        # quorum so the loop doesn't deadlock.
        cal_path = Path("calibration_results.json")
        if not cal_path.exists():
            return True
        try:
            import json as _json
            cal = _json.loads(cal_path.read_text())
            return any(
                isinstance(v, dict) and v.get("in_variance_band")
                for v in cal.values()
            )
        except (OSError, ValueError):
            # Corrupt JSON → don't deadlock on it; keep the class
            # active and let dogfood_calibrated.py surface the issue.
            return True
    # Unknown class: keep active by default.
    return True


def _active_external_task_classes() -> frozenset[str]:
    """v0.9 M5.2: per-class live-catalog check. A class is in the
    active quorum set only when it has specs to dispatch. Symmetric
    across all known external classes (no hardcoded "always"
    privilege for any one class)."""
    return frozenset(
        cls for cls in _KNOWN_EXTERNAL_TASK_CLASSES
        if _class_has_live_catalog(cls)
    )


# Back-compat alias: the v0.9 M3.3 superset (every class that EVER
# participates in the quorum). Tests may still reference this. Use
# `_active_external_task_classes()` for the live-membership view.
_EXTERNAL_TASK_CLASSES: frozenset[str] = _KNOWN_EXTERNAL_TASK_CLASSES


def _check_external_dogfood_recency(
    engine, *, exempt_classes: frozenset[str] = frozenset(),
) -> tuple[bool, str]:
    """Return (ok, message). Loop must halt when ok=False.

    v1.5 ANTI-OVERFIT-2: the canonical implementation now lives in
    ``liquid_org.feedback.quorum.check_external_dogfood_recency`` so the
    prototype script + future external-task CLIs can call the SAME
    invariant. This wrapper is preserved for back-compat with callers
    (and tests) that import the helper out of `scripts.self_evolve_loop`
    by name.

    The constants and per-class helpers (`_KNOWN_EXTERNAL_TASK_CLASSES`,
    `_class_has_live_catalog`, `_max_hours_for_class`,
    `_active_external_task_classes`) intentionally stay in THIS module —
    they're the loop's policy knobs, not the quorum mechanism. The
    canonical quorum function calls back into them.
    """
    from liquid_org.feedback.quorum import check_external_dogfood_recency
    return check_external_dogfood_recency(
        engine, exempt_classes=exempt_classes,
    )


# Each task targets a small, contained change with a cheap "is this already
# done" predicate. Tasks are TRIED IN ORDER; predicate-skipping is what
# makes the loop idempotent across invocations.
#
# v0.8.1: every task below targets `scripts/*.py`. `pytest tests/` does
# NOT import anything under `scripts/`, so the v0.8 coverage-of-changed-
# lines gate's subprocess would measure zero executed lines for every
# diff produced by these tasks — even when the diff is a perfectly
# legitimate `--db-path` flag. The gate would then refuse the merge with
# `failure_reason="vacuous"`, and the 3-strike circuit breaker in this
# script would halt the loop after the first three attempts. (The 5
# historical self-mod commits on main only merged because they predate
# the v0.8 coverage gate.) The adversarial review of v0.8 caught this;
# `coverage_expected="uncovered"` makes the mismatch explicit at
# registration time and skips the gate (with a structured warning) so
# the merge can proceed on the remaining gates (tests + scope + judge).
# Future tasks targeting `liquid_org/*` should set "covered" (or rely on
# the default "auto" auto-probe, which will detect the test imports).
TASKS: list[SelfModTask] = [
    # First v0.8 self-mod task (already on main as of an early v0.8 commit).
    # Predicate will skip on every subsequent invocation.
    SelfModTask(
        key="self-mod-db-path-flag",
        description=(
            "Add an optional --db-path PATH CLI flag to "
            "scripts/tools/dogfood_calibrated.py so users can override the "
            "default sqlite database path. Use argparse; keep the "
            "existing positional n_trials working; when --db-path is "
            "set, pass f\"sqlite:///{path}\" to make_engine() instead "
            "of DEFAULT_DB_URL. Modify only scripts/tools/dogfood_calibrated.py."
        ),
        target_files=("scripts/tools/dogfood_calibrated.py",),
        predicate=make_string_in_file_predicate(
            "scripts/tools/dogfood_calibrated.py", "--db-path"
        ),
        coverage_expected="uncovered",  # scripts/* not in pytest import graph
    ),
    SelfModTask(
        key="self-mod-quiet-flag",
        description=(
            "Add an optional --quiet CLI flag to scripts/tools/dogfood_calibrated.py. "
            "When set, suppress the per-trial table output (the table rows that "
            "look like 'error-msg-preservation on 0 linear ✓ y 1.00 ...'). "
            "The cell summary and retrieval lift section at the end MUST still "
            "print regardless. Implementation hint: in the call to "
            "trial_records_to_table the output is built then printed; you can "
            "guard the print(table) call behind 'if not args.quiet'. Use "
            "argparse alongside the existing args. Modify only "
            "scripts/tools/dogfood_calibrated.py."
        ),
        target_files=("scripts/tools/dogfood_calibrated.py",),
        predicate=make_string_in_file_predicate(
            "scripts/tools/dogfood_calibrated.py", "--quiet"
        ),
        coverage_expected="uncovered",  # scripts/* not in pytest import graph
    ),
    SelfModTask(
        key="self-mod-wall-clock-summary",
        description=(
            "Add a wall-clock elapsed-time line to scripts/tools/dogfood_calibrated.py. "
            "Record time.monotonic() at the start of main() and just before the "
            "final 'persisted to ...' print; print a new line right after the "
            "lift summary that says 'total wall-clock: N.Ns' (or similar). Import "
            "the time module if not already imported. Modify only "
            "scripts/tools/dogfood_calibrated.py."
        ),
        target_files=("scripts/tools/dogfood_calibrated.py",),
        predicate=make_string_in_file_predicate(
            "scripts/tools/dogfood_calibrated.py", "wall-clock"
        ),
        coverage_expected="uncovered",  # scripts/* not in pytest import graph
    ),
    SelfModTask(
        key="self-mod-only-task-filter",
        description=(
            "Add an optional --only KEY CLI flag to scripts/tools/dogfood_calibrated.py "
            "that filters the dogfood TASKS list to only the task whose key "
            "matches. When the flag is provided but no task matches, exit 2 "
            "with a clear error message listing the available task keys. When "
            "the flag is absent, all in-band tasks run as today. Use argparse. "
            "Modify only scripts/tools/dogfood_calibrated.py."
        ),
        target_files=("scripts/tools/dogfood_calibrated.py",),
        predicate=make_string_in_file_predicate(
            "scripts/tools/dogfood_calibrated.py", "--only"
        ),
        coverage_expected="uncovered",  # scripts/* not in pytest import graph
    ),
    SelfModTask(
        key="self-mod-db-path-flag-multitrial",
        description=(
            "Add an optional --db-path PATH CLI flag to "
            "scripts/tools/run_multi_trial.py mirroring the same flag in "
            "scripts/tools/dogfood_calibrated.py. Use argparse; keep the "
            "existing positional trials_per_cell argument working; when "
            "--db-path is set, pass f\"sqlite:///{path}\" to make_engine() "
            "instead of DEFAULT_DB_URL. Modify only scripts/tools/run_multi_trial.py."
        ),
        target_files=("scripts/tools/run_multi_trial.py",),
        predicate=make_string_in_file_predicate(
            "scripts/tools/run_multi_trial.py", "--db-path"
        ),
        coverage_expected="uncovered",  # scripts/* not in pytest import graph
    ),
    # v0.8.1 verification batch — 3 new tasks added after v0.8.1 ships to
    # exercise the post-mitigation gate stack: coverage_expected auto-probe
    # classifies these as "uncovered" (scripts/ isn't imported by tests/),
    # so the coverage gate is skipped with a structured warning. Judge v2
    # prompt should approve CLI-flag tasks (calibrated 4/4 on prior runs).
    SelfModTask(
        key="self-mod-list-tasks-flag",
        description=(
            "Add an optional --list-tasks CLI flag to "
            "scripts/tools/dogfood_calibrated.py. When set, print one task key "
            "per line (from the filtered in-band tasks list) and exit 0 "
            "WITHOUT running any trials. The other flags (--db-path, "
            "--quiet, --only, n_trials) continue to work as before. Use "
            "argparse alongside the existing args. Modify only "
            "scripts/tools/dogfood_calibrated.py."
        ),
        target_files=("scripts/tools/dogfood_calibrated.py",),
        predicate=make_string_in_file_predicate(
            "scripts/tools/dogfood_calibrated.py", "--list-tasks"
        ),
    ),
    SelfModTask(
        key="self-mod-seed-flag",
        description=(
            "Add an optional --seed N CLI flag to "
            "scripts/tools/dogfood_calibrated.py that seeds liquid-org's "
            "Thompson-sampling RNG for reproducibility. Implementation "
            "hint: after `make_engine(...)` and before the trial loop, "
            "if args.seed is not None, do `import liquid_org.orchestrator "
            "as orch; orch._rng = __import__('random').Random(args.seed)`. "
            "When the flag is absent, behavior is unchanged. The other "
            "flags continue to work. Use argparse. Modify only "
            "scripts/tools/dogfood_calibrated.py."
        ),
        target_files=("scripts/tools/dogfood_calibrated.py",),
        predicate=make_string_in_file_predicate(
            "scripts/tools/dogfood_calibrated.py", "--seed"
        ),
    ),
    SelfModTask(
        key="self-mod-version-flag",
        description=(
            "Add an optional --version CLI flag to "
            "scripts/tools/dogfood_calibrated.py that prints the liquid-org "
            "package version (read from `liquid_org.__version__` if it "
            "exists, else parse it from pyproject.toml's `version = "
            "\"...\"` line) and exits 0 WITHOUT running anything. Use "
            "argparse. Modify only scripts/tools/dogfood_calibrated.py."
        ),
        target_files=("scripts/tools/dogfood_calibrated.py",),
        predicate=make_string_in_file_predicate(
            "scripts/tools/dogfood_calibrated.py", "--version"
        ),
    ),
    # ----------------------------------------------------------------------
    # v0.9.2 backlog batch — the 8 tasks above are all predicate-true
    # (their flags already landed on main). These 6 target REAL gaps in
    # sibling CLIs that lack flags `dogfood_calibrated.py` already has, plus
    # two new conveniences on the revert tool and the calibrated harness.
    # Every needle below was grep-verified ABSENT from its target file at
    # registration time, so each is genuine work for the next loop run.
    # All target `scripts/tools/*.py` → coverage_expected="uncovered" (the
    # pytest suite never imports `scripts/`), matching the batch above.
    # ----------------------------------------------------------------------
    SelfModTask(
        key="self-mod-multitrial-quiet-flag",
        description=(
            "Add an optional --quiet CLI flag to "
            "scripts/tools/run_multi_trial.py, mirroring the same flag in "
            "scripts/tools/dogfood_calibrated.py. When set, suppress the "
            "per-trial table output: guard the `print(trial_records_to_table"
            "(records))` call behind `if not args.quiet`. The cell summary "
            "and retrieval-lift sections MUST still print regardless. Use "
            "argparse alongside the existing args. Modify only "
            "scripts/tools/run_multi_trial.py."
        ),
        target_files=("scripts/tools/run_multi_trial.py",),
        predicate=make_string_in_file_predicate(
            "scripts/tools/run_multi_trial.py", "--quiet"
        ),
        coverage_expected="uncovered",  # scripts/* not in pytest import graph
    ),
    SelfModTask(
        key="self-mod-multitrial-list-tasks-flag",
        description=(
            "Add an optional --list-tasks CLI flag to "
            "scripts/tools/run_multi_trial.py, mirroring the same flag in "
            "scripts/tools/dogfood_calibrated.py. When set, print one task "
            "key per line (from the module-level TASKS list) and exit 0 "
            "WITHOUT running any trials. The other behavior is unchanged. "
            "Use argparse alongside the existing args. Modify only "
            "scripts/tools/run_multi_trial.py."
        ),
        target_files=("scripts/tools/run_multi_trial.py",),
        predicate=make_string_in_file_predicate(
            "scripts/tools/run_multi_trial.py", "--list-tasks"
        ),
        coverage_expected="uncovered",  # scripts/* not in pytest import graph
    ),
    SelfModTask(
        key="self-mod-multitrial-seed-flag",
        description=(
            "Add an optional --seed N CLI flag to "
            "scripts/tools/run_multi_trial.py that seeds liquid-org's "
            "Thompson-sampling RNG for reproducibility, mirroring the same "
            "flag in scripts/tools/dogfood_calibrated.py. Implementation "
            "hint: after `make_engine(...)` and before run_multi_trial, if "
            "args.seed is not None do `import liquid_org.orchestrator as "
            "orch; orch._rng = __import__('random').Random(args.seed)`. When "
            "the flag is absent, behavior is unchanged. Use argparse. Modify "
            "only scripts/tools/run_multi_trial.py."
        ),
        target_files=("scripts/tools/run_multi_trial.py",),
        predicate=make_string_in_file_predicate(
            "scripts/tools/run_multi_trial.py", "--seed"
        ),
        coverage_expected="uncovered",  # scripts/* not in pytest import graph
    ),
    SelfModTask(
        key="self-mod-revert-json-flag",
        description=(
            "Add an optional --json CLI flag to "
            "scripts/tools/self_mod_revert.py. When set together with "
            "--dry-run, print the resolved revert plan (target, task_key, "
            "graph_id, pre_merge_sha, post_merge_sha) as a single JSON "
            "object to stdout instead of the human-readable plan lines, then "
            "exit 0. The `json` module is already imported. When the flag is "
            "absent, behavior is unchanged. Use argparse. Modify only "
            "scripts/tools/self_mod_revert.py."
        ),
        target_files=("scripts/tools/self_mod_revert.py",),
        predicate=make_string_in_file_predicate(
            "scripts/tools/self_mod_revert.py", "--json"
        ),
        coverage_expected="uncovered",  # scripts/* not in pytest import graph
    ),
    SelfModTask(
        key="self-mod-calibrated-repos-dir-flag",
        description=(
            "Add an optional --repos-dir PATH CLI flag to "
            "scripts/tools/dogfood_calibrated.py. When set, use that "
            "directory for the per-trial repos instead of the "
            "`tempfile.TemporaryDirectory(prefix='liquid-calibrated-')` "
            "block — create it with `Path(args.repos_dir).mkdir(parents="
            "True, exist_ok=True)` and pass it as `repos_dir=` to "
            "run_multi_trial (do NOT auto-delete it, so the operator can "
            "inspect failed trials). When the flag is absent, the existing "
            "TemporaryDirectory behavior is unchanged. Use argparse. Modify "
            "only scripts/tools/dogfood_calibrated.py."
        ),
        target_files=("scripts/tools/dogfood_calibrated.py",),
        predicate=make_string_in_file_predicate(
            "scripts/tools/dogfood_calibrated.py", "--repos-dir"
        ),
        coverage_expected="uncovered",  # scripts/* not in pytest import graph
    ),
    SelfModTask(
        key="self-mod-calibrated-no-significance-flag",
        description=(
            "Add an optional --no-significance CLI flag to "
            "scripts/tools/dogfood_calibrated.py. When set, skip the v0.9.2 "
            "significance block (the paired Wilcoxon / bootstrap CI / "
            "min-detectable-effect computation and its print) — guard that "
            "block behind `if not args.no_significance`. The aggregate mean "
            "lift line and the wall-clock line MUST still print. When the "
            "flag is absent, behavior is unchanged. Use argparse. Modify "
            "only scripts/tools/dogfood_calibrated.py."
        ),
        target_files=("scripts/tools/dogfood_calibrated.py",),
        predicate=make_string_in_file_predicate(
            "scripts/tools/dogfood_calibrated.py", "--no-significance"
        ),
        coverage_expected="uncovered",  # scripts/* not in pytest import graph
    ),
    # ----------------------------------------------------------------------
    # v0.9.3 backlog batch — flag-parity for the PRODUCTION CLI. The 14
    # tasks above are predicate-true (landed). `run_multi_trial.py` is the
    # production multi-trial harness, yet it still LACKS four flags its
    # sibling `dogfood_calibrated.py` already has: --only, --version,
    # --no-significance, --repos-dir. Each needle below was grep-verified
    # ABSENT from run_multi_trial.py at registration time (it has only
    # --agent-sdk / --db-path / --list-tasks / --quiet / --seed), so each is
    # genuine work for the next loop run. The reference implementation for
    # every flag is the same-named flag in dogfood_calibrated.py. All target
    # `scripts/tools/run_multi_trial.py` → coverage_expected="uncovered" (the
    # pytest suite never imports `scripts/`), matching the batches above.
    # ----------------------------------------------------------------------
    SelfModTask(
        key="self-mod-multitrial-only-flag",
        description=(
            "Add an optional --only KEY CLI flag to "
            "scripts/tools/run_multi_trial.py, mirroring the same flag in "
            "scripts/tools/dogfood_calibrated.py. When set, filter the "
            "module-level TASKS to only the task whose key matches and use "
            "that filtered list everywhere TASKS is consumed by main() (the "
            "--list-tasks loop, the cell-count print, and the "
            "run_multi_trial(...) call). When the flag is provided but no "
            "task matches, exit 2 with a clear error message listing the "
            "available task keys. When the flag is absent, all tasks run as "
            "today. Use argparse. Modify only scripts/tools/run_multi_trial.py."
        ),
        target_files=("scripts/tools/run_multi_trial.py",),
        predicate=make_string_in_file_predicate(
            "scripts/tools/run_multi_trial.py", "--only"
        ),
        coverage_expected="uncovered",  # scripts/* not in pytest import graph
    ),
    SelfModTask(
        key="self-mod-multitrial-version-flag",
        description=(
            "Add an optional --version CLI flag to "
            "scripts/tools/run_multi_trial.py, mirroring the same flag in "
            "scripts/tools/dogfood_calibrated.py. It prints the liquid-org "
            "package version (read from liquid_org.__version__ if it exists, "
            "else parse it from pyproject.toml's version = \"...\" line) and "
            "exits 0 WITHOUT running anything. Reuse the same get_version() "
            "helper pattern dogfood_calibrated.py uses (you will need to "
            "`import re`) and register it with argparse action=\"version\". "
            "Modify only scripts/tools/run_multi_trial.py."
        ),
        target_files=("scripts/tools/run_multi_trial.py",),
        predicate=make_string_in_file_predicate(
            "scripts/tools/run_multi_trial.py", "--version"
        ),
        coverage_expected="uncovered",  # scripts/* not in pytest import graph
    ),
    SelfModTask(
        key="self-mod-multitrial-no-significance-flag",
        description=(
            "Add an optional --no-significance CLI flag to "
            "scripts/tools/run_multi_trial.py, mirroring the same flag in "
            "scripts/tools/dogfood_calibrated.py. run_multi_trial.py prints "
            "significance via TWO _print_lift_significance(...) calls (the "
            "binary-composite block and the fine-grained block) — when the "
            "flag is set, guard BOTH calls behind `if not "
            "args.no_significance`. The lift deltas, cost axis, and all other "
            "output MUST still print. When the flag is absent, behavior is "
            "unchanged. Use argparse. Modify only "
            "scripts/tools/run_multi_trial.py."
        ),
        target_files=("scripts/tools/run_multi_trial.py",),
        predicate=make_string_in_file_predicate(
            "scripts/tools/run_multi_trial.py", "--no-significance"
        ),
        coverage_expected="uncovered",  # scripts/* not in pytest import graph
    ),
    SelfModTask(
        key="self-mod-multitrial-repos-dir-flag",
        description=(
            "Add an optional --repos-dir PATH CLI flag to "
            "scripts/tools/run_multi_trial.py, mirroring the same flag in "
            "scripts/tools/dogfood_calibrated.py. When set, use that "
            "directory for the per-trial repos instead of the "
            "`tempfile.TemporaryDirectory(prefix='liquid-multitrial-')` "
            "block — create it with `Path(args.repos_dir).mkdir(parents="
            "True, exist_ok=True)` and pass it as repos_dir to "
            "run_multi_trial(...), and do NOT auto-delete it so failed trials "
            "can be inspected. When the flag is absent, the existing "
            "TemporaryDirectory behavior is unchanged. Use argparse. Modify "
            "only scripts/tools/run_multi_trial.py."
        ),
        target_files=("scripts/tools/run_multi_trial.py",),
        predicate=make_string_in_file_predicate(
            "scripts/tools/run_multi_trial.py", "--repos-dir"
        ),
        coverage_expected="uncovered",  # scripts/* not in pytest import graph
    ),
    # ----------------------------------------------------------------------
    # v0.9.4 backlog batch — two GENUINE capability gaps (not cosmetic):
    #   1. dogfood_calibrated.py lacks --agent-sdk, the one flag its sibling
    #      run_multi_trial.py has after v0.9.3. Operators can't run the
    #      calibrated dogfood on the PRODUCTION agent-sdk transport.
    #   2. self_mod_attempt.py hardcodes make_engine(DEFAULT_DB_URL) — alone
    #      among the tools (dogfood_calibrated/run_multi_trial have --db-path,
    #      self_mod_revert has --db-url) it can't be pointed at a scratch DB.
    # Both needles grep-verified ABSENT at registration time. Both target
    # scripts/tools/*.py → coverage_expected="uncovered".
    # ----------------------------------------------------------------------
    SelfModTask(
        key="self-mod-calibrated-agent-sdk-flag",
        description=(
            "Add an optional --agent-sdk CLI flag to "
            "scripts/tools/dogfood_calibrated.py, mirroring the same flag in "
            "scripts/tools/run_multi_trial.py. When set, build the production "
            "agent-sdk bridge seams via "
            "liquid_org.composition.bridge.build_agent_sdk_seams(\"opus\") and "
            "thread them (llm_factory + signature_client + matcher_client + "
            "signature_cache + judge_client) into the run_multi_trial(...) "
            "call instead of the default None seams; print a one-line mode "
            "banner like run_multi_trial does. When the flag is absent, the "
            "existing None-seam (direct-SDK) path is byte-identical. Use "
            "argparse. Modify only scripts/tools/dogfood_calibrated.py."
        ),
        target_files=("scripts/tools/dogfood_calibrated.py",),
        predicate=make_string_in_file_predicate(
            "scripts/tools/dogfood_calibrated.py", "--agent-sdk"
        ),
        coverage_expected="uncovered",  # scripts/* not in pytest import graph
    ),
    SelfModTask(
        key="self-mod-attempt-db-path-flag",
        description=(
            "Add an optional --db-path PATH CLI flag to "
            "scripts/tools/self_mod_attempt.py, mirroring --db-path in "
            "scripts/tools/dogfood_calibrated.py. self_mod_attempt.py "
            "currently hardcodes `engine = make_engine(DEFAULT_DB_URL)`; when "
            "--db-path is set, build the url as f\"sqlite:///{path}\" and pass "
            "it to make_engine() instead of DEFAULT_DB_URL. When the flag is "
            "absent, behavior is unchanged. Use argparse alongside the "
            "existing args. Modify only scripts/tools/self_mod_attempt.py."
        ),
        target_files=("scripts/tools/self_mod_attempt.py",),
        # NOTE: the bare string "--db-path" already appears in this file's
        # module docstring (an embedded task-description that *mentions*
        # run_multi_trial's flag), so a bare-needle predicate would be
        # degenerate (True before any change). Match the QUOTED argparse form
        # `"--db-path"` instead — absent until parser.add_argument("--db-path")
        # is actually written. The proposer must register the flag with
        # double quotes (the existing convention in every tools/ CLI).
        predicate=make_string_in_file_predicate(
            "scripts/tools/self_mod_attempt.py", '"--db-path"'
        ),
        coverage_expected="uncovered",  # scripts/* not in pytest import graph
    ),
    # ----------------------------------------------------------------------
    # v0.9.5 backlog batch — one GENUINE gap with an operational payoff.
    # real_repo_smoke.py is the only tools/ entry point with NO argparse at
    # all: it hardcodes make_engine(DEFAULT_DB_URL) and DELIBERATELY writes
    # its smoke graph to liquid.db (see its [3/5] comment). That's exactly
    # the throwaway-smoke-pollutes-liquid.db hazard the self-evolve drift
    # guard exists to catch. An OPTIONAL --db-path (defaulting to
    # DEFAULT_DB_URL, so the documented record-to-liquid.db behavior is
    # unchanged) lets an operator redirect a smoke to a scratch DB. Needle
    # grep-verified ABSENT (the file has no argparse yet).
    # ----------------------------------------------------------------------
    SelfModTask(
        key="self-mod-smoke-db-path-flag",
        description=(
            "Add an optional --db-path PATH CLI flag to "
            "scripts/tools/real_repo_smoke.py, mirroring --db-path in "
            "scripts/tools/dogfood_calibrated.py. real_repo_smoke.py has no "
            "argparse yet and hardcodes `engine = make_engine(DEFAULT_DB_URL)` "
            "in main(); add `import argparse`, parse args at the top of "
            "main(), and when --db-path is set build the url as "
            "f\"sqlite:///{path}\" and pass it to make_engine() instead of "
            "DEFAULT_DB_URL. When the flag is absent, behavior is unchanged "
            "(still DEFAULT_DB_URL, so the smoke graph still records to "
            "liquid.db as documented). Modify only "
            "scripts/tools/real_repo_smoke.py."
        ),
        target_files=("scripts/tools/real_repo_smoke.py",),
        predicate=make_string_in_file_predicate(
            "scripts/tools/real_repo_smoke.py", "--db-path"
        ),
        coverage_expected="uncovered",  # scripts/* not in pytest import graph
    ),
]


# v1.6 (loop robustness): the loop always picks the FIRST incomplete task, so a
# task whose diff repeatedly fails the gates (e.g. it keeps breaking a test)
# would pin the loop and the global circuit-breaker would then halt the WHOLE
# backlog — starving the achievable tasks behind it. `_PER_TASK_FAIL_CAP` caps
# per-task attempts: after a task fails this many times it is SKIPPED (its key
# remembered) and the loop moves on to the next achievable task. The global
# circuit-breaker still fires if many DISTINCT tasks fail back-to-back (a
# systemic problem). Both helpers are pure so the skip logic is unit-testable
# without driving a live self-mod attempt.
_PER_TASK_FAIL_CAP = 2


def _next_actionable_task(tasks, skipped_keys, repo_root):
    """Return the first task that is neither predicate-satisfied nor skipped,
    or None when every task is done or has been skipped."""
    for t in tasks:
        if t.key in skipped_keys:
            continue
        if not t.predicate(repo_root):
            return t
    return None


def _register_failure(task_fail_counts, skipped_keys, key, *, cap=_PER_TASK_FAIL_CAP):
    """Record a failed attempt for `key`; once it has failed `cap` times, add it
    to `skipped_keys` so the loop stops retrying it. Returns True iff this
    failure crossed the cap (i.e. the task was just skipped)."""
    task_fail_counts[key] = task_fail_counts.get(key, 0) + 1
    if task_fail_counts[key] >= cap:
        skipped_keys.add(key)
        return True
    return False


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--max-attempts", type=int, default=10,
        help="Cap total attempts per invocation (default: 10)",
    )
    parser.add_argument(
        "--max-consec-failures", type=int, default=3,
        help="Halt after N consecutive failures (default: 3)",
    )
    parser.add_argument(
        "--sleep", type=float, default=5.0,
        help="Seconds to sleep between attempts (default: 5)",
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Don't attempt anything; just list what would be done.",
    )
    parser.add_argument(
        "--no-cleanup", action="store_true",
        help="Don't delete failed-attempt worktrees (helps diagnose).",
    )
    parser.add_argument(
        "--allow-stale-external", action="store_true",
        help=(
            "Skip the diversity quorum guard for ALL classes. The loop "
            "normally refuses to run when the most recent external-task "
            "dogfood is older than its per-class budget (anti-overfit "
            "invariant: self-mod must be one stream among many). Use this "
            "ONLY when bootstrapping a fresh DB or running tests. "
            "(v0.9 M6.2: prefer `--allow-stale-class CLASS` for "
            "per-class scoping — the global flag is the nuclear option.)"
        ),
    )
    parser.add_argument(
        "--allow-stale-class", action="append", default=[],
        metavar="TASK_CLASS",
        help=(
            "v0.9 M6.2 (Adv M6 #4 finding #4): per-class override that "
            "exempts a specific task_class from the AND-quorum recency "
            "check. Repeatable: `--allow-stale-class code_refactor "
            "--allow-stale-class real_repo_bug_fix`. Use this when ONE "
            "class is known-broken (e.g. real_repo bootstrap failing on "
            "expired GitHub creds) so the OTHER classes still gate the "
            "loop. Strictly better than the global --allow-stale-external "
            "kill-switch which silences EVERY class's recency."
        ),
    )
    args = parser.parse_args()

    engine = make_engine(DEFAULT_DB_URL)
    create_all(engine)
    seed_talents_into(engine)

    # v0.8.1 (compounding-error reviewer #1 finding): single-source-of-
    # truth check. Adversarial review observed 308 artifact dirs on disk
    # vs 188 DB rows = 120 orphans — drift between recorded graphs and
    # on-disk artifacts. If drift > 5%, something is wrong (a DB was
    # wiped, or artifacts were created without DB writes, or the FTS5
    # index sees rows the replay scripts don't). Halt loudly rather
    # than let the matcher operate on a divided source of truth.
    drift_ok, drift_msg = _check_artifact_db_drift(engine)
    if not drift_ok:
        print(f"HALT (artifact↔DB drift): {drift_msg}")
        print("    fix the divergence before running the loop.")
        return 2

    # v0.8.3 (anti-overfit reviewer #4 finding): diversity quorum guard.
    # The v0.8.1 X mitigation (symmetric grading) wired coverage + judge
    # into the dogfood path, but the production entry point
    # `run_multi_trial` doesn't even expose `judge_enabled` — and 0
    # `code_refactor` rows were recorded in the 9+ hours after v0.8.1
    # shipped. Symmetric structurally, asymmetric operationally. This
    # guard refuses to run self-mod when the external dogfood signal has
    # gone stale (>24h) so the invariant is enforced by behavior, not
    # just by documentation.
    if not args.allow_stale_external:
        exempt = frozenset(args.allow_stale_class or ())
        diversity_ok, diversity_msg = _check_external_dogfood_recency(
            engine, exempt_classes=exempt,
        )
        if not diversity_ok:
            print(f"HALT (anti-overfit / diversity quorum): {diversity_msg}")
            print("    run scripts/tools/dogfood_calibrated.py to refresh external")
            print("    signal, OR pass --allow-stale-external to override.")
            return 2

    print("=== continuous self-evolution loop ===")
    print(f"  registry size:   {len(TASKS)}")
    print(f"  max attempts:    {args.max_attempts}")
    print(f"  max consec fail: {args.max_consec_failures}")
    print(f"  sleep:           {args.sleep}s")
    print(f"  dry run:         {args.dry_run}")
    print()

    if args.dry_run:
        for i, t in enumerate(TASKS, 1):
            done = t.predicate(REPO_ROOT)
            print(f"  [{i}] {t.key:<40} predicate_met={done}")
        return 0

    # Seams are left unset so run_self_mod_attempt uses the default LLM
    # factory (direct Anthropic SDK) for talents, signature, matcher, and
    # the auto-merge judge.
    llm_factory = None
    signature_client = None
    matcher_client = None
    signature_cache = None
    judge_client = None

    attempts = 0
    successes = 0
    consec_failures = 0
    skipped = 0
    halted_reason: str | None = None
    started_at = time.monotonic()
    # v1.6: per-task failure tracking drives the skip-stuck-task logic.
    task_fail_counts: dict[str, int] = {}
    skipped_keys: set[str] = set()

    while attempts < args.max_attempts:
        # Pick the next ACTIONABLE task (incomplete AND not skipped).
        # Re-evaluate predicates each iteration because earlier successes
        # change the codebase.
        next_task = _next_actionable_task(TASKS, skipped_keys, REPO_ROOT)

        if next_task is None:
            halted_reason = (
                f"no actionable task left ({len(skipped_keys)} skipped after "
                f"{_PER_TASK_FAIL_CAP} failures each; rest predicate-true)"
                if skipped_keys
                else "all tasks predicate-true (no work left)"
            )
            break

        attempts += 1
        print(f"--- attempt {attempts}/{args.max_attempts}: {next_task.key} ---")
        try:
            result = run_self_mod_attempt(
                next_task,
                engine=engine,
                repo_root=REPO_ROOT,
                auto_merge=True,
                llm_factory=llm_factory,
                signature_client=signature_client,
                matcher_client=matcher_client,
                signature_cache=signature_cache,
                judge_client=judge_client,
            )
        except Exception as e:
            print(f"  EXCEPTION: {type(e).__name__}: {e}")
            consec_failures += 1
            if _register_failure(task_fail_counts, skipped_keys, next_task.key):
                print(f"     ⏭ skipping {next_task.key} after "
                      f"{task_fail_counts[next_task.key]} failures; moving on")
                consec_failures = 0
            elif consec_failures >= args.max_consec_failures:
                halted_reason = f"circuit-breaker: {consec_failures} consecutive failures"
                break
            time.sleep(args.sleep)
            continue

        if result.skipped:
            skipped += 1
            print(f"  SKIPPED: {result.skip_reason}  ({result.duration_s:.1f}s)")
            # Skipped shouldn't count as failure but shouldn't count as
            # progress either. To avoid an infinite skip loop when nothing
            # is actionable, break if every task in registry is now skipped.
            if all(t.predicate(REPO_ROOT) for t in TASKS):
                halted_reason = "all tasks predicate-true (no work left)"
                break
            continue

        if result.merged:
            consec_failures = 0
            successes += 1
            print(
                f"  ✓ EVOLVED  graph={result.graph_id}  "
                f"sha={result.merged_sha[:12]}  ({result.duration_s:.1f}s)"
            )
        else:
            consec_failures += 1
            print(
                f"  ✗ FAIL  reason={result.failure_reason}  "
                f"apply={result.apply_ok} tests={result.tests_passed} "
                f"scope={result.allowlist_ok}  ({result.duration_s:.1f}s)"
            )
            if result.failure_reason and result.off_allowlist_files:
                print(f"     off-allowlist files: {result.off_allowlist_files}")
            if (
                not args.no_cleanup
                and result.branch_name
                and result.worktree_path
            ):
                cleanup_worktree(
                    result.branch_name, result.worktree_path,
                    repo_root=REPO_ROOT,
                )
                print("     cleaned up worktree + branch")
            if _register_failure(task_fail_counts, skipped_keys, next_task.key):
                print(f"     ⏭ skipping {next_task.key} after "
                      f"{task_fail_counts[next_task.key]} failures; moving on")
                consec_failures = 0
            elif consec_failures >= args.max_consec_failures:
                halted_reason = (
                    f"circuit-breaker: {consec_failures} consecutive failures"
                )
                break

        time.sleep(args.sleep)

    print()
    print("=== loop summary ===")
    print(f"  attempts:    {attempts}")
    print(f"  successes:   {successes}")
    print(f"  skipped:     {skipped}")
    if skipped_keys:
        print(f"  skipped (stuck, ≥{_PER_TASK_FAIL_CAP} fails): "
              f"{len(skipped_keys)} {sorted(skipped_keys)}")
    print(f"  consec fail: {consec_failures}")
    print(f"  elapsed:     {time.monotonic() - started_at:.1f}s")
    if halted_reason:
        print(f"  halted:      {halted_reason}")
    # `git log` shows what evolved.
    print()
    print("Recent commits on main:")
    subprocess.run(
        ["git", "log", "--oneline", "-10"],
        cwd=REPO_ROOT, check=False,
    )
    # v1.5 ROLLBACK-1: point the operator at the rollback-grade audit
    # trail. The JSONL ledger is the per-merge attribution record that
    # survives a `liquid.db` wipe — `git log` shows WHAT merged, the
    # ledger carries the grading evidence + pre/post SHAs and is what
    # `scripts/tools/self_mod_revert.py` resolves a revert from.
    ledger = REPO_ROOT / SELF_MOD_LEDGER_RELPATH
    print()
    print(f"Rollback-grade self-mod ledger: {ledger}")
    if ledger.exists():
        n_lines = sum(1 for _ in ledger.open(encoding="utf-8"))
        print(f"  ({n_lines} auto-merge record(s); "
              f"revert via scripts/tools/self_mod_revert.py)")
    else:
        print("  (no auto-merges recorded yet)")
    return 0 if successes > 0 or skipped > 0 else 1


if __name__ == "__main__":
    sys.exit(main())
