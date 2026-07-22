"""v0.9.1 self-modification harness — promoted from scripts/tools/self_mod_attempt.py.

This is the module the continuous evolution loop in
`scripts/self_evolve_loop.py` calls. The original prototype script remains
as a single-attempt entrypoint and as documentation of the design.

Flow per attempt (`run_self_mod_attempt`):
  1. Read target files from main into the task description
  2. compose_and_run → unified diff
  3. Fresh git worktree off main
  4. Apply diff + COMMIT on branch (critical for the FF-merge step)
  5. Real pytest inside the worktree
  6. Diff-allowlist safety gate
  7. Optionally: fast-forward main to the branch + cleanup worktree

Anti-overfit invariant (see north-star + anti-overfit-diverse-tasks
memory): this module is for ONE task stream. The diverse external-task
dogfood (`scripts/tools/dogfood_calibrated.py`) is preserved unchanged.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Literal

from sqlalchemy.engine import Engine

from liquid_org.composition.llm import LLMCaller
from liquid_org.composition.signature import SignatureCache
from liquid_org.dogfood import PROPOSER_TALENT_ID, _enrich_task_with_repo_context
from liquid_org.eval.coverage import (
    compute_coverage_changed_lines,
    parse_added_lines,
)
from liquid_org.eval.grader import (
    _RUFF_FOUND,
    GraderResult,
    _ruff_violation_count,
    diff_has_executable_content,
    diff_only_touches_allowlist,
    parse_diff_shape,
)
from liquid_org.eval.judge import JudgeVerdict, get_bridge_mode, judge_diff
from liquid_org.feedback.auto_evolve import (
    load_topology_for_graph,
    reflect_and_buffer,
)
from liquid_org.feedback.recorder import record_outcome_for_graph
from liquid_org.feedback.recorder.axes import grader_result_to_axes
from liquid_org.orchestrator import LLMFactory, compose_and_run
from liquid_org.runtime.patch_apply import apply_diff, extract_diff
from liquid_org.store.artifacts import write_grader_artifact, write_patch_artifact

WORKTREE_ROOT = Path(".claude/worktrees/self-mod")

# v1.5 ROLLBACK-1: project-root-relative path of the rollback-grade
# JSONL ledger. Each auto-merged self-mod appends one line carrying the
# pre/post merge SHAs + the grading evidence panel. This file is the
# audit record that SURVIVES a `liquid.db` wipe/restore — without it,
# per-merge attribution is impossible if the DB is lost. The path is a
# module constant so tests can monkeypatch it (or pass `ledger_path=`)
# to a tmp dir; production writes the real `references/` file.
SELF_MOD_LEDGER_RELPATH = Path("references/self_mod_ledger.jsonl")

# v0.8 auto-merge gate: refuse to fast-forward a self-mod whose added
# lines have less than this fraction covered by a passing test. The
# threshold is intentionally lenient (0.5 = half the added executable
# lines must be exercised) because the coverage signal is noisy on
# small diffs — a 4-line addition where 1 line is a `return None`
# fallback path can legitimately show 0.75 even when the helper IS
# used. A real dead-code refactor scores at or near 0.0; the threshold
# sits comfortably above that floor.
#
# `None` (coverage instrumentation could not run) is treated as "no
# signal" and PASSES the gate — refusing every merge when the tool
# breaks would let a transient pytest collection error block legitimate
# self-mods. The trade-off: a coverage bug that always returns None
# silently disables the gate. Surface this as a structured log entry in
# `failure_reason="vacuous"` ONLY when the value is a real float < 0.5.
# v0.8.3 hotfix: re-export the threshold from its new home in
# `liquid_org.eval.thresholds`. The bare constant lives THERE now (so
# both self_mod and recorder can read it without circular imports —
# v0.8.1's empty-`gate_thresholds`-stamp bug). External callers that
# import from `liquid_org.self_mod` keep working unchanged.
from liquid_org.eval.thresholds import COVERAGE_VACUOUS_THRESHOLD  # noqa: E402


# v0.8.1: declared expectation about whether `pytest tests/` actually
# imports the task's target files. See `SelfModTask.coverage_expected`
# for the rationale and full semantics.
CoverageExpected = Literal["covered", "uncovered", "auto"]


@dataclass(frozen=True)
class SelfModTask:
    """One self-modification task in the registry.

    `predicate(repo_root) -> bool` returns True when the task's goal is
    ALREADY met — the loop skips already-done tasks to keep cycles cheap
    and idempotent. A common predicate just greps for a marker string in
    the target file (`make_string_in_file_predicate`).

    v0.8.1 — `coverage_expected` makes the coverage-gate vs. target-files
    mismatch EXPLICIT at task-registration time. The v0.8 coverage gate
    runs `pytest tests/` under coverage with `--include={target_files}`;
    if no test imports the target's module path, the coverage subprocess
    measures zero executed lines and the gate's `vacuous` tag fires —
    even on completely legitimate diffs. The 5 historical self-mod
    commits on main (5677e8b..bb46c27) all targeted `scripts/*.py`,
    which `pytest tests/` never imports; they only merged because they
    predate the gate. With the gate live, the next run would refuse
    every one of them and trip the 3-strike circuit breaker.

      "covered"   — task targets files that `pytest tests/` exercises.
                    The coverage gate runs as today: real value below
                    threshold blocks the merge with `vacuous`.
      "uncovered" — task targets files outside the test-suite's import
                    graph. The coverage gate is SKIPPED entirely and a
                    structured warning is recorded into the
                    SelfModResult (and printed on stderr). The merge
                    proceeds; the other gates (tests, scope, judge) are
                    still load-bearing.
      "auto"      — probe before running: does ANY test file import the
                    target's module path? Yes → treat as `covered`;
                    no → treat as `uncovered`. The probe is a one-shot
                    static grep over `tests/`, NOT a coverage run.

    Default is `"auto"` so existing callers (and any future task that
    doesn't think about coverage) get the right behavior without
    explicit configuration.
    """

    key: str
    description: str
    target_files: tuple[str, ...]
    predicate: Callable[[Path], bool] = lambda repo: False
    coverage_expected: CoverageExpected = "auto"


@dataclass
class SelfModResult:
    task_key: str
    skipped: bool
    skip_reason: str | None
    graph_id: str | None
    branch_name: str | None
    worktree_path: Path | None
    apply_ok: bool
    tests_passed: bool
    allowlist_ok: bool
    off_allowlist_files: tuple[str, ...]
    merged: bool
    merged_sha: str | None
    duration_s: float
    # short tag: "no_diff" / "apply" / "commit" / "tests" / "scope" /
    # "vacuous" / "judge" / "ff".
    #
    # NOTE (v0.8.1): "coverage_skipped" is a WARNING value emitted via
    # `warnings` below — NOT a failure_reason. The v0.8.1
    # coverage_expected mechanism explicitly opts uncovered tasks (e.g.
    # scripts/* targets) out of the coverage gate; doing so must not
    # block the merge, only flag that the gate was skipped so an auditor
    # can see which gates fired and which didn't. The merge proceeds on
    # the remaining gates (tests, scope, judge).
    #
    # v0.8 added "judge" — the LLM-as-judge gate (single-axis semantic
    # check) refused the diff as fake / dead-code / cosmetic.
    failure_reason: str | None
    # v0.8 (llm-judge): None when the judge wasn't run (tests failed, scope
    # failed, or judge_client=None passed). Populated otherwise even if the
    # gate refused — so the SelfModResult diagnostics include WHY the judge
    # refused, not just THAT it did.
    judge_verdict: JudgeVerdict | None = None
    # v0.8.1: structured non-fatal warnings emitted during the attempt.
    # Today the only producer is the `coverage_expected` path: when the
    # coverage gate is skipped (declared `uncovered` task, or auto-probe
    # resolved to `uncovered`), a warning of the form
    # "coverage_gate_skipped: <reason>" is appended so the merge still
    # proceeds but the audit log shows why coverage wasn't enforced.
    warnings: tuple[str, ...] = field(default_factory=tuple)
    # v0.8.1: which coverage-policy branch this attempt actually took
    # after `coverage_expected` was resolved. Either "covered" (gate
    # ran), "uncovered" (gate skipped), or None when the attempt aborted
    # before the policy could be resolved (no diff / apply failed /
    # commit failed / skipped by predicate).
    coverage_policy: CoverageExpected | None = None

    # v1.5 ROLLBACK-1: rollback-grade audit provenance. Populated only
    # on the auto-merge success path (the JSONL ledger line written by
    # `_auto_merge_to_main` carries the same values). All default None so
    # every existing SelfModResult(...) construction is byte-unaffected.
    #
    #   `pre_merge_sha`  — `git rev-parse HEAD` on main BEFORE the
    #                      fast-forward. The parent the merge moved off.
    #   `post_merge_sha` — `git rev-parse HEAD` on main AFTER the
    #                      fast-forward. For an ff-merge this IS the
    #                      self-mod commit; the revert tool reverts THIS.
    #   `composite_z`    — z-scored composite at record time (goodhart-1
    #                      may make it None for an ungated/no-signal
    #                      self_mod). None = no signal.
    #   `mode`           — "bridge" (live-model judge via the OAuth seam)
    #                      vs "stub" (offline / fake judge). Derived from
    #                      `judge.get_bridge_mode()` unless overridden.
    #   `bridge_kind`    — caller-supplied label for WHICH bridge (e.g.
    #                      "claude-code"); None outside bridge mode.
    #   `ledger_path`    — absolute path of the JSONL ledger line written
    #                      for this merge, for test assertions + audit
    #                      reconstruction. None when no merge happened.
    pre_merge_sha: str | None = None
    post_merge_sha: str | None = None
    composite_z: float | None = None
    mode: str | None = None
    bridge_kind: str | None = None
    ledger_path: str | None = None


def make_string_in_file_predicate(rel_path: str, needle: str) -> Callable[[Path], bool]:
    """Convenience: a predicate that returns True iff `needle` appears in
    the given file. Common skip-condition for additive tasks."""

    def _check(repo_root: Path) -> bool:
        p = repo_root / rel_path
        if not p.exists():
            return False
        return needle in p.read_text(encoding="utf-8")

    return _check


def _target_files_to_module_paths(target_files: tuple[str, ...]) -> list[str]:
    """Convert relative file paths like 'liquid_org/orchestrator.py' or
    'scripts/tools/dogfood_calibrated.py' into the dotted module path that a
    test file would `import` if it wanted to exercise that file.

    Non-`.py` files contribute nothing — they can't be imported. The
    `__init__.py` -> package case is handled by collapsing the trailing
    segment ('liquid_org/store/__init__.py' -> 'liquid_org.store').
    """
    out: list[str] = []
    for rel in target_files:
        if not rel.endswith(".py"):
            continue
        # Normalize Windows / mixed separators to POSIX before splitting.
        parts = rel.replace("\\", "/").split("/")
        if parts[-1] == "__init__.py":
            parts = parts[:-1]
        else:
            parts[-1] = parts[-1][: -len(".py")]
        if not parts:
            continue
        out.append(".".join(parts))
    return out


def _probe_module_imported_by_tests(
    module_path: str, *, tests_dir: Path
) -> bool:
    """Return True iff any `.py` file under `tests_dir` imports
    `module_path` (either directly or as a parent package).

    This is the v0.8.1 auto-probe heuristic. We use static `grep`-style
    pattern matching rather than running coverage because:
      - it's deterministic and offline (no pytest subprocess to fail),
      - it only needs to answer a binary question (does ANY test mention
        the module path?), not measure execution,
      - the false-positive cost is low: classifying a file as "covered"
        when no test actually exercises it just falls through to the
        existing v0.8 vacuous gate, which already returns the right
        answer; the false-negative cost is HIGH (skipping a coverage
        gate that would have caught a dead-code refactor) so we err on
        the side of "if any test mentions it, treat as covered".

    We deliberately do NOT try to parse the AST or resolve re-exports.
    The patterns below recognize all common import forms:
        from <module> import ...
        from <module>.submod import ...
        import <module>
        import <module>.submod
        import <module> as alias
    """
    if not tests_dir.is_dir():
        return False
    escaped = re.escape(module_path)
    patterns = [
        re.compile(rf"^\s*from\s+{escaped}(?:\.[\w.]+)?\s+import\s", re.MULTILINE),
        re.compile(rf"^\s*import\s+{escaped}(?:\.[\w.]+)?(?:\s+as\s+\w+)?\s*$", re.MULTILINE),
        re.compile(rf"^\s*import\s+{escaped}(?:\.[\w.]+)?\s*(?:#|$)", re.MULTILINE),
    ]
    for py in tests_dir.rglob("*.py"):
        try:
            text = py.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        for pat in patterns:
            if pat.search(text):
                return True
    return False


def _probe_target_coverage(
    target_files: tuple[str, ...], *, repo_root: Path
) -> Literal["covered", "uncovered"]:
    """Decide whether `target_files` are in the test-suite's import graph.

    Returns "covered" if ANY target file's module path (or that module's
    top-level package) is imported by ANY `.py` file under `tests/`;
    otherwise "uncovered".

    The top-level-package check handles re-exports: a test that does
    `from liquid_org import compose_and_run` doesn't textually mention
    `liquid_org.orchestrator` but does exercise it via the
    `liquid_org/__init__.py` re-export. Without this fallback we'd
    mis-classify legitimately-covered modules as uncovered.
    """
    tests_dir = repo_root / "tests"
    module_paths = _target_files_to_module_paths(target_files)
    if not module_paths:
        # No `.py` targets at all — nothing for coverage to measure, so
        # there is no value in running the gate. Classify as uncovered
        # so the gate is skipped (and `compute_coverage_changed_lines`
        # would return None on a no-`.py` diff anyway).
        return "uncovered"
    for mod in module_paths:
        if _probe_module_imported_by_tests(mod, tests_dir=tests_dir):
            return "covered"
    # v0.8.3 fix: do NOT fall back to the top-level package match. Adv #1
    # of the v0.8.1 milestone caught this as a false-positive engine:
    # `_probe_target_coverage(("liquid_org/totally_made_up.py",))` was
    # returning "covered" because tests do `from liquid_org import X`,
    # so the top-level fallback hit even for non-existent submodules.
    # The result: any `liquid_org/*` task was auto-classified covered
    # regardless of whether tests actually exercised it — the coverage
    # gate then ran with zero changed-line coverage and refused the
    # merge as "vacuous", or worse, the task author had to manually
    # override to "uncovered" to escape, defeating the auto-probe.
    #
    # Correct semantic: "covered" means a test directly imports the
    # specific submodule. Top-level imports prove the package is
    # reachable but say nothing about whether any test exercises the
    # specific file the task targets. Authors who KNOW their target is
    # tested transitively (e.g. via `from liquid_org import X` where X
    # re-exports the target) should declare `coverage_expected="covered"`
    # explicitly — the auto-probe defaults to the conservative side
    # (uncovered → gate skipped with structured warning).
    return "uncovered"


# v0.9 M3.1: `_diff_only_touches_allowlist` and `_diff_touched_files`
# were promoted to `liquid_org.eval.grader.diff_only_touches_allowlist`
# / `diff_files_touched_set` so the bug_fix_grader can share the same
# strict-equality semantics without duplicating the regex. The local
# `_diff_only_touches_allowlist` alias keeps the existing call site
# (line ~553) byte-stable.
_diff_only_touches_allowlist = diff_only_touches_allowlist


def _make_worktree(
    task_key: str, *, repo_root: Path
) -> tuple[Path, str]:
    ts = int(time.time())
    nonce = uuid.uuid4().hex[:6]
    branch_name = f"self-mod/{task_key}-{ts}-{nonce}"
    worktree_path = repo_root / WORKTREE_ROOT / f"{task_key}-{nonce}"
    worktree_path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["git", "worktree", "add", "-b", branch_name, str(worktree_path), "main"],
        cwd=repo_root, check=True, capture_output=True,
    )
    # v1.5 ROLLBACK-2 (sec): newly-cut worktrees inherit the tree at
    # `main`. If `.gitignore` on `main` hasn't yet been updated to exclude
    # `.cache/`, any `git add -A` inside this worktree (e.g. by the
    # self-mod commit step or by a human dev poking around) would stage
    # the SignatureCache JSON files — which used to embed the raw task
    # description in plaintext (the `embedding` field is a one-sentence
    # restatement). `SignatureCache.put` now strips that field, but we
    # also belt-and-suspenders the worktree by writing `.cache/` into
    # `info/exclude` so the path is treated as ignored regardless of
    # what `.gitignore` looks like.
    #
    # NB: there are TWO gitdirs for a worktree:
    #   - `git rev-parse --git-dir`        = per-worktree (`<repo>/.git/worktrees/<name>/`)
    #   - `git rev-parse --git-common-dir` = SHARED (`<repo>/.git/`)
    # `info/exclude` is read from the COMMON dir, not the per-worktree
    # one (verified manually on git 2.43+: writing `.cache/` into the
    # per-worktree `info/exclude` is silently ignored by `check-ignore`).
    # So we resolve the common dir here. The trade-off is that the
    # exclude applies to ALL worktrees and to the main checkout — which
    # is exactly what we want anyway (the project-level `.gitignore` on
    # main also gates `.cache/`, this just makes the gate redundant).
    # The Path(worktree)/".git" naive approach would yield the worktree
    # gitdir FILE; we don't go there.
    try:
        rev = subprocess.run(
            ["git", "rev-parse", "--git-common-dir"],
            cwd=worktree_path, capture_output=True, text=True, check=True,
        )
        common_gitdir = Path(rev.stdout.strip())
        if not common_gitdir.is_absolute():
            common_gitdir = (worktree_path / common_gitdir).resolve()
        info_dir = common_gitdir / "info"
        info_dir.mkdir(parents=True, exist_ok=True)
        exclude_path = info_dir / "exclude"
        existing = exclude_path.read_text(encoding="utf-8") if exclude_path.exists() else ""
        marker = ".cache/"
        if marker not in existing.splitlines():
            sep = "" if (not existing or existing.endswith("\n")) else "\n"
            exclude_path.write_text(
                f"{existing}{sep}{marker}\n", encoding="utf-8",
            )
    except (subprocess.CalledProcessError, OSError):
        # Best-effort: the cache `put()` already strips `embedding`, so
        # failing to seed `info/exclude` here is not fatal. We swallow
        # rather than abort the worktree creation because the rest of the
        # self-mod flow does not depend on this hardening.
        pass
    return worktree_path, branch_name


def _fmt_evidence_value(value: object) -> str:
    """Render one evidence-panel value for the commit body / ledger.

    None → "n/a" (the rollback-1 contract: composite_z may be None for
    an ungated self_mod (goodhart-1), coverage may be None (goodhart-3),
    and judge may be unset (anti-overfit-3 bridge fail-closed). Floats
    are 4-sig-fig rounded so the body stays grep-stable; everything else
    is str()'d verbatim.
    """
    if value is None:
        return "n/a"
    if isinstance(value, bool):
        return "True" if value else "False"
    if isinstance(value, float):
        return f"{value:.4g}"
    return str(value)


def _evidence_panel_lines(evidence: dict[str, object]) -> list[str]:
    """Build the rollback-1 evidence-panel body lines from an evidence
    dict. Ordered + None-safe. Kept pure so the same panel feeds both the
    commit body and the operator-facing log without drift."""
    judge = evidence.get("judge")  # already a "verdict (reason)" string or None
    return [
        f"composite_raw={_fmt_evidence_value(evidence.get('composite_raw'))}",
        f"composite_z={_fmt_evidence_value(evidence.get('composite_z'))}",
        f"ruff_ok={_fmt_evidence_value(evidence.get('ruff_ok'))}",
        f"pytest={_fmt_evidence_value(evidence.get('pytest'))}",
        f"ast={_fmt_evidence_value(evidence.get('ast'))}",
        f"judge={_fmt_evidence_value(judge)}",
        f"coverage={_fmt_evidence_value(evidence.get('coverage'))} "
        f"(policy={_fmt_evidence_value(evidence.get('coverage_policy'))})",
        f"auto_merge={_fmt_evidence_value(evidence.get('auto_merge'))}",
        f"mode={_fmt_evidence_value(evidence.get('mode'))}",
        f"bridge_kind={_fmt_evidence_value(evidence.get('bridge_kind'))}",
    ]


def _commit_in_worktree(
    worktree_path: Path,
    task_key: str,
    graph_id: str,
    *,
    evidence: dict[str, object] | None = None,
) -> tuple[bool, str]:
    """Commit applied changes on the worktree's branch. Returns (ok, msg).

    v1.5 ROLLBACK-1: the commit SUBJECT line is byte-identical to the
    pre-rollback-1 form (`self-mod: <key> (graph=<id>)`) so any log-grep
    that parses it keeps working. We only ADD an evidence panel to the
    BODY — composite_raw/composite_z/ruff/pytest/ast/judge/coverage/
    auto_merge/mode/bridge_kind — so a human reading `git show` sees the
    grading provenance without cross-referencing the DB. `evidence=None`
    falls back to the pre-rollback-1 body (back-compat for any caller
    that doesn't thread the panel)."""
    subprocess.run(
        ["git", "add", "-A"],
        cwd=worktree_path, check=True, capture_output=True,
    )
    message = (
        f"self-mod: {task_key} (graph={graph_id})\n\n"
        f"Composed by liquid_org.orchestrator.compose_and_run.\n"
    )
    if evidence is not None:
        panel = "\n".join(_evidence_panel_lines(evidence))
        message += f"\nEvidence panel (v1.5 rollback-1):\n{panel}\n"
    message += "Co-Authored-By: Claude <noreply@anthropic.com>"
    result = subprocess.run(
        [
            "git",
            "-c", "user.name=liquid-org self-mod",
            "-c", "user.email=self-mod@liquid-org.local",
            "commit",
            "-m",
            message,
        ],
        cwd=worktree_path, capture_output=True, text=True,
    )
    return result.returncode == 0, (result.stderr or result.stdout).strip()


def _amend_commit_evidence(
    worktree_path: Path,
    task_key: str,
    graph_id: str,
    *,
    evidence: dict[str, object],
) -> tuple[bool, str]:
    """v1.5 ROLLBACK-1: rewrite the worktree's HEAD commit message to
    carry the full evidence panel.

    The initial `_commit_in_worktree` runs BEFORE pytest/coverage/judge
    (it must — the FF-merge step needs a commit, and pytest grades the
    working tree). The grading evidence (composite, coverage, judge) is
    only known after those gates run, so we `git commit --amend` here —
    just before the merge — to stamp the panel onto the commit that will
    actually land on main. The SUBJECT line stays byte-identical; only
    the BODY gains the panel. No tree change → `--amend` is a pure
    message rewrite (same parent, same tree, new commit object)."""
    panel = "\n".join(_evidence_panel_lines(evidence))
    message = (
        f"self-mod: {task_key} (graph={graph_id})\n\n"
        f"Composed by liquid_org.orchestrator.compose_and_run.\n"
        f"\nEvidence panel (v1.5 rollback-1):\n{panel}\n"
        f"Co-Authored-By: Claude <noreply@anthropic.com>"
    )
    try:
        result = subprocess.run(
            [
                "git",
                "-c", "user.name=liquid-org self-mod",
                "-c", "user.email=self-mod@liquid-org.local",
                "commit",
                "--amend",
                "-m",
                message,
            ],
            cwd=worktree_path, capture_output=True, text=True,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        # Best-effort: the panel is ALSO captured in the durable JSONL
        # ledger, so a failure to rewrite the commit message (e.g. a
        # missing worktree in a stubbed test path) must not abort the
        # merge. Return the failure so the caller can warn.
        return False, f"{type(exc).__name__}: {exc}"
    return result.returncode == 0, (result.stderr or result.stdout).strip()


def _run_pytest_in(worktree_path: Path) -> tuple[bool, str]:
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "tests/", "-q", "--tb=line", "-x"],
        cwd=worktree_path, capture_output=True, text=True, timeout=240,
    )
    output = (result.stdout + result.stderr)[-2000:]
    return result.returncode == 0, output


def _utc_now_iso() -> str:
    """ISO-8601 UTC timestamp for the ledger. Isolated so the library
    path can be made deterministic in tests via the `now=` kwarg on
    `run_self_mod_attempt` (which stamps at the call site) — production
    leaves `now=None` and this function supplies wall-clock UTC."""
    return datetime.now(timezone.utc).isoformat()


def _append_ledger_line(
    ledger_path: Path, record: dict[str, object]
) -> None:
    """Append one JSON line to the rollback-grade ledger, creating the
    parent dir if needed. Best-effort-fatal: a write failure here means
    the merge has NO durable audit record, so we let the OSError
    propagate to the caller (which surfaces it as an `ff` failure rather
    than silently merging unrecorded)."""
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    with ledger_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, sort_keys=True) + "\n")


def _auto_merge_to_main(
    branch_name: str,
    worktree_path: Path,
    *,
    repo_root: Path,
    ledger_record: dict[str, object] | None = None,
    ledger_path: Path | None = None,
) -> tuple[bool, str]:
    """Fast-forward main to branch. Returns (ok, sha-or-message).

    v1.5 ROLLBACK-1: capture `pre_merge_sha` (main HEAD BEFORE the
    fast-forward) and `post_merge_sha` (AFTER), and — when a
    `ledger_record` is supplied — append a JSONL line carrying both SHAs
    plus the grading evidence to `ledger_path`
    (default `references/self_mod_ledger.jsonl`). The ledger is the
    rollback-grade record that survives a `liquid.db` wipe: the revert
    tool resolves a merge from this file even when the DB is gone. The
    pre_merge_sha + post_merge_sha are written back into the returned
    `ledger_record` (mutated in place) so the caller can mirror them onto
    the SelfModResult."""
    ancestor_check = subprocess.run(
        ["git", "merge-base", "--is-ancestor", "main", branch_name],
        cwd=repo_root, capture_output=True,
    )
    if ancestor_check.returncode != 0:
        return False, "non-fast-forward: main diverged since worktree creation"
    # v1.5 ROLLBACK-1: snapshot the pre-merge main HEAD. This is the
    # parent the fast-forward moves OFF; the revert tool uses
    # post_merge_sha (the self-mod commit) but pre_merge_sha makes the
    # ledger line self-describing (what main pointed at before).
    pre_merge_sha = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=repo_root, capture_output=True, text=True,
    ).stdout.strip()
    checkout = subprocess.run(
        ["git", "checkout", "main"],
        cwd=repo_root, capture_output=True, text=True,
    )
    if checkout.returncode != 0:
        return False, f"git checkout main failed: {checkout.stderr.strip()}"
    # Re-read pre_merge_sha after checkout in case HEAD wasn't already on
    # main (the ancestor check above operates on refs, not the worktree's
    # current HEAD).
    pre_merge_sha = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=repo_root, capture_output=True, text=True,
    ).stdout.strip()
    merge = subprocess.run(
        ["git", "merge", "--ff-only", branch_name],
        cwd=repo_root, capture_output=True, text=True,
    )
    if merge.returncode != 0:
        return False, f"git merge --ff-only failed: {merge.stderr.strip()}"
    new_head = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=repo_root, capture_output=True, text=True,
    ).stdout.strip()

    # v1.5 ROLLBACK-1: write the durable audit line BEFORE removing the
    # worktree. If the ledger write fails we still have the merged commit
    # on main, but we surface the failure so the operator knows the audit
    # trail is incomplete.
    if ledger_record is not None:
        ledger_record["pre_merge_sha"] = pre_merge_sha
        ledger_record["post_merge_sha"] = new_head
        target = (
            ledger_path
            if ledger_path is not None
            else repo_root / SELF_MOD_LEDGER_RELPATH
        )
        _append_ledger_line(target, ledger_record)

    subprocess.run(
        ["git", "worktree", "remove", "--force", str(worktree_path)],
        cwd=repo_root, capture_output=True,
    )
    return True, new_head


def _gate_decision(
    *,
    tests_passed: bool,
    allowlist_ok: bool,
    coverage_changed: float | None,
    threshold: float = COVERAGE_VACUOUS_THRESHOLD,
    coverage_policy: CoverageExpected = "covered",
    diff_has_executable_py: bool = True,
) -> str | None:
    """Decide which (if any) gate is failing before the auto-merge step.

    Returns a short tag identifying the failure, or None if every gate
    passes (caller can proceed to the fast-forward merge). Extracted as
    a pure function so the v0.8 vacuous-coverage gate can be unit-tested
    without spinning up the full self-mod flow.

    Order matters and is load-bearing:
      1. `tests` — pytest failure is the most important signal; no
         downstream check is meaningful if the test suite is red.
      2. `scope` — the diff touched files outside the task's allowlist;
         a coverage win on out-of-scope edits would still merge unwanted
         changes, so this comes before the coverage check.
      3. `vacuous` — the v0.8 dead-code refusal: real-float
         `coverage_changed` below `threshold` means the diff's added
         lines exist but no test exercises them.
      4. `coverage_no_signal` — v1.5 GOODHART-3 follow-up. When the
         policy is "covered" AND the diff has executable Python added
         lines AND coverage returned None (subprocess crash / no
         instrumentation), we FAIL rather than vacuously PASS. Pre-
         goodhart-3, None-on-real-diff silently PASSed; combined with
         the goodhart-3 vacuous-diff content-shape gate (which is what
         the caller MUST run BEFORE coverage so this branch only fires
         on tooling failure, not on diffs with zero executable adds),
         a None here is now unambiguously a tooling crash.

    v0.8.1: when `coverage_policy="uncovered"` the vacuous + no-signal
    checks are SKIPPED entirely — the caller has declared (or
    auto-probed) that the targets are outside the test-suite's import
    graph, so a low or None value from `compute_coverage_changed_lines`
    is expected and meaningless. `auto` is resolved to "covered" or
    "uncovered" before this function is called; passing "auto" here is
    treated as "covered" (the conservative default — run the gate).

    `diff_has_executable_py` is True when `count_executable_added_lines`
    on the diff yields at least one Python `.py` added line. The
    no-signal branch only fires when this is True — otherwise None
    coverage on a non-Python diff (e.g., a YAML config self-mod) is the
    legitimate "no python to measure" case, and we PASS it.
    """
    if not tests_passed:
        return "tests"
    if not allowlist_ok:
        return "scope"
    if coverage_policy == "uncovered":
        return None
    if coverage_changed is not None and coverage_changed < threshold:
        return "vacuous"
    if coverage_changed is None and diff_has_executable_py:
        # v1.5 GOODHART-3: real diff, tooling failed to produce a
        # signal. Refuse rather than vacuously PASS — the upstream
        # vacuous-diff content-shape gate already filtered out
        # diffs whose `count_executable_added_lines == 0`, so a None
        # here is unambiguously a coverage subprocess problem on a
        # diff that DID add executable code.
        return "coverage_no_signal"
    return None


def _record_zero(
    graph_id: str, *, engine: Engine, reason: str
) -> None:
    record_outcome_for_graph(
        graph_id,
        GraderResult(ruff_ok=False, pytest_ok=False, raw={}),
        task_class="self_mod", engine=engine,
        change_applied=False, no_op_reason=reason,
    )


def run_self_mod_attempt(
    task: SelfModTask,
    *,
    engine: Engine,
    repo_root: Path,
    auto_merge: bool = False,
    judge_client: LLMCaller | None = None,
    judge_enabled: bool = True,
    llm_factory: LLMFactory | None = None,
    signature_client: LLMCaller | None = None,
    matcher_client: LLMCaller | None = None,
    signature_cache: SignatureCache | None = None,
    now: str | None = None,
    mode: str | None = None,
    bridge_kind: str | None = None,
    ledger_path: Path | None = None,
) -> SelfModResult:
    """One self-modification attempt end-to-end.

    Returns a SelfModResult covering every branch of the flow. Caller is
    responsible for cleanup of failed-attempt worktrees (we leave them in
    place for diagnosis).

    v0.8 (llm-judge): when `judge_enabled=True` (default) and `auto_merge`
    is requested, after tests + allowlist pass the LLM-as-judge gate is
    invoked BEFORE fast-forward merge. The judge's verdict is recorded
    into `raw_outcome.judge_verdict` for audit. `judge_client` defaults
    to a Haiku-backed client (see `liquid_org.eval.judge`). Tests inject
    a fake client; pass `judge_enabled=False` to skip the gate entirely
    when calling from a context where the judge is not desired (e.g. a
    diagnostic run where you want to see what the merge gate WOULD do
    without the LLM round-trip).

    v0.8.1 (coverage_expected): the task may declare whether its target
    files are in `pytest tests/`'s import graph. If declared (or
    auto-probed) as "uncovered" the v0.8 coverage gate is SKIPPED and a
    structured warning is appended to `result.warnings`; the merge still
    proceeds on the other gates. See `SelfModTask.coverage_expected`.

    v1.5 ROLLBACK-1 (audit trail): on the auto-merge SUCCESS path this
    fn (a) amends the worktree commit with an evidence panel
    (composite/ruff/pytest/ast/judge/coverage/auto_merge/mode) — subject
    line unchanged — and (b) appends a JSONL line to the rollback-grade
    ledger (`references/self_mod_ledger.jsonl` by default; override via
    `ledger_path=`). The ledger carries pre/post merge SHAs and is the
    per-merge attribution record that SURVIVES a `liquid.db` wipe — the
    `scripts/tools/self_mod_revert.py` tool resolves merges from it.

      `now`         — ISO timestamp stamped into the ledger line; pass a
                      fixed value in tests for determinism (defaults to
                      wall-clock UTC via `_utc_now_iso`).
      `mode`        — "bridge" / "stub" override; derived from
                      `judge.get_bridge_mode()` when None.
      `bridge_kind` — label for WHICH bridge ("claude-code"); audit only.
      `ledger_path` — override the ledger destination (tests point this
                      at a tmp dir so the real `references/` is never
                      touched).
    """
    t0 = time.monotonic()

    # Idempotency: skip already-done tasks cheaply.
    if task.predicate(repo_root):
        return SelfModResult(
            task_key=task.key, skipped=True,
            skip_reason="predicate already true",
            graph_id=None, branch_name=None, worktree_path=None,
            apply_ok=False, tests_passed=False,
            allowlist_ok=True, off_allowlist_files=(),
            merged=False, merged_sha=None,
            duration_s=time.monotonic() - t0,
            failure_reason=None,
        )

    snapshots = {
        rel: (repo_root / rel).read_text(encoding="utf-8")
        for rel in task.target_files
        if (repo_root / rel).exists()
    }
    enriched = _enrich_task_with_repo_context(task.description, snapshots)

    graph_id, state, _signature = compose_and_run(
        enriched,
        engine=engine,
        retrieval_enabled=True,
        llm_factory=llm_factory,
        signature_client=signature_client,
        matcher_client=matcher_client,
        signature_cache=signature_cache,
    )

    proposer_output = state.get("artifacts", {}).get(PROPOSER_TALENT_ID, "")
    diff = extract_diff(proposer_output)

    if diff is None:
        _record_zero(graph_id, engine=engine, reason="no diff")
        return SelfModResult(
            task_key=task.key, skipped=False, skip_reason=None,
            graph_id=graph_id, branch_name=None, worktree_path=None,
            apply_ok=False, tests_passed=False,
            allowlist_ok=False, off_allowlist_files=(),
            merged=False, merged_sha=None,
            duration_s=time.monotonic() - t0, failure_reason="no_diff",
        )

    worktree_path, branch_name = _make_worktree(task.key, repo_root=repo_root)
    apply_ok, apply_msg = apply_diff(diff, worktree_path)
    write_patch_artifact(
        graph_id, diff=diff, apply_ok=apply_ok, apply_message=apply_msg
    )

    if not apply_ok:
        _record_zero(graph_id, engine=engine, reason=apply_msg)
        return SelfModResult(
            task_key=task.key, skipped=False, skip_reason=None,
            graph_id=graph_id, branch_name=branch_name,
            worktree_path=worktree_path,
            apply_ok=False, tests_passed=False,
            allowlist_ok=False, off_allowlist_files=(),
            merged=False, merged_sha=None,
            duration_s=time.monotonic() - t0, failure_reason="apply",
        )

    commit_ok, commit_msg = _commit_in_worktree(worktree_path, task.key, graph_id)
    if not commit_ok:
        _record_zero(graph_id, engine=engine, reason=f"commit failed: {commit_msg}")
        return SelfModResult(
            task_key=task.key, skipped=False, skip_reason=None,
            graph_id=graph_id, branch_name=branch_name,
            worktree_path=worktree_path,
            apply_ok=True, tests_passed=False,
            allowlist_ok=False, off_allowlist_files=(),
            merged=False, merged_sha=None,
            duration_s=time.monotonic() - t0, failure_reason="commit",
        )

    tests_passed, test_output = _run_pytest_in(worktree_path)
    allowlist_ok, off = _diff_only_touches_allowlist(diff, task.target_files)

    # v1.5 GOODHART-3: vacuous-diff content-shape gate. Sibling to the
    # path-allowlist gate immediately above. Catches diffs that pass
    # the path check (touch in-scope .py files) but whose CONTENT is
    # shape-only: whitespace, comment-only, or pure-deletion. Pre-
    # goodhart-3, those reached auto-merge as do-nothing self-mods —
    # the matcher then "learned" from successful rows whose actual code
    # change was zero.
    #
    # Ordering rationale (the gate stack is now scope → shape → tests →
    # coverage → judge): we run this FIRST after the path-allowlist
    # check so a vacuous diff short-circuits with `record_zero` BEFORE
    # the (possibly expensive) coverage subprocess and judge LLM call.
    # The tests step has already run by this point in the chronology
    # (it's load-bearing for the merge anyway and runs offline-cheap),
    # but the GATE-DECISION order in `_gate_decision` puts vacuous_diff
    # ahead of coverage because a vacuous diff makes a coverage failure
    # redundant.
    has_executable, exec_count, _exec_reason = diff_has_executable_content(diff)
    if not has_executable:
        _record_zero(graph_id, engine=engine, reason="vacuous_diff")
        return SelfModResult(
            task_key=task.key, skipped=False, skip_reason=None,
            graph_id=graph_id, branch_name=branch_name,
            worktree_path=worktree_path,
            apply_ok=True, tests_passed=tests_passed,
            allowlist_ok=allowlist_ok,
            off_allowlist_files=tuple(sorted(off)),
            merged=False, merged_sha=None,
            duration_s=time.monotonic() - t0, failure_reason="vacuous_diff",
        )

    # v1.5 GOODHART-1: actually run ruff against the worktree post-apply
    # so the recorded `ruff_ok` axis reflects lint reality instead of
    # the pre-goodhart-1 alias `ruff_ok = tests_passed`. Mirrors
    # `grader.py:951-958` (the bug-fix grader's ruff call) so both
    # paths use the same sandboxed env + concise output + JSON
    # violation-count fallback. Ruff is a lint-only run, not budgeted
    # under any timeout: fast in absolute terms (whole-tree on a
    # ~10k-LOC repo finishes in <1s) and bounded by source size, not
    # test-suite size.
    #
    # `FileNotFoundError` is the "ruff binary not installed" path. The
    # bug-fix grader doesn't hit this because the project's own deps
    # ship ruff, but we still guard against it here: treat
    # ruff-not-installed as `ruff_ok=False` (CONSERVATIVE — refuses
    # to claim a clean lint when we have no evidence). The matcher's
    # downstream `_passed_all_axes` filter then ALSO refuses the row,
    # which is the gate-honest outcome.
    ruff_text = ""
    try:
        from liquid_org.security import safe_subprocess_env
        ruff_proc = subprocess.run(
            ["ruff", "check", "."],
            cwd=worktree_path, capture_output=True, text=True,
            encoding="utf-8", errors="replace",
            env=safe_subprocess_env(),
        )
        ruff_ok = ruff_proc.returncode == 0
        ruff_text = (ruff_proc.stdout or "") + (ruff_proc.stderr or "")
    except FileNotFoundError:
        ruff_ok = False

    # Two-call pattern mirrored from `grade_refactor`: JSON output for
    # an exact count, fallback to the concise "Found N errors." regex.
    # `None` means we couldn't parse either way — surfaced verbatim
    # into the GraderResult so the recorder's `_ruff_fraction` axis
    # falls back to the binary `ruff_ok` mapping.
    ruff_violations: int | None = None
    if ruff_ok is not False or ruff_text:
        ruff_violations = _ruff_violation_count(worktree_path)
        if ruff_violations is None:
            m = _RUFF_FOUND.search(ruff_text)
            if m:
                ruff_violations = int(m.group("n"))
            elif ruff_ok:
                ruff_violations = 0

    # v0.8 diagnostic-dims: extract diff shape stats so the recorder
    # writes diff_lines / files_touched axes for self-mod graphs too.
    diff_added, diff_removed, diff_files = parse_diff_shape(diff)

    # v0.8.1: resolve the task's declared coverage policy BEFORE
    # spending a coverage subprocess we may not need. `auto` triggers a
    # static probe over `tests/`; explicit `covered` / `uncovered`
    # short-circuit straight to the gate decision. The probe runs
    # against `repo_root` (where the tests live), not the fresh
    # worktree — the test suite layout is the same either way and we
    # avoid an extra fs round-trip.
    warnings_acc: list[str] = []
    declared = task.coverage_expected
    if declared == "auto":
        resolved_policy: CoverageExpected = _probe_target_coverage(
            task.target_files, repo_root=repo_root
        )
    else:
        resolved_policy = declared

    # v0.8 coverage-axis: compute coverage of changed lines ONLY when
    # tests passed AND the policy expects coverage. When tests fail the
    # coverage data is meaningless ("0% covered because tests crashed"
    # is a tests problem, not a vacuous-diff problem; the `tests`
    # failure reason already gates the merge). When tests pass and the
    # policy is "covered", intersect the diff's added Python lines with
    # the executed-line set. None means instrumentation failed →
    # treated as "no signal" by the gate (passes; surfaced in artifact
    # for audit).
    #
    # v0.8.1: when `resolved_policy == "uncovered"` the coverage gate is
    # SKIPPED entirely — the targets are outside the test-suite's import
    # graph so the subprocess would return ~0.0 every time and the
    # `vacuous` tag would block legitimate self-mods on `scripts/*`. We
    # skip the subprocess (wall-clock + flakiness savings) and emit a
    # structured warning so the audit shows which gates fired.
    coverage_changed: float | None = None
    if tests_passed and resolved_policy == "covered":
        coverage_changed = compute_coverage_changed_lines(worktree_path, diff)
    elif tests_passed and resolved_policy == "uncovered":
        reason = (
            "declared coverage_expected='uncovered'"
            if declared == "uncovered"
            else "auto-probe: no tests/ file imports the target's module"
        )
        warning_msg = (
            f"coverage_gate_skipped: target_files not in pytest "
            f"import graph ({reason})"
        )
        warnings_acc.append(warning_msg)
        # Surface on stderr so a human watching the loop sees it without
        # mining the SelfModResult.
        print(f"  ! {warning_msg}", file=sys.stderr)

    # v1.5 GOODHART-3: precompute whether the diff has Python executable
    # added lines. Threaded into both the judge precondition below and
    # the `_gate_decision` call further down so the None-coverage
    # branches agree on what counts as "real diff but no signal" vs
    # "no python to measure."
    diff_has_executable_py = any(
        bool(lines)
        for path, lines in parse_added_lines(diff).items()
        if path.endswith(".py")
    )

    # v0.8 llm-judge: semantic gate. Runs ONLY when ALL earlier gates
    # have cleared (tests + allowlist + coverage) AND auto-merge is
    # requested AND the judge is enabled. There's no value in asking
    # the judge about a patch we wouldn't merge anyway; skipping the
    # API call keeps disabled-merge runs cheap and offline-capable.
    #
    # v0.8.1: for `uncovered` tasks we treat coverage as vacuously-OK
    # for the judge precondition — the gate is intentionally skipped,
    # not "no signal", so the judge should still see the patch.
    #
    # v1.5 GOODHART-3: a None coverage_changed only counts as "OK" for
    # the judge precondition when the diff added NO executable Python
    # lines (so there's legitimately nothing to measure). When the diff
    # DID add Python code but coverage returned None, that's a tooling
    # crash on a real diff — we skip the judge (the gate below will
    # refuse with `coverage_no_signal`).
    merged = False
    merged_sha: str | None = None
    failure_reason: str | None = None
    verdict: JudgeVerdict | None = None
    coverage_ok = (
        resolved_policy == "uncovered"
        or (coverage_changed is None and not diff_has_executable_py)
        or (
            coverage_changed is not None
            and coverage_changed >= COVERAGE_VACUOUS_THRESHOLD
        )
    )
    if (
        tests_passed
        and allowlist_ok
        and coverage_ok
        and auto_merge
        and judge_enabled
    ):
        verdict = judge_diff(diff, task.description, client=judge_client)

    # Record the outcome with the judge verdict attached BEFORE the
    # merge decision — that way the DB audit always shows the judge's
    # reasoning, even on refusals.
    #
    # v1.5 GOODHART-1: `ruff_ok` and `ruff_violations` now come from
    # the real ruff invocation above, NOT from `tests_passed`. Pre-
    # goodhart-1 the alias `ruff_ok=tests_passed` meant any pytest-
    # passing diff scored ruff=1.0 and (combined with the vacuous
    # `ast_validation={}` → ast=1.0 collapse) every passing self-mod
    # got composite=1.0 — structurally pinned, not measured. The
    # matcher then learned to reuse those rows as if they had survived
    # a real lint gate.
    grader_result = GraderResult(
        ruff_ok=ruff_ok, pytest_ok=tests_passed,
        ast_validation={}, raw={"pytest": test_output, "ruff": ruff_text},
        pytest_passed=1 if tests_passed else 0,
        pytest_failed=0 if tests_passed else 1,
        ruff_violations=ruff_violations,
        diff_added_lines=diff_added,
        diff_removed_lines=diff_removed,
        diff_files_touched=diff_files,
        coverage_changed_lines=coverage_changed,
        judge_verdict=verdict.to_dict() if verdict is not None else None,
    )
    write_grader_artifact(
        graph_id, ruff_ok=ruff_ok, pytest_ok=tests_passed,
        ast_validation={}, raw={
            "pytest": test_output[:2000],
            "ruff": ruff_text[:2000],
        },
    )
    normalized = record_outcome_for_graph(
        graph_id, grader_result, task_class="self_mod",
        engine=engine, change_applied=True,
    )
    # v1.5 ROLLBACK-1: capture the raw + z-scored composite for the
    # evidence panel / ledger. `grader_result_to_axes` is the same pure
    # function the recorder ran above; recomputing it here is cheap and
    # avoids re-reading the row from the DB. Both may legitimately be
    # None (goodhart-1: empty ast_validation → composite=None for the
    # self_mod path; or degenerate priors → composite_z=None).
    raw_axes_for_panel = grader_result_to_axes(
        grader_result, task_class="self_mod"
    )
    composite_raw = raw_axes_for_panel.get("composite")
    composite_z = (normalized or {}).get("composite")

    # v1.3-m6.2: reflector hook. Per-trial side effect — feeds a
    # TopologySuggestion into the candidate buffer when the reflector
    # has an actionable edit. Conservative-fail wrapped; no-op when
    # LIQUID_V1_3_M6_2_AUTOEVOLVE_ENABLED is unset.
    _reflect_topology = load_topology_for_graph(engine, graph_id)
    if _reflect_topology is not None:
        # self-mod outcome decision: tests passed = real pass. The
        # judge verdict is a separate stronger gate below; for the
        # reflector's narrative ("did this team produce a working
        # patch?") tests_passed is the load-bearing bit.
        reflect_and_buffer(
            engine,
            run_id=None,  # self_mod attempts don't carry run_id today
            source_graph_id=graph_id,
            task_description=enriched,
            topology=_reflect_topology,
            trace_messages=list(state.get("messages", [])),
            outcome_decision=bool(tests_passed),
        )

    # v1.5 gate stack (ORDER MATTERS — early gates short-circuit):
    #   1. scope (path allowlist) — handled inline above before this fn
    #   2. shape (vacuous_diff content check) — handled inline above
    #   3. tests pass (existing)
    #   4. coverage of changed lines is real and >= threshold (v0.8-A;
    #      SKIPPED when v0.8.1 coverage_policy == "uncovered")
    #      4b. v1.5 GOODHART-3: None coverage on a real diff with Python
    #          executable added lines is now a FAIL (coverage_no_signal)
    #          instead of a vacuous PASS.
    #   5. judge verdict is True (v0.8-B)
    # Anything else → fast-forward merge to main.
    #
    # `diff_has_executable_py` (computed above with the judge
    # precondition) answers "could the coverage subprocess plausibly
    # produce a non-None signal for this diff?" — see its definition
    # for the rationale. The same bool drives both the judge
    # precondition and the gate decision so they stay in agreement.
    failure_reason = _gate_decision(
        tests_passed=tests_passed,
        allowlist_ok=allowlist_ok,
        coverage_changed=coverage_changed,
        coverage_policy=resolved_policy,
        diff_has_executable_py=diff_has_executable_py,
    )
    if failure_reason is None and verdict is not None and verdict.decision is False:
        # v0.8 judge gate. Judge said "fake" — refuse the merge and
        # leave the worktree so a human can inspect the diff + the
        # judge's reasoning. The graph is recorded above (with verdict
        # attached) so the matcher still sees the tests-passed signal
        # but the bad patch never reaches main.
        failure_reason = "judge"

    # v1.5 ROLLBACK-1: resolve the run mode for the evidence panel +
    # ledger. The caller may pass `mode` explicitly; otherwise derive it
    # from the process-wide bridge-mode hook (anti-overfit-3): "bridge"
    # when a live-model judge seam is active, else "stub" (offline /
    # fake-judge). `bridge_kind` is a caller-supplied label for WHICH
    # bridge ("claude-code"); None outside bridge mode.
    resolved_mode = mode if mode is not None else (
        "bridge" if get_bridge_mode() else "stub"
    )
    judge_panel: str | None = None
    if verdict is not None:
        judge_panel = (
            f"{'pass' if verdict.decision else 'refuse'} ({verdict.reason})"
        )
    evidence = {
        "composite_raw": composite_raw,
        "composite_z": composite_z,
        "ruff_ok": ruff_ok,
        "pytest": tests_passed,
        # ast_validation is structurally empty for the self_mod path
        # (goodhart-1); surface that as "n/a" rather than a fake 1.0.
        "ast": None,
        "judge": judge_panel,
        "coverage": coverage_changed,
        "coverage_policy": resolved_policy,
        "auto_merge": bool(auto_merge),
        "mode": resolved_mode,
        "bridge_kind": bridge_kind,
    }

    pre_merge_sha: str | None = None
    post_merge_sha: str | None = None
    ledger_path_used: str | None = None
    if failure_reason is None and auto_merge:
        # v1.5 ROLLBACK-1: amend the worktree commit with the evidence
        # panel BEFORE merging so the commit that lands on main carries
        # the full provenance. Subject line stays byte-identical.
        # Best-effort: an amend failure does not block the merge (the
        # panel is also captured in the JSONL ledger), but we surface it
        # on stderr so an operator notices.
        amend_ok, amend_msg = _amend_commit_evidence(
            worktree_path, task.key, graph_id, evidence=evidence
        )
        if not amend_ok:
            print(
                f"  ! rollback-1: commit --amend (evidence panel) failed: "
                f"{amend_msg}",
                file=sys.stderr,
            )
        ledger_record: dict[str, object] = {
            "timestamp_iso": now or _utc_now_iso(),
            "graph_id": graph_id,
            "task_key": task.key,
            "composite_raw": composite_raw,
            "composite_z": composite_z,
            "judge_decision": (
                verdict.decision if verdict is not None else None
            ),
            "coverage": coverage_changed,
            "mode": resolved_mode,
            "bridge_kind": bridge_kind,
            "auto_merge": True,
        }
        target_ledger = (
            ledger_path
            if ledger_path is not None
            else repo_root / SELF_MOD_LEDGER_RELPATH
        )
        ok, msg = _auto_merge_to_main(
            branch_name, worktree_path, repo_root=repo_root,
            ledger_record=ledger_record, ledger_path=target_ledger,
        )
        if ok:
            merged = True
            merged_sha = msg
            # `_auto_merge_to_main` mutated ledger_record in place with
            # the captured SHAs; mirror them onto the result for tests +
            # ledger reconstruction.
            pre_merge_sha = ledger_record.get("pre_merge_sha")  # type: ignore[assignment]
            post_merge_sha = ledger_record.get("post_merge_sha")  # type: ignore[assignment]
            ledger_path_used = str(target_ledger)
        else:
            failure_reason = "ff"

    return SelfModResult(
        task_key=task.key, skipped=False, skip_reason=None,
        graph_id=graph_id, branch_name=branch_name,
        worktree_path=worktree_path if not merged else None,
        apply_ok=True, tests_passed=tests_passed,
        allowlist_ok=allowlist_ok, off_allowlist_files=tuple(sorted(off)),
        merged=merged, merged_sha=merged_sha,
        duration_s=time.monotonic() - t0,
        failure_reason=failure_reason,
        judge_verdict=verdict,
        warnings=tuple(warnings_acc),
        coverage_policy=resolved_policy,
        pre_merge_sha=pre_merge_sha,
        post_merge_sha=post_merge_sha,
        composite_z=composite_z,
        mode=resolved_mode,
        bridge_kind=bridge_kind,
        ledger_path=ledger_path_used,
    )


def cleanup_worktree(
    branch_name: str, worktree_path: Path, *, repo_root: Path
) -> None:
    """Best-effort cleanup of a failed-attempt worktree + branch."""
    if worktree_path and worktree_path.exists():
        subprocess.run(
            ["git", "worktree", "remove", "--force", str(worktree_path)],
            cwd=repo_root, capture_output=True,
        )
    if branch_name:
        subprocess.run(
            ["git", "branch", "-D", branch_name],
            cwd=repo_root, capture_output=True,
        )
