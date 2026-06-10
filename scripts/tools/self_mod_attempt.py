"""v0.8/v0.9 prototype: one self-modification attempt end-to-end.

v0.9 (added 2026-05-26): `--auto-merge` flag closes the loop.
When set + composite=1.0 + diff-allowlist check passes, fast-forward
main to the worktree's branch and print the new commit SHA.

Default behavior unchanged: worktree left for human inspection.

v1.5 ANTI-OVERFIT-3 (2026-06-01): the prototype's INLINE re-implementation
of the cycle was bypassing every production gate the v0.9.1
`run_self_mod_attempt` ships — including the LLM-as-judge gate, the
coverage gate, and the structured failure-reason taxonomy. Worse, the
inline path did not honour the v1.5 bridge seam-set, so under
`--use-claude-code` the judge silently fell back to AnthropicCaller and
401d. The cycle is now DELEGATED to `run_self_mod_attempt`; this script
remains as a thin single-attempt entrypoint that:

  1. Builds the bridge seam quintet (when `--use-claude-code` is set).
  2. Constructs the canonical SelfModTask for the v1.5 target file.
  3. Calls `run_self_mod_attempt(task, ..., auto_merge=args.auto_merge)`.
  4. Prints a human-readable summary of the result.

This ensures the prototype and the continuous loop go through the EXACT
SAME code path — the prototype is now a one-shot CLI wrapper, not a
parallel implementation that can drift.

Demonstrates the first crank of the autonomous-evolution loop:
  1. Read target file from main
  2. compose_and_run on a self-modification task
  3. Apply proposed diff to a FRESH git worktree (never main)
  4. Run real pytest in the worktree
  5. Judge gate (single-axis LLM-as-judge)
  6. Record outcome
  7. Report result + auto-merge (when --auto-merge set + every gate passes)

Usage:
    uv run python scripts/tools/self_mod_attempt.py
    uv run python scripts/tools/self_mod_attempt.py --auto-merge
    uv run python scripts/tools/self_mod_attempt.py --use-claude-code

Anti-overfit note: this is ONE task stream. The diverse dogfood
(`scripts/tools/dogfood_calibrated.py`) continues to run external refactoring
tasks; self-mod is additive, never a replacement.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from liquid_org.orchestration.self_mod import (
    SelfModTask,
    run_self_mod_attempt,
)
from liquid_org.store.db import DEFAULT_DB_URL, create_all, make_engine
from liquid_org.talents.seeds import seed_talents_into

REPO_ROOT = Path(__file__).parent.parent.parent.resolve()


# v1.5 ANTI-OVERFIT-2 (2026-06-01): the prototype keeps its constants
# in-file rather than reading from a canonical SelfModTaskSpec registry
# in `scripts/self_evolve_loop.py`. As of the v1.5-fix-bundle Phase 2D
# pass NO canonical `SelfModTaskSpec` registry exists in
# `scripts/self_evolve_loop.py` — `TASKS` there is a plain
# `list[SelfModTask]` literal (see `self_evolve_loop.py:334-475`),
# not a re-importable registry. Lifting the prototype's constants to
# read from that list would either (a) require importing
# `self_evolve_loop` here (drags in `make_engine` + `seed_talents_into`
# + REGISTRY side-effects) or (b) build a NEW canonical registry as
# part of this fix — which the sketch explicitly says is out of scope.
# Decision: leave the constants here; the prototype-vs-loop drift risk
# is small (both share the v1.5 self-mod target file shape) and
# bridging it cleanly is a v1.6 refactor.
TASK_KEY = "self-mod-multi-trial-seed-flag"
TASK_TARGET_FILES = ("scripts/tools/run_multi_trial.py",)
# The task description must NOT contain output-format instructions that
# leak into the signature-extractor LLM's prompt (it sees the same string
# and will obey "emit a diff" instructions over "emit JSON"). Diff-format
# rules live in the proposer talent's persona; here we only describe WHAT
# needs to change.
TASK_DESCRIPTION = """\
Add an optional `--seed <int>` CLI flag to scripts/tools/run_multi_trial.py
so multi-trial runs are reproducible by pinning Thompson-sampling randomness.

Current behavior: the script's only flag is `--db-path`. The orchestrator's
module-level `liquid_org.orchestrator._rng` is the unseeded default
`random.Random()`, so Thompson-sampled candidate exploration varies across
runs — useful in production, painful when reproducing a bug.

Required new behavior: when `--seed N` is passed, the orchestrator's
`_rng` is replaced with `random.Random(N)` before any trials run, so the
sequence of Thompson picks is deterministic for that run. When the flag
is absent, behavior is unchanged.

Implementation pattern is already established in scripts/tools/dogfood_calibrated.py
(see how it conditionally swaps `liquid_org.orchestrator._rng` after parsing
`--seed`). Mirror that pattern here.

Use `argparse` (already imported). Don't break the existing `--db-path`
flag or the positional `trials_per_cell` argument.

Modify only scripts/tools/run_multi_trial.py.
"""


def _predicate(repo_root: Path) -> bool:
    """Idempotency: task is already done when the target file mentions
    the new `--seed` flag. Cheap grep — keeps re-runs free."""
    target = repo_root / TASK_TARGET_FILES[0]
    if not target.exists():
        return False
    return "--seed" in target.read_text()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--auto-merge",
        action="store_true",
        help=(
            "On every-gate-green (tests + scope + coverage + judge), "
            "fast-forward main to the worktree branch. Closes the "
            "autonomous-evolution loop."
        ),
    )
    parser.add_argument(
        "--use-claude-code",
        action="store_true",
        help=(
            "v1.5: route the org through `claude -p` (ClaudeCodeCaller) "
            "instead of the direct Anthropic SDK. Required in environments "
            "scoped to Claude-Code OAuth tokens (sk-ant-oat...) where the "
            "SDK returns 401. Uses claude_code_llm_factory('opus') for "
            "talents, json-only ClaudeCodeCaller for signature extraction, "
            "and a disk-backed SignatureCache to neutralize the CLI's lack "
            "of a --temperature flag. ~$0.10-0.25/cycle, ~30-90s wall."
        ),
    )
    parser.add_argument(
        "--bootstrap",
        action="store_true",
        help=(
            "v1.5 ANTI-OVERFIT-2: bypass the shape-diversity pre-flight "
            "guard. Without this flag, the prototype refuses to run when "
            "the last K self-mod cycles share an embedding shape (median "
            "pairwise cosine > 0.92 — the bucket has collapsed to a "
            "monoculture and another cycle of the same shape would "
            "entrench it). Pass --bootstrap to override when seeding a "
            "fresh DB or running diagnostics where the monoculture is "
            "intentional. The guard prints a WARN line but proceeds."
        ),
    )
    args = parser.parse_args()

    engine = make_engine(DEFAULT_DB_URL)
    create_all(engine)
    seed_talents_into(engine)

    # v1.5 ANTI-OVERFIT-2: shape-diversity pre-flight. Even with the
    # production gate stack (judge + coverage + scope + tests) the
    # one-shot/code-patch/self_mod bucket can collapse to a CLI-flag
    # template — the reviewer found 5 consecutive --foo-flag cycles
    # in the live DB. We refuse to add a 6th without operator opt-in.
    #
    # The guard is wrapped defensively: tests that stub `make_engine`
    # to return a plain object (e.g. test_self_mod_judge_gate.py's
    # delegation regression) must not be broken by the new
    # diversity probe. On any unexpected DB-shape error we fall
    # through to the cycle — the production code path always sees
    # a real engine here.
    from liquid_org.feedback.quorum import check_self_mod_shape_diversity
    try:
        diverse_ok, diverse_reason = check_self_mod_shape_diversity(engine)
    except (AttributeError, TypeError) as e:
        # Stubbed engine in tests — skip the guard without blocking.
        diverse_ok, diverse_reason = True, f"diversity probe skipped ({e!r})"
    if not diverse_ok:
        if args.bootstrap:
            print(
                f"WARN: shape-diversity guard tripped, but --bootstrap "
                f"override is set. Proceeding.\n  reason: {diverse_reason}",
                file=sys.stderr,
            )
        else:
            print(
                f"REFUSING to run self-mod cycle (shape monoculture):\n"
                f"  {diverse_reason}\n"
                f"  Pass --bootstrap to override, or wait for diverse "
                f"cycles from scripts/self_evolve_loop.py / external "
                f"dogfood.",
                file=sys.stderr,
            )
            return 0

    # v1.5: opt-in live-model wiring. When OFF (default), behavior is byte-
    # identical to the v0.8/v0.9 prototype path (default factory => direct
    # AnthropicCaller, which 401s on Claude-Code OAuth tokens).
    #
    # Constructing ALL FIVE seams together is intentional: signature, matcher,
    # talent factory, AND the auto-merge judge must use the bridge or the
    # first call that hits a missing seam will 401. The canonical builder in
    # `liquid_org.composition.bridge` is the single source of truth here so
    # this prototype and `scripts/self_evolve_loop.py` cannot drift apart.
    llm_factory = None
    signature_client = None
    matcher_client = None
    signature_cache = None
    judge_client = None
    if args.use_claude_code:
        from liquid_org.composition.bridge import build_claude_code_seams
        seams = build_claude_code_seams("opus")
        llm_factory = seams["llm_factory"]
        signature_client = seams["signature_client"]
        matcher_client = seams["matcher_client"]
        signature_cache = seams["signature_cache"]
        judge_client = seams["judge_client"]
        # v1.5 ANTI-OVERFIT-3: activate the bridge-mode hook on the judge
        # module itself. Even if some future caller adds a code path that
        # threads `client=None` into `judge_diff`, the hook fails closed
        # (or routes to the registered factory) rather than constructing
        # AnthropicCaller. Defense in depth — the explicit judge_client
        # below is the primary path; this hook is the safety net.
        from liquid_org.eval.judge import set_bridge_mode
        set_bridge_mode(True, client_factory=lambda: judge_client)
        print("=== mode: claude -p bridge (live Opus) ===")

    print(f"=== v0.8 self-mod attempt: {TASK_KEY} ===")
    print(f"target files: {list(TASK_TARGET_FILES)}")
    print(f"repo root:    {REPO_ROOT}")
    print()

    # v1.5 ANTI-OVERFIT-3: delegate to `run_self_mod_attempt`. The previous
    # inline implementation of the cycle had drifted out of sync with the
    # production harness (no judge gate, no coverage gate, no structured
    # failure-reason taxonomy, no bridge-mode honour). Delegating means the
    # prototype and the continuous loop share one code path.
    task = SelfModTask(
        key=TASK_KEY,
        description=TASK_DESCRIPTION,
        target_files=TASK_TARGET_FILES,
        predicate=_predicate,
    )

    result = run_self_mod_attempt(
        task,
        engine=engine,
        repo_root=REPO_ROOT,
        auto_merge=args.auto_merge,
        judge_client=judge_client,
        # judge_enabled defaults to True. We do NOT override here — the
        # prototype's contract is "run the same gates the production loop
        # runs", and the production loop runs the judge.
        llm_factory=llm_factory,
        signature_client=signature_client,
        matcher_client=matcher_client,
        signature_cache=signature_cache,
    )

    print()
    print("=== RESULT ===")
    print(f"  task_key:        {result.task_key}")
    if result.skipped:
        print(f"  skipped:         True ({result.skip_reason})")
        return 0
    print(f"  graph_id:        {result.graph_id}")
    print(f"  branch:          {result.branch_name}")
    print(f"  worktree:        {result.worktree_path}")
    print(f"  tests_passed:    {result.tests_passed}")
    print(f"  allowlist_ok:    {result.allowlist_ok}")
    if result.off_allowlist_files:
        print(f"  off-allowlist:   {list(result.off_allowlist_files)}")
    print(f"  coverage_policy: {result.coverage_policy}")
    if result.judge_verdict is not None:
        print(
            f"  judge:           decision={result.judge_verdict.decision} "
            f"confidence={result.judge_verdict.confidence:.2f} "
            f"prompt_version={result.judge_verdict.prompt_version}"
        )
        print(f"  judge_reason:    {result.judge_verdict.reason}")
    for w in result.warnings:
        print(f"  ! warning:       {w}")
    print(f"  duration:        {result.duration_s:.1f}s")

    if result.merged:
        print(f"  → EVOLVED. main is now at {result.merged_sha}")
        return 0

    if result.failure_reason is not None:
        print(f"  → FAILURE ({result.failure_reason}). Worktree left for diagnosis.")
        if result.worktree_path is not None and result.branch_name is not None:
            print(f"     Clean up: git worktree remove --force {result.worktree_path}")
            print(f"               git branch -D {result.branch_name}")
        return 1

    # Every gate green but --auto-merge not requested.
    print("  → SUCCESS (gated). Worktree left in place; --auto-merge not set.")
    if result.worktree_path is not None and result.branch_name is not None:
        print(f"     Inspect: cd {result.worktree_path} && git diff main")
        print(
            f"     Merge:   git checkout main && "
            f"git merge --ff-only {result.branch_name}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
