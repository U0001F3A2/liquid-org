"""v0.9 M5-C — CLI wrapper for real-repo bug-fix dogfood.

Reads `REGISTRY` from `liquid_org.real_repo.registry`, dispatches
trials via `run_one_real_repo_trial` (M5-B), and prints a per-trial
+ per-spec summary.

Run:
    uv run python scripts/real_repo_dogfood.py                  # one trial per spec
    uv run python scripts/real_repo_dogfood.py --task <key>     # only that spec
    uv run python scripts/real_repo_dogfood.py --max-trials 3   # repeat each spec 3x
    uv run python scripts/real_repo_dogfood.py --judge          # enable diagnostic judge
    uv run python scripts/real_repo_dogfood.py --list-tasks     # dump REGISTRY keys + exit

v0.9 M6.1 — exit-code contract (per Adv M6 #5 finding #3):
    0  success (all trials ran, regardless of pass/fail of the
       individual trials)
    2  --task <key> matched no REGISTRY entry
    3  REGISTRY is empty and the CLI was invoked in dispatch mode
       (without --list-tasks)
    4  circuit-breaker tripped — N consecutive infrastructure
       errors aborted the run; partial summary printed before the
       loud "CIRCUIT BREAKER" line
This contract is part of the v0.9 ABI. Future v1.0 monitoring /
canary harnesses MUST branch on these codes; adding new codes is
a behavior-change requiring a versioned migration note.
"""

from __future__ import annotations

import argparse
import sys
import time
from collections import Counter
from pathlib import Path

# Allow running as `python scripts/real_repo_dogfood.py` from repo root.
sys.path.insert(0, str(Path(__file__).parent))

from liquid_org.runtime.safety import (  # noqa: E402
    BudgetExceededError,
    check_budget,
    global_tracker,
)
from liquid_org.feedback.runs import (  # noqa: E402
    abort_run,
    complete_run,
    start_run,
)
from liquid_org.real_repo import REGISTRY  # noqa: E402
from liquid_org.real_repo.trial_runner import (  # noqa: E402
    ConsecutiveInfraFailureError,
    RealRepoTrialResult,
    classify_real_repo_infra_error,
    prior_per_category_pass_rate,
    run_one_real_repo_trial,
)
from liquid_org.runtime.safety import (  # noqa: E402
    run_with_watchdog,
)
from liquid_org.real_repo.spec import RepoSpec  # noqa: E402
from liquid_org.store.db import (  # noqa: E402
    DEFAULT_DB_URL,
    create_all,
    make_engine,
)
from liquid_org.talents.seeds import seed_talents_into  # noqa: E402


def _select_specs(
    registry: tuple[RepoSpec, ...], only: str | None
) -> list[RepoSpec]:
    """Filter the registry by --task. None → all specs. Unknown
    --task → exit with the available keys for ergonomics (matches
    the dogfood_calibrated.py UX)."""
    if only is None:
        return list(registry)
    matching = [s for s in registry if s.key == only]
    if not matching:
        available = ", ".join(sorted(s.key for s in registry)) or "(none)"
        print(
            f"ERROR: no spec with key {only!r}. Available: {available}",
            file=sys.stderr,
        )
        sys.exit(2)
    return matching


def _format_result_row(result: RealRepoTrialResult) -> str:
    """One-line per-trial summary. Same shape as
    `trial_records_to_table` but bug-fix-axes-aware. Width chosen
    so a typical 5-spec REGISTRY fits in 80 columns."""
    def _fmt_axis(v: float | None) -> str:
        if v is None:
            return "  -  "
        return f"{v:>5.2f}"

    cat = (result.bug_category or "?")[:14]
    apply = "ok" if result.apply_ok else "FAIL"
    return (
        f"  {result.spec_key:<20}  cat={cat:<14}  apply={apply:<4}  "
        f"repro={_fmt_axis(result.repro_red_to_green)}  "
        f"regression={_fmt_axis(result.regression_subset_green)}"
    )


def _print_summary(
    results: list[RealRepoTrialResult],
    *,
    engine=None,
) -> None:
    """Per-spec and per-category aggregate pass rates. The
    per-category breakdown is what the v0.9 design doc's
    'per-task-class lift reporting' requirement implies — without it
    a 'matcher specializes on one easy category' regression would
    hide in aggregate stats.

    v0.9 M5.2 (Adv M5 #4 finding #2): when `engine` is provided,
    compare per-category pass rate against the prior 100-row window
    via `prior_per_category_pass_rate` and surface the delta. Drift
    toward/away from per-category parity is the matcher-overfitting
    signal the design doc motivated."""
    if not results:
        return

    print("\n=== per-spec ===")
    by_spec: dict[str, list[bool]] = {}
    for r in results:
        by_spec.setdefault(r.spec_key, []).append(r.pytest_ok)
    for key, passes in sorted(by_spec.items()):
        n_pass = sum(passes)
        n_total = len(passes)
        print(f"  {key:<20}  {n_pass}/{n_total}")

    print("\n=== per-category ===")
    by_cat: dict[str | None, list[bool]] = {}
    for r in results:
        by_cat.setdefault(r.bug_category, []).append(r.pytest_ok)

    priors: dict[str | None, tuple[int, int]] = {}
    if engine is not None:
        try:
            priors = prior_per_category_pass_rate(engine, lookback_n=100)
        except Exception as exc:
            print(f"  (prior lookup failed: {exc}; skipping drift column)")

    for cat, passes in sorted(by_cat.items(), key=lambda x: (x[0] or "?")):
        n_pass = sum(passes)
        n_total = len(passes)
        label = cat or "(unset)"
        current_rate = n_pass / n_total if n_total else 0.0
        if cat in priors:
            prior_pass, prior_total = priors[cat]
            prior_rate = (
                prior_pass / prior_total if prior_total else 0.0
            )
            delta = current_rate - prior_rate
            arrow = (
                "↑" if delta > 0.05 else ("↓" if delta < -0.05 else "·")
            )
            drift_col = (
                f"  prior {prior_pass}/{prior_total} ({prior_rate:.0%})  "
                f"{arrow} {delta:+.0%}"
            )
        else:
            drift_col = "  (no prior baseline)"
        print(
            f"  {label:<20}  {n_pass}/{n_total} ({current_rate:.0%}){drift_col}"
        )

    print(
        f"\n=== aggregate ===  "
        f"{sum(r.pytest_ok for r in results)}/{len(results)} pytest_ok"
    )
    apply_rate = Counter(r.apply_ok for r in results)
    print(
        f"  apply_ok: {apply_rate[True]}/{len(results)}  "
        f"(failures distributed across "
        f"{sum(1 for r in results if not r.apply_ok)} trial(s))"
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Run real-repo bug-fix trials against REGISTRY. "
            "Each trial bootstraps the repo, composes an org against "
            "the bug brief, applies the proposer's diff in a worktree, "
            "and grades repro_red_to_green + regression_subset_green."
        )
    )
    parser.add_argument(
        "--task",
        type=str,
        help="run only the spec with this key (default: all REGISTRY entries)",
    )
    parser.add_argument(
        "--max-trials",
        type=int,
        default=1,
        help="trials per selected spec (default: 1)",
    )
    parser.add_argument(
        "--db-path",
        type=str,
        help="sqlite path (default: uses DEFAULT_DB_URL)",
    )
    parser.add_argument(
        "--cache-dir",
        type=str,
        help="bootstrap cache root (default: .claude/real_repo_cache/)",
    )
    parser.add_argument(
        "--judge",
        action="store_true",
        help="enable diagnostic LLM-as-judge (off by default; bug-fix path "
             "uses repro_red_to_green as the authoritative pass signal)",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="suppress per-trial table",
    )
    parser.add_argument(
        "--list-tasks",
        action="store_true",
        help="print REGISTRY spec keys (one per line) and exit",
    )
    parser.add_argument(
        "--max-consecutive-infra-errors",
        type=int,
        default=3,
        help="v0.9 M6 circuit-breaker: abort the dogfood after N consecutive "
        "same-class infrastructure errors (bootstrap clone fail, anthropic "
        "5xx, etc.) in a row. Default 3 — a single transient 429 still gets "
        "a retry, but a systematic outage (expired token, network down) "
        "halts the run before it wastes wall-clock on aggregate-zero "
        "composites. Set to a large number to disable.",
    )
    parser.add_argument(
        "--max-consecutive-per-spec",
        type=int,
        default=2,
        help="v0.9 M6.2 per-spec scoping (Adv M6 #4 finding #5): abandon "
        "a spec after N consecutive trial failures on THAT spec and advance "
        "to the next. Without per-spec scoping a single broken spec (e.g. "
        "rebased-away commit_sha) trips the global circuit-breaker before "
        "the OTHER specs in REGISTRY get a chance to run. Default 2.",
    )
    parser.add_argument(
        "--rolling-window-size",
        type=int,
        default=10,
        help="v0.9 M6.2 rolling-window breaker (Adv M6 #1 finding #1): "
        "additionally to the consecutive-streak breaker, halt when more "
        "than --rolling-window-threshold of the last N trials hit infra. "
        "Catches flaky-not-streak patterns (2-fail-1-pass-3-fail loops) "
        "that defeat a strict consecutive counter. Default window = 10.",
    )
    parser.add_argument(
        "--rolling-window-threshold",
        type=float,
        default=0.5,
        help="v0.9 M6.2: fraction of the rolling window that must be infra "
        "to fire the rolling-window breaker. Default 0.5 (>50%% infra in "
        "the last N trials). Requires the window to be at least half-full "
        "before firing, so the first few trials don't trip it.",
    )
    parser.add_argument(
        "--watchdog-timeout-s",
        type=int,
        default=40 * 60,  # 40 minutes per real-repo trial
        help="v0.9.2 (Reliability reviewer P0 #2): outer wall-clock cap "
        "per trial. A hung anthropic call or `git apply --3way` hang "
        "would otherwise stall the loop indefinitely with no exception "
        "(M6 breaker never fires). The watchdog raises after this many "
        "seconds and the timeout is classified as `infra_class=\"watchdog\"`. "
        "Default 40min for real-repo trials (real-repo = clone + install + "
        "real pytest suite; toy refactor uses 20min via self_evolve_loop).",
    )
    parser.add_argument(
        "--max-usd",
        type=float,
        default=None,
        help="v0.9.2 (Cost reviewer P0 #2): abort the loop when accumulated "
        "Anthropic API spend exceeds this dollar amount. Default None "
        "(no cap — preserves pre-v0.9.2 behavior). Reads the process-global "
        "`UsageTracker` after each trial. Setting --max-usd 10 on a 20-trial "
        "real-repo cycle caps overnight runaway at $10 instead of $30-80+.",
    )
    parser.add_argument(
        "--use-claude-code",
        action="store_true",
        help=(
            "v1.5 ANTI-OVERFIT-1: route the org (talents + signature + "
            "matcher + judge) through `claude -p` (ClaudeCodeCaller) "
            "instead of the direct Anthropic SDK. Required in environments "
            "scoped to Claude-Code OAuth tokens (sk-ant-oat...) where the "
            "SDK returns 401. Builds the 5-seam bridge via "
            "composition.bridge.build_claude_code_seams; each trial gets "
            "the same seam set (judge_client only used when --judge set)."
        ),
    )
    args = parser.parse_args()

    if args.list_tasks:
        for spec in REGISTRY:
            print(spec.key)
        sys.exit(0)

    if not REGISTRY:
        print(
            "ERROR: REGISTRY is empty. v0.9 M4 ships the registry "
            "infrastructure but populating it with 5+ OSS bug specs "
            "is a separate data work-item (see references/v0.9_design.md "
            "milestone 3). Add entries to "
            "`liquid_org/real_repo/registry.py::REGISTRY` and ensure "
            "`validate_registry(REGISTRY)` passes (run "
            "`pytest tests/test_real_repo_registry.py`).",
            file=sys.stderr,
        )
        sys.exit(3)

    specs = _select_specs(REGISTRY, args.task)
    cache_dir = Path(args.cache_dir) if args.cache_dir else None
    db_url = (
        f"sqlite:///{args.db_path}" if args.db_path else DEFAULT_DB_URL
    )

    engine = make_engine(db_url)
    create_all(engine)
    seeded = seed_talents_into(engine)
    if seeded:
        print(f"seeded {seeded} talents", flush=True)

    total = len(specs) * args.max_trials
    print(
        f"real-repo dogfood: {len(specs)} spec(s) × {args.max_trials} "
        f"trial(s) = {total} total\n",
        flush=True,
    )

    # v0.9 M6.2: start a run record so the recorder + quorum + drift
    # detection can distinguish completed runs from breaker-aborted
    # ones (Adv M6 #3 #1). The run_id passes through to every trial
    # via run_one_real_repo_trial's extra_metadata, landing in
    # raw_outcome.run_id for downstream analytics.
    run_id = start_run(engine, source_script="real_repo_dogfood")
    print(f"run_id: {run_id}", flush=True)
    if args.max_usd is not None:
        print(
            f"budget cap: ${args.max_usd:.2f} (v0.9.2 --max-usd)",
            flush=True,
        )
    # Reset the usage tracker so each CLI invocation reports its own
    # spend (cross-invocation totals don't make sense — the operator
    # cares about THIS run).
    global_tracker().reset()

    # v1.5 ANTI-OVERFIT-1: opt-in live-model bridge. Default path
    # (no --use-claude-code) is byte-identical to the v0.9.2 harness;
    # the bridge seams are None and run_one_real_repo_trial defaults to
    # the direct-SDK path (which 401s on Claude-Code OAuth tokens).
    # With --use-claude-code, every trial threads ClaudeCodeCaller
    # through composition + (optionally) judge_diff.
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
        print("=== mode: claude -p bridge (live Opus) ===", flush=True)

    start = time.monotonic()
    results: list[RealRepoTrialResult] = []
    trials_attempted = 0

    # v0.9 M6 + M6.1 + M6.2 breaker state:
    #   - `same_class_consecutive` (M6.1): N same-class infra failures
    #     in a row across the whole run → systematic outage signal
    #   - `per_spec_consecutive` (M6.2 Adv M6 #4 #5): per-spec
    #     consecutive count. When this hits max_consecutive_per_spec,
    #     ABANDON the spec and advance — don't kill the whole run on
    #     one broken spec
    #   - `rolling_window` (M6.2 Adv M6 #1 #1): deque of last N
    #     outcomes (True=infra, False=success/non-infra). Fires when
    #     the infra rate exceeds the threshold — catches flaky-not-
    #     streak patterns
    same_class_consecutive = 0
    last_same_class: str | None = None
    last_infra_message: str = ""
    per_spec_consecutive: dict[str, int] = {}
    abandoned_specs: set[str] = set()
    from collections import deque
    rolling_window: deque[bool] = deque(maxlen=args.rolling_window_size)

    def _check_rolling_window(spec_key: str, infra_class: str) -> None:
        """Raise ConsecutiveInfraFailureError if rolling-window threshold
        breached. Requires at least half the window filled so the
        first few trials don't trip the breaker on a tiny sample."""
        if len(rolling_window) < max(args.rolling_window_size // 2, 3):
            return
        infra_count = sum(rolling_window)
        infra_rate = infra_count / len(rolling_window)
        if infra_rate >= args.rolling_window_threshold:
            raise ConsecutiveInfraFailureError(
                error_class=f"rolling-window:{infra_class}",
                count=infra_count,
                last_message=(
                    f"{infra_count}/{len(rolling_window)} "
                    f"({infra_rate:.0%}) of last "
                    f"{args.rolling_window_size} trials were infra; "
                    f"threshold={args.rolling_window_threshold:.0%}. "
                    f"Last error: {last_infra_message}"
                ),
            )

    try:
        for spec in specs:
            if spec.key in abandoned_specs:
                continue
            for trial_idx in range(args.max_trials):
                t0 = time.monotonic()
                # v0.9.2 budget check BEFORE dispatching the next
                # trial — abort cleanly if we already crossed the cap
                # on a previous trial's API spend. The trial just
                # completed may have pushed us over; better to abort
                # here than start one more.
                try:
                    check_budget(args.max_usd)
                except BudgetExceededError as exc:
                    # Surface as the same circuit-breaker pathway so
                    # the runs heartbeat + summary print happen.
                    raise ConsecutiveInfraFailureError(
                        error_class="budget",
                        count=1,
                        last_message=str(exc),
                    ) from exc
                try:
                    # v0.9.2 (Reliability P0 #2): outer wall-clock
                    # watchdog so a hung anthropic call / git apply
                    # can't stall the loop indefinitely.
                    result = run_with_watchdog(
                        run_one_real_repo_trial,
                        spec,
                        timeout_s=args.watchdog_timeout_s,
                        fn_name="run_one_real_repo_trial",
                        engine=engine,
                        cache_dir=cache_dir,
                        llm_factory=llm_factory,
                        signature_client=signature_client,
                        matcher_client=matcher_client,
                        signature_cache=signature_cache,
                        judge_client=judge_client,
                        judge_enabled=args.judge,
                        run_id=run_id,
                    )
                except (KeyboardInterrupt, SystemExit):
                    raise
                except Exception as exc:
                    trials_attempted += 1
                    infra_class = classify_real_repo_infra_error(exc)
                    rolling_window.append(infra_class is not None)
                    if infra_class is not None:
                        # M6.1 same-class consecutive (across the run)
                        if infra_class == last_same_class:
                            same_class_consecutive += 1
                        else:
                            same_class_consecutive = 1
                            last_same_class = infra_class
                        # M6.2 per-spec consecutive
                        per_spec_consecutive[spec.key] = (
                            per_spec_consecutive.get(spec.key, 0) + 1
                        )
                        last_infra_message = (
                            f"{type(exc).__name__}: {exc}"
                        )
                        print(
                            f"  {spec.key:<20}  trial {trial_idx}: "
                            f"INFRA ERROR [{infra_class}] "
                            f"({type(exc).__name__}: {exc})  "
                            f"[same-class {same_class_consecutive}/"
                            f"{args.max_consecutive_infra_errors}, "
                            f"per-spec {per_spec_consecutive[spec.key]}/"
                            f"{args.max_consecutive_per_spec}]",
                            file=sys.stderr,
                            flush=True,
                        )
                        # M6.2 per-spec abandonment (NOT a global abort)
                        if per_spec_consecutive[spec.key] >= args.max_consecutive_per_spec:
                            abandoned_specs.add(spec.key)
                            print(
                                f"  ABANDONING spec {spec.key!r} after "
                                f"{per_spec_consecutive[spec.key]} "
                                f"consecutive infra failures — advancing "
                                f"to next spec (other specs may still "
                                f"succeed; this is per-spec scoping, "
                                f"not a global abort).",
                                file=sys.stderr,
                                flush=True,
                            )
                            break  # exit inner loop, advance to next spec
                        # M6.1 same-class breaker (across the run)
                        if same_class_consecutive >= args.max_consecutive_infra_errors:
                            raise ConsecutiveInfraFailureError(
                                error_class=infra_class,
                                count=same_class_consecutive,
                                last_message=last_infra_message,
                            )
                        # M6.2 rolling-window breaker
                        _check_rolling_window(spec.key, infra_class)
                    else:
                        # Non-infra — reset same-class + per-spec
                        # (different problem class). Keep rolling
                        # window updated (above) so a non-infra
                        # streak doesn't artificially "look healthy."
                        same_class_consecutive = 0
                        last_same_class = None
                        per_spec_consecutive[spec.key] = 0
                        print(
                            f"  {spec.key:<20}  trial {trial_idx}: "
                            f"NON-INFRA FAILURE ({type(exc).__name__}: "
                            f"{exc})",
                            file=sys.stderr,
                            flush=True,
                        )
                    continue
                # Success path
                trials_attempted += 1
                results.append(result)
                rolling_window.append(False)
                same_class_consecutive = 0
                last_same_class = None
                per_spec_consecutive[spec.key] = 0
                elapsed = time.monotonic() - t0
                if not args.quiet:
                    print(
                        f"{_format_result_row(result)}  ({elapsed:.1f}s)",
                        flush=True,
                    )
    except ConsecutiveInfraFailureError as exc:
        # v0.9 M6.2 (Adv M6 #3 finding #3): write a heartbeat row to
        # the runs table even on breaker abort, so the AND-quorum can
        # tell "you tried within the window" apart from "no rows
        # yet" — without this, a breaker-aborted run silently keeps
        # the self_evolve loop halted for 72h.
        abort_run(
            engine, run_id,
            abort_reason=str(exc),
            abort_class=exc.error_class,
            trials_attempted=trials_attempted,
            trials_succeeded=len(results),
        )
        _print_summary(results, engine=engine)
        print(
            f"\nCIRCUIT BREAKER: {exc}\n"
            f"  partial results: {len(results)} trial(s) succeeded "
            f"out of {trials_attempted} attempted. "
            f"abandoned specs: {sorted(abandoned_specs)!r}\n"
            f"  run_id: {run_id} (status: aborted)",
            file=sys.stderr,
        )
        sys.exit(4)

    # v0.9 M6.2: mark the run completed. Drift-detection prior pool
    # will INCLUDE this run's rows; quorum heartbeat sees the
    # successful ended_at.
    complete_run(
        engine, run_id,
        trials_attempted=trials_attempted,
        trials_succeeded=len(results),
    )

    _print_summary(results, engine=engine)
    print(
        f"\ntotal wall-clock: {time.monotonic() - start:.1f}s"
    )
    # v0.9.2: end-of-run cost summary (lets the operator size
    # --max-usd for the next run rationally).
    print(global_tracker().summary())
    if abandoned_specs:
        print(
            f"abandoned specs (per-spec scoping): "
            f"{sorted(abandoned_specs)!r}"
        )
    print(f"run_id: {run_id} (status: completed)")
    print(f"persisted to {db_url}")


if __name__ == "__main__":
    main()
