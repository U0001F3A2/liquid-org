"""Run the full ON/OFF dogfood on calibrated variance-band tasks.

Reads `calibration_results.json` produced by `calibrate_tasks.py`, filters
`CANDIDATE_TASKS` to those flagged `in_variance_band=True`, and runs the
standard multi-trial harness on the filtered set. Same output format as
`run_multi_trial.py` so the tables are directly comparable.

If no tasks land in the variance band, exits with a clear error rather
than running a useless dogfood.

Run:
    uv run python scripts/tools/dogfood_calibrated.py        # N=5 trials/cell
    uv run python scripts/tools/dogfood_calibrated.py 3      # cheaper N=3
"""

from __future__ import annotations

import argparse
import random
import json
import re
import time
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from run_multi_trial import CANDIDATE_TASKS  # noqa: E402

from liquid_org.dogfood import (  # noqa: E402
    cell_summary,
    run_multi_trial,
    trial_records_to_table,
)
from liquid_org.store.db import DEFAULT_DB_URL, create_all, make_engine  # noqa: E402
from liquid_org.talents.seeds import seed_talents_into  # noqa: E402


def main() -> None:
    def get_version() -> str:
        """Return liquid_org version from __version__ attr or pyproject.toml."""
        try:
            import liquid_org
            if hasattr(liquid_org, '__version__'):
                return liquid_org.__version__
        except (ImportError, AttributeError):
            pass

        # Fallback: parse pyproject.toml
        pyproject_path = Path(__file__).parent.parent.parent / "pyproject.toml"
        if pyproject_path.exists():
            content = pyproject_path.read_text()
            match = re.search(r'version\s*=\s*["\']([^"\']+)["\']', content)
            if match:
                return match.group(1)

        return "unknown"

    start_time = time.monotonic()
    parser = argparse.ArgumentParser(
        description="Run the full ON/OFF dogfood on calibrated variance-band tasks."
    )
    parser.add_argument(
        "n_trials",
        type=int,
        default=5,
        nargs="?",
        help="number of trials per cell (default: 5)",
    )
    parser.add_argument(
        "--db-path",
        type=str,
        help="path to sqlite database file (default: uses DEFAULT_DB_URL)",
    )
    parser.add_argument(
        "--only",
        type=str,
        help="run only the task with this key",
    )
    parser.add_argument(
        "--list-tasks",
        action="store_true",
        help="print filtered task keys (one per line) and exit without running trials",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="suppress per-trial table output",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help=(
            "master seed for schedule/OFF baseline and Thompson sampling "
            "(default: 0, yielding a reproducible run)"
        ),
    )
    parser.add_argument(
        "--warmup-corpus-id",
        required=False,
        help=(
            "explicit corpus ID whose finite-scored warmup graphs form the "
            "frozen retrieval allowlist (required when running trials)"
        ),
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {get_version()}",
    )
    parser.add_argument(
        "--repos-dir",
        type=str,
        default=None,
        help=(
            "directory to use for per-trial repos instead of a temp dir; "
            "created if missing and NOT auto-deleted, so failed trials can "
            "be inspected (default: a fresh TemporaryDirectory that is "
            "removed on exit)"
        ),
    )
    parser.add_argument(
        "--no-significance",
        action="store_true",
        help="skip the significance block (Wilcoxon / bootstrap CI / MDE)",
    )
    args = parser.parse_args()
    n_trials = args.n_trials

    cal_path = Path("calibration_results.json")
    if not cal_path.exists():
        print(
            "ERROR: calibration_results.json not found. Run "
            "`uv run python scripts/calibrate_tasks.py` first.",
            file=sys.stderr,
        )
        sys.exit(2)

    calibration = json.loads(cal_path.read_text())
    in_band_keys = [k for k, v in calibration.items() if v.get("in_variance_band")]

    if not in_band_keys:
        print(
            "ERROR: zero tasks in the variance band [30-70%] — cannot measure "
            "retrieval lift on a bimodal task set. Either:\n"
            "  (a) design more aggressively-varied candidate tasks in "
            "run_multi_trial.py::CANDIDATE_TASKS and re-calibrate, or\n"
            "  (b) widen the variance band in calibrate_tasks.py and accept "
            "noisier measurements.",
            file=sys.stderr,
        )
        sys.exit(3)

    tasks = [t for t in CANDIDATE_TASKS if t.key in in_band_keys]

    if args.only:
        matching_tasks = [t for t in tasks if t.key == args.only]
        if not matching_tasks:
            available_keys = [t.key for t in tasks]
            print(
                f"ERROR: no task with key '{args.only}'. Available keys:\n"
                + "\n".join(f"  - {k}" for k in available_keys),
                file=sys.stderr,
            )
            sys.exit(2)
        tasks = matching_tasks

    if args.list_tasks:
        for task in tasks:
            print(task.key)
        sys.exit(0)
    if not args.warmup_corpus_id:
        parser.error("--warmup-corpus-id is required when running trials")

    print(
        f"calibrated dogfood: {len(tasks)} tasks × 2 modes × {n_trials} trials "
        f"= {len(tasks) * 2 * n_trials} cells"
    )
    for t in tasks:
        baseline = calibration[t.key]["pass_rate"]
        print(f"  - {t.key:<30} baseline {baseline:>5.0%}")
    print()

    db_url = f"sqlite:///{args.db_path}" if args.db_path else DEFAULT_DB_URL
    engine = make_engine(db_url)
    create_all(engine)
    if args.seed is not None:
        import liquid_org.orchestrator as orch
        orch._rng = random.Random(args.seed)

    inserted = seed_talents_into(engine)
    if inserted:
        print(f"seeded {inserted} talents\n")

    # Default path: the bridge seams are None and run_multi_trial threads
    # them as such, byte-identical to the v0.9.2 harness.
    llm_factory = None
    signature_client = None
    matcher_client = None
    signature_cache = None
    judge_client = None

    def _run(repos_dir: Path):
        return run_multi_trial(
            tasks,
            engine=engine,
            repos_dir=repos_dir,
            trials_per_cell=n_trials,
            llm_factory=llm_factory,
            signature_client=signature_client,
            matcher_client=matcher_client,
            signature_cache=signature_cache,
            judge_client=judge_client,
            progress=print,
            master_seed=args.seed if args.seed is not None else 0,
            warmup_corpus_id=args.warmup_corpus_id,
        )

    if args.repos_dir:
        repos_dir = Path(args.repos_dir)
        repos_dir.mkdir(parents=True, exist_ok=True)
        print(f"=== repos dir: {repos_dir} (persisted, not auto-deleted) ===")
        records = _run(repos_dir)
    else:
        with tempfile.TemporaryDirectory(prefix="liquid-calibrated-") as tmp:
            records = _run(Path(tmp))

    if not args.quiet:
        print(trial_records_to_table(records))
    print()

    summary = cell_summary(records)
    print("=== cell summary (mean ± stddev raw composite) ===")
    for task_key, modes in summary.items():
        on = modes.get("on", {})
        off = modes.get("off", {})

        def _fmt(d):
            if not d:
                return "  -    ±  -    apply= -  "
            return (
                f"{d.get('mean_raw_composite', 0.0):>5.2f} ± "
                f"{d.get('stddev_raw_composite', 0.0):>4.2f}  "
                f"apply={d.get('apply_rate', 0.0):>4}"
            )

        print(f"{task_key:<30}  ON  {_fmt(on)}  |  OFF {_fmt(off)}")
    print()

    print("=== retrieval lift (ON − OFF mean composite) ===")
    lifts: list[float] = []
    for task_key, modes in summary.items():
        on_mean = modes.get("on", {}).get("mean_raw_composite", 0.0)
        off_mean = modes.get("off", {}).get("mean_raw_composite", 0.0)
        delta = on_mean - off_mean
        lifts.append(delta)
        arrow = "↑" if delta > 0.01 else ("↓" if delta < -0.01 else "·")
        print(f"  {task_key:<30}  {arrow} {delta:+.3f}")

    # COST-AXIS (2026-06-12 sweep): "same quality, fewer tokens" is the
    # cheapest measurable retrieval win (SCALE, arXiv:2601.11147) — a
    # negative delta here with a null quality lift above is still a
    # real, reportable result. DIAGNOSTIC only; selection never reads
    # cost.
    print("\n=== cost (ON − OFF mean LLM tokens per trial) ===")
    for task_key, modes in summary.items():
        on_tok = modes.get("on", {}).get("mean_llm_total_tokens")
        off_tok = modes.get("off", {}).get("mean_llm_total_tokens")
        if on_tok is None or off_tok is None:
            print(f"  {task_key:<30}  · (no signal)")
            continue
        tok_delta = on_tok - off_tok
        arrow = "↓" if tok_delta < 0 else ("↑" if tok_delta > 0 else "·")
        print(
            f"  {task_key:<30}  {arrow} {tok_delta:+9.0f} tok  "
            f"(ON {on_tok:.0f} vs OFF {off_tok:.0f})"
        )

    if lifts:
        avg = sum(lifts) / len(lifts)
        positive = sum(1 for x in lifts if x > 0.01)
        negative = sum(1 for x in lifts if x < -0.01)
        print(f"\n  aggregate mean lift: {avg:+.3f}  "
              f"(positive: {positive}/{len(lifts)}, negative: {negative}/{len(lifts)})")

        if not args.no_significance:
            # v0.9.2 (Statistical reviewer P0 #1): significance test +
            # bootstrap CI + min_detectable_effect so the operator can
            # distinguish "no lift" from "no power to detect lift."
            # Pre-v0.9.2 the report stopped at the bullet-count line above.
            from liquid_org.feedback.significance import (
                bootstrap_ci,
                min_detectable_effect,
                paired_wilcoxon,
            )
            # Wilcoxon needs the paired ON/OFF score lists, not per-task
            # deltas. Reconstruct them from the cell summary.
            on_scores: list[float] = []
            off_scores: list[float] = []
            for _task_key, modes in summary.items():
                on_mean = modes.get("on", {}).get("mean_raw_composite")
                off_mean = modes.get("off", {}).get("mean_raw_composite")
                if on_mean is None or off_mean is None:
                    continue
                on_scores.append(on_mean)
                off_scores.append(off_mean)
            if len(on_scores) >= 2:
                try:
                    wx = paired_wilcoxon(on_scores, off_scores)
                    ci = bootstrap_ci(lifts, alpha=0.10, seed=42)
                    mde = min_detectable_effect(
                        n=len(on_scores), alpha=0.10, power=0.80,
                        sigma=(
                            # Empirical stddev of the paired diffs as a
                            # plausible sigma estimate. If lifts list is
                            # tiny / identical, use a default 0.15.
                            (
                                sum((x - avg) ** 2 for x in lifts)
                                / max(len(lifts) - 1, 1)
                            ) ** 0.5
                            if len(lifts) >= 2 else 0.15
                        ),
                    )
                    print(
                        f"\n  significance (v0.9.2):\n"
                        f"    paired Wilcoxon: W={wx.statistic}, "
                        f"p={wx.p_value:.3f}, n_effective={wx.n_effective}\n"
                        f"    90%% bootstrap CI on mean lift: "
                        f"[{ci.low:+.3f}, {ci.high:+.3f}] "
                        f"(point: {ci.point_estimate:+.3f})\n"
                        f"    min detectable effect at N={len(on_scores)}, "
                        f"alpha=0.10, power=0.80: {mde:.3f}\n"
                        f"    (interpretation: if |observed lift| < MDE, "
                        f"'null' means 'no power' not 'no effect.')"
                    )
                except (ValueError, ZeroDivisionError) as exc:
                    print(
                        f"\n  (significance test skipped: {exc})"
                    )

    elapsed = time.monotonic() - start_time
    print(f"\ntotal wall-clock: {elapsed:.1f}s")

    print(f"\npersisted to {db_url}")


if __name__ == "__main__":
    main()
