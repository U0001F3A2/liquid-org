"""Pre-filter candidate dogfood tasks by baseline pass rate.

For each task in `CANDIDATE_TASKS` (declared in
`scripts/tools/run_multi_trial.py`), run N trials with retrieval=OFF on
fresh tmp repos. Report per-task pass rate. Keep tasks where the rate
falls in the variance band [30%, 70%] per
`references/EVAL_METHODOLOGY.md` (Efficient Benchmarking of AI Agents,
arXiv:2603.23749) — tasks near 50% pass rate carry maximal Fisher
information I(p)=p(1-p); tasks at the ceiling or floor carry none.

Output: per-task summary table + `calibration_results.json` snapshot
(consumed by `scripts/tools/dogfood_calibrated.py` and
`scripts/self_evolve_loop.py`).

History: deleted in 13a57c7 (v1.4-m1 housekeeping) while its consumers
still hard-depended on its output — restored 2026-06-12.

Run:
    uv run python scripts/calibrate_tasks.py                      # N=5 (default)
    uv run python scripts/calibrate_tasks.py 3                    # cheaper N=3 pass
    uv run python scripts/calibrate_tasks.py --only=key1,key2     # extend, not replace

Cost estimate: len(CANDIDATE_TASKS) × N trials × ~30s/trial.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "tools"))

from run_multi_trial import CANDIDATE_TASKS  # noqa: E402

from liquid_org.dogfood import (  # noqa: E402
    _classify_infra_error,
    run_one_dogfood_task,
)
from liquid_org.store.db import DEFAULT_DB_URL, create_all, make_engine  # noqa: E402
from liquid_org.talents.seeds import seed_talents_into  # noqa: E402

VARIANCE_BAND_LO = 0.30
VARIANCE_BAND_HI = 0.70

# Abort the whole calibration after this many CONSECUTIVE infra-class
# crashes. The bug this guards against: a systematic infra failure (e.g.
# an expired OAuth token → 401 on every trial) would otherwise be caught
# per-trial, scored as pass_rate 0.0 / "floor", persisted, and exit 0 —
# poisoning calibration_results.json with garbage that consumers trust.
_INFRA_ABORT = 4

# Textual infra markers for transports whose failures surface as a plain
# RuntimeError (agent-sdk), which `_classify_infra_error`
# (anthropic-exception-typed) can't see.
_INFRA_TEXT = (
    "401", "403", "429", "529", "rate limit", "rate-limit", "overloaded",
    "authentication", "unauthorized", "timed out", "timeout",
    "connection error", "internal server error",
)


def _infra_class(exc: BaseException) -> str | None:
    """Infra-error tag for `exc`, or None for an application-level failure.

    First the typed anthropic classifier (covers the `api` transport),
    then a textual fallback for RuntimeError-wrapped agent-sdk infra
    errors.
    """
    tag = _classify_infra_error(exc)
    if tag is not None:
        return tag
    msg = str(exc).lower()
    if any(m in msg for m in _INFRA_TEXT):
        return "infra"
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "n_trials",
        nargs="?",
        type=int,
        default=5,
        help="trials per task with retrieval=OFF (default 5)",
    )
    parser.add_argument(
        "--only",
        default=None,
        help="comma-separated task keys; calibrate only these and merge "
        "into the existing calibration_results.json",
    )
    parser.add_argument(
        "--db-path",
        default=None,
        help="sqlite file path (default: the DEFAULT_DB_URL pool)",
    )
    args = parser.parse_args()
    n_trials = args.n_trials

    only_keys: set[str] | None = None
    if args.only:
        only_keys = {k.strip() for k in args.only.split(",") if k.strip()}

    tasks_to_calibrate = (
        [t for t in CANDIDATE_TASKS if t.key in only_keys]
        if only_keys is not None
        else CANDIDATE_TASKS
    )
    if not tasks_to_calibrate:
        print(f"ERROR: no candidate tasks match --only={only_keys}", file=sys.stderr)
        sys.exit(1)

    db_url = f"sqlite:///{args.db_path}" if args.db_path else DEFAULT_DB_URL
    engine = make_engine(db_url)
    create_all(engine)
    inserted = seed_talents_into(engine)
    if inserted:
        print(f"seeded {inserted} talents")

    llm_factory = None
    signature_client = None
    matcher_client = None
    signature_cache = None

    total_cells = len(tasks_to_calibrate) * n_trials
    print(
        f"calibrating {len(tasks_to_calibrate)} candidate tasks × {n_trials} trials "
        f"each = {total_cells} cells\n"
    )

    header = (
        f"{'task':<30} {'pass':>5} {'rate':>6} {'mean_comp':>9}  "
        f"{'band':<10}  dur"
    )
    print(header)
    print("-" * len(header))

    results: dict[str, dict] = {}
    errored: list[str] = []  # tasks whose every trial was an infra crash
    consecutive_infra = 0

    with tempfile.TemporaryDirectory(prefix="liquid-calibrate-") as tmp:
        repos_dir = Path(tmp)

        for task in tasks_to_calibrate:
            composites: list[float] = []
            applies: list[bool] = []
            infra_crashes = 0
            t0 = time.time()

            for trial in range(n_trials):
                repo = repos_dir / f"{task.key}-{trial}"
                try:
                    task.bootstrap(repo)
                    result = run_one_dogfood_task(
                        task.description,
                        repo,
                        engine=engine,
                        retrieval_enabled=False,
                        llm_factory=llm_factory,
                        signature_client=signature_client,
                        matcher_client=matcher_client,
                        signature_cache=signature_cache,
                    )
                    composites.append(
                        result.normalized.get("composite", 0)
                    )
                    applies.append(result.apply_ok and result.pytest_ok)
                    consecutive_infra = 0  # a real result clears the streak
                except Exception as e:
                    infra = _infra_class(e)
                    tag = f" [{infra}]" if infra else ""
                    print(
                        f"  [{task.key} trial {trial} crashed{tag}: "
                        f"{type(e).__name__}: {str(e)[:80]}]"
                    )
                    if infra:
                        infra_crashes += 1
                        consecutive_infra += 1
                        # Fail LOUD + nonzero on systematic infra failure,
                        # instead of silently writing a garbage "floor".
                        if consecutive_infra >= _INFRA_ABORT:
                            print(
                                f"\nABORT: {consecutive_infra} consecutive "
                                f"infra-class failures ({infra}) — the model "
                                f"backend is unreachable (expired token / "
                                f"rate cap / outage). NOT persisting "
                                f"calibration; nothing written.",
                                file=sys.stderr,
                            )
                            sys.exit(4)
                    else:
                        consecutive_infra = 0  # application bug, not infra
                    composites.append(0)
                    applies.append(False)

            dt = time.time() - t0

            # A task whose EVERY trial was an infra crash carries no signal —
            # persisting it as pass_rate 0.0 / "floor" would be the silent
            # failure. Skip it, flag it, and exit nonzero at the end.
            if infra_crashes == n_trials:
                errored.append(task.key)
                print(
                    f"{task.key:<30} {'—':>3}/{n_trials:<2} "
                    f"{'INFRA':>6}  (all trials infra-crashed; not recorded)"
                )
                continue

            pass_count = sum(applies)
            rate = pass_count / n_trials
            mean_comp = sum(composites) / n_trials if composites else 0.0

            if VARIANCE_BAND_LO <= rate <= VARIANCE_BAND_HI:
                band = "★ VARIANCE"
            elif rate > VARIANCE_BAND_HI:
                band = "  ceiling"
            else:
                band = "  floor"

            print(
                f"{task.key:<30} {pass_count:>3}/{n_trials:<2} "
                f"{rate:>5.0%} {mean_comp:>9.3f}  {band:<10}  {dt:>4.0f}s"
            )

            results[task.key] = {
                "pass_rate": rate,
                "mean_composite": mean_comp,
                "composites": composites,
                "applies": applies,
                "in_variance_band": VARIANCE_BAND_LO <= rate <= VARIANCE_BAND_HI,
                "duration_s": round(dt, 1),
                "n_trials": n_trials,
            }

    out_path = Path("calibration_results.json")
    # Merge with existing results so --only calibration extends rather than replaces.
    if out_path.exists():
        prior = json.loads(out_path.read_text())
        prior.update(results)
        results = prior
    out_path.write_text(json.dumps(results, indent=2))

    in_band = [k for k, v in results.items() if v["in_variance_band"]]
    ceiling = [k for k, v in results.items() if v["pass_rate"] > VARIANCE_BAND_HI]
    floor = [k for k, v in results.items() if v["pass_rate"] < VARIANCE_BAND_LO]

    print()
    print(f"=== summary ({len(in_band)}/{len(results)} in variance band) ===")
    print(f"variance band [{int(VARIANCE_BAND_LO*100)}-{int(VARIANCE_BAND_HI*100)}%]: "
          f"{', '.join(in_band) or '(none)'}")
    print(f"ceiling (>70%): {', '.join(ceiling) or '(none)'}")
    print(f"floor   (<30%): {', '.join(floor) or '(none)'}")
    print(f"\npersisted to {out_path}")

    # Infra-errored tasks were NOT recorded (no signal). Surface them and
    # exit nonzero so an operator / automation never reads "calibration
    # done, exit 0" when part of it silently failed on the backend.
    if errored:
        print(
            f"\nWARNING: {len(errored)} task(s) had ALL trials infra-crash and "
            f"were NOT recorded: {', '.join(errored)}\n"
            f"Re-run calibration for them once the backend is healthy "
            f"(e.g. --only={','.join(errored)}).",
            file=sys.stderr,
        )
        sys.exit(5)


if __name__ == "__main__":
    main()
