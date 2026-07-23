"""v0.8-coverage-axis settling experiment.

Replays historical graphs with the new coverage-of-changed-lines axis to
answer: of the graphs that scored `composite==1.0` under the v0.1
formula, what fraction would the new `< 0.5` auto-merge gate REFUSE?

The number this script reports is the value-of-shipping number. A high
fraction blocked means many `composite==1.0` outcomes were dead-code
refactors and the gate would prevent meaningless merges. A low fraction
means the existing axes already filter most dead code.

How it works:
  1. Walk `liquid_artifacts/g-*/` for outcomes with composite==1.0.
  2. For each, recover the (task description, patch.diff) pair from
     `signature.json` + `patch.diff`.
  3. Match the description against the known task fixtures in
     `scripts/tools/run_multi_trial.py::TASKS` (and CANDIDATE_TASKS, both
     loaded from the module). When a match is found, bootstrap a fresh
     tmp repo via the task's `bootstrap=` callable, apply the patch,
     run pytest under coverage, compute `coverage_changed_lines`.
  4. Report the histogram + the gate-block fraction.

Self-mod graphs are harder to replay (the post-apply state is the
liquid-org repo itself at a particular commit, plus the patch) and are
SKIPPED in this experiment — the script reports their count separately
so the headline number is interpretable. A v0.8.1 follow-up could add
self-mod replay by checking out the parent commit + applying the patch
+ running the tests/ suite under coverage.

Run from the repo root:
  python scripts/tools/v08_coverage_settling.py
"""

from __future__ import annotations

import importlib
import importlib.util
import json
import shutil
import sys
import tempfile
from collections import Counter
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from liquid_org.eval.coverage import (  # noqa: E402
    compute_coverage_changed_lines,
    parse_added_lines,
)
from liquid_org.runtime.patch_apply import apply_diff  # noqa: E402


def _load_tasks_from_main_repo() -> list:
    """Load TASKS + CANDIDATE_TASKS from the MAIN liquid-org repo (NOT
    this worktree). The worktree's scripts/ tree may differ; the
    artifacts under liquid_artifacts/ were generated against main, so
    that's the task universe we replay against. Returns a flat list of
    DogfoodTask instances.
    """
    main_repo = Path("/path/to/liquid-org")
    tasks_path = main_repo / "scripts" / "tools" / "run_multi_trial.py"
    spec = importlib.util.spec_from_file_location("_multi_trial", tasks_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"could not load {tasks_path}")
    sys.path.insert(0, str(main_repo))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    out: list = []
    out.extend(getattr(module, "TASKS", []))
    out.extend(getattr(module, "CANDIDATE_TASKS", []))
    return out


# Embedding keyword → task key map. The signature embeddings are short
# LLM summaries (NOT the original task descriptions), so we match by
# distinctive token instead of exact-equality. Order matters: longer /
# more specific keys checked first.
_EMBEDDING_TO_TASK_KEY = [
    ("build_summary", "dict-key-ordering"),
    ("write_row", "csv-quote-handling"),
    ("validator function", "error-msg-preservation"),
    ("validation function", "error-msg-preservation"),
]


def _match_task(description: str, tasks: list):
    """Best-effort task lookup by keyword in the signature embedding."""
    if not description:
        return None
    for keyword, task_key in _EMBEDDING_TO_TASK_KEY:
        if keyword in description:
            for t in tasks:
                if t.key == task_key:
                    return t
    return None


def _composite_one_graphs(artifacts_root: Path) -> list[Path]:
    """All graph dirs whose outcome.json reports composite==1.0."""
    result: list[Path] = []
    for graph_dir in sorted(artifacts_root.glob("g-*")):
        outcome_path = graph_dir / "outcome.json"
        if not outcome_path.exists():
            continue
        try:
            blob = json.loads(outcome_path.read_text())
        except json.JSONDecodeError:
            continue
        axes = (blob.get("raw_outcome") or {}).get("axes") or {}
        composite = axes.get("composite")
        if isinstance(composite, (int, float)) and float(composite) == 1.0:
            result.append(graph_dir)
    return result


def _task_class(graph_dir: Path) -> str:
    """Extract task_class from outcome.json (defaults to 'unknown')."""
    try:
        blob = json.loads((graph_dir / "outcome.json").read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return "unknown"
    return (blob.get("raw_outcome") or {}).get("task_class") or "unknown"


def _description(graph_dir: Path) -> str | None:
    sig_path = graph_dir / "signature.json"
    if not sig_path.exists():
        return None
    try:
        sig = json.loads(sig_path.read_text())
    except json.JSONDecodeError:
        return None
    embedding = sig.get("embedding")
    return embedding if isinstance(embedding, str) else None


def _diff(graph_dir: Path) -> str | None:
    diff_path = graph_dir / "patch.diff"
    if not diff_path.exists():
        return None
    text = diff_path.read_text()
    # The patch.meta.json placeholder "# no diff extracted:" is not a real
    # diff — skip it.
    if text.startswith("# no diff"):
        return None
    return text


def _replay_one(graph_dir: Path, tasks: list) -> tuple[str, float | None]:
    """Replay a single graph. Returns (status, coverage) where status is
    one of:
      - "ok"               — coverage successfully computed
      - "no_diff"          — patch.diff missing or placeholder
      - "no_match"         — description didn't match any known task
      - "no_added_lines"   — diff has zero added executable Python lines
      - "apply_failed"     — git apply rejected the patch
      - "cov_none"         — coverage subprocess returned None (tool fail)
      - "self_mod"         — skipped (self_mod tasks need different replay)
    """
    if _task_class(graph_dir) == "self_mod":
        return ("self_mod", None)

    description = _description(graph_dir)
    if not description:
        return ("no_match", None)
    diff = _diff(graph_dir)
    if not diff:
        return ("no_diff", None)

    task = _match_task(description, tasks)
    if task is None:
        return ("no_match", None)

    # Quick filter: if the diff has zero added executable Python lines
    # there's nothing to measure (and compute_coverage_changed_lines
    # would also return None).
    added = parse_added_lines(diff)
    if not any(
        path.endswith(".py") and lines
        for path, lines in added.items()
    ):
        return ("no_added_lines", None)

    with tempfile.TemporaryDirectory() as tmp:
        repo = Path(tmp)
        try:
            task.bootstrap(repo)
        except Exception:
            return ("apply_failed", None)
        # Apply the diff; the bootstrap output is the pre-apply baseline.
        ok, _msg = apply_diff(diff, repo)
        if not ok:
            return ("apply_failed", None)
        cov = compute_coverage_changed_lines(repo, diff, timeout_s=60)
    if cov is None:
        return ("cov_none", None)
    return ("ok", cov)


def main() -> None:
    artifacts_root = (
        Path("/path/to/liquid-org/liquid_artifacts")
    )
    if not artifacts_root.exists():
        print(f"artifacts root not found: {artifacts_root}", file=sys.stderr)
        sys.exit(1)

    tasks = _load_tasks_from_main_repo()
    print(f"loaded {len(tasks)} known task fixtures from main repo")

    perfect = _composite_one_graphs(artifacts_root)
    print(f"composite==1.0 graphs: {len(perfect)}")

    statuses: Counter[str] = Counter()
    coverages: list[float] = []
    below_threshold = 0  # the "would-be blocked" count

    for i, graph_dir in enumerate(perfect):
        status, cov = _replay_one(graph_dir, tasks)
        statuses[status] += 1
        if status == "ok" and cov is not None:
            coverages.append(cov)
            if cov < 0.5:
                below_threshold += 1
        if (i + 1) % 25 == 0:
            print(f"  ... processed {i + 1}/{len(perfect)} (status: {dict(statuses)})")

    # Cleanup pycache the bootstraps may have left in temp dirs (no-op
    # since tempfile cleans; only here as documentation of intent).
    shutil.rmtree("/tmp/coverage_settling_cache", ignore_errors=True)

    print()
    print("=" * 60)
    print("v0.8 coverage-axis settling experiment results")
    print("=" * 60)
    print(f"total composite==1.0 graphs:    {len(perfect)}")
    print("per-status breakdown:")
    for status, n in statuses.most_common():
        print(f"    {status:18s} {n}")
    print()
    print(f"replayable (status == ok):      {len(coverages)}")
    if coverages:
        avg = sum(coverages) / len(coverages)
        print(f"  mean coverage_changed_lines: {avg:.3f}")
        print(f"  min:                         {min(coverages):.3f}")
        print(f"  max:                         {max(coverages):.3f}")
        # Histogram in 5 buckets.
        buckets = [0, 0, 0, 0, 0]
        for c in coverages:
            idx = min(int(c * 5), 4)
            buckets[idx] += 1
        print("  histogram (0-0.2, 0.2-0.4, ...):")
        for lo, n in zip([0.0, 0.2, 0.4, 0.6, 0.8], buckets):
            print(f"    [{lo:.1f}, {lo + 0.2:.1f}): {n}")
        print()
        print(f"gate (<0.5) WOULD-BLOCK count:  {below_threshold}")
        pct_replayable = 100 * below_threshold / len(coverages)
        print(f"  as % of replayable:           {pct_replayable:.1f}%")
        pct_total = 100 * below_threshold / len(perfect)
        print(f"  as % of all composite==1.0:   {pct_total:.1f}%")
    else:
        print("no graphs were replayable — see status breakdown above.")


if __name__ == "__main__":
    main()
