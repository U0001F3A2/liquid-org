"""v0.8 backfill experiment — does diff-shape correlate with composite?

Iterates over every `liquid_artifacts/g-*/` directory that has BOTH a
`patch.diff` and an `outcome.json`. For each one:

  1. Parses `patch.diff` via `parse_diff_shape` to get
     (added, removed, files_touched) — the same logic the v0.8 grader uses.
  2. Reads the recorded raw composite from `outcome.json`.
  3. Assigns a task-class bucket via substring match on the embedding
     in `signature.json` (the per-task DogfoodTask descriptions are
     distinctive enough that substrings of the proposer prompt land cleanly).

Then reports per-bucket Spearman rank correlation between `diff_lines`
(= added + removed) and the recorded `composite`. The bar from the v0.8
design review:

  - |ρ| > 0.3 in ≥2 of 3 calibrated tasks → the diagnostic axes carry
    real signal and a follow-up could pre-register them as load-bearing.
  - |ρ| < 0.15 across the board → settles the question: log-only forever,
    no costume-change Goodhart risk worth taking.

Output: a markdown report at `/tmp/diff_axes_correlation.md`.

Pure stdlib. Spearman computed by ranking each list and Pearson-ing the
ranks (the textbook formula); no scipy.
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

# v1.4-m9: this script lives in `scripts/tools/` (was `scripts/`);
# the artifacts root is at the repo root, three parents up.
REPO_ROOT = Path(__file__).resolve().parent.parent.parent
ARTIFACTS = REPO_ROOT / "liquid_artifacts"
REPORT_PATH = Path("/tmp/diff_axes_correlation.md")

sys.path.insert(0, str(REPO_ROOT))

from liquid_org.eval.grader import parse_diff_shape  # noqa: E402


# Task buckets — substring -> bucket key. First match wins (order matters
# for overlapping descriptions). The 3 calibrated tasks are the
# load-bearing ones per the review; we still bucket others so per-class
# rho can fall back on more data when a calibrated bucket is sparse.
#
# Substrings target the SIGNATURE EMBEDDING (which is the proposer-
# summarized task description, not the raw task text), so phrases like
# "validation functions" + "error messages" land on the right bucket
# rather than the raw "validate_name" function name (which gets
# inconsistently summarized away).
TASK_BUCKETS: list[tuple[str, str]] = [
    # The 3 calibrated tasks from references/EVAL_METHODOLOGY.md.
    ("validation function", "error-msg-preservation"),
    ("validator function", "error-msg-preservation"),
    ("error message", "error-msg-preservation"),
    ("csv", "csv-quote-handling"),
    ("quote", "csv-quote-handling"),
    ("build_summary", "dict-key-ordering"),
    ("status summary", "dict-key-ordering"),
    ("dict", "dict-key-ordering"),
    ("key order", "dict-key-ordering"),
    # A handful of common candidate tasks — for context only; calibrated
    # buckets are what the review's bar applies to.
    ("calc_score", "multi-file-aliased-rename"),
    ("calculate_score", "multi-file-aliased-rename"),
    ("mean function", "implicit-edge-cases"),
    ("format_report", "format-preservation"),
    ("f-string", "format-preservation"),
    ("dataclass", "dict-to-dataclass"),
    ("parse_input", "partial-bug-cosmetic"),
    ("format_status", "silent-semantic-change"),
    ("flatten", "flatten-nested-ifs"),
    ("generator", "list-to-generator"),
    # Self-mod tasks land here when nothing above matches.
    ("liquid_org", "self-mod"),
    ("dogfood_calibrated", "self-mod"),
]


def _bucket(embedding: str) -> str:
    """Assign a task-class bucket to a graph based on its embedded task
    description. Returns 'other' when nothing matches — those rows still
    contribute to the overall correlation but not to the per-class table.
    """
    lo = embedding.lower()
    for needle, bucket in TASK_BUCKETS:
        if needle.lower() in lo:
            return bucket
    return "other"


def _rank(values: list[float]) -> list[float]:
    """Fractional (average) rank — handles ties the standard Spearman way.

    `[3.0, 1.0, 2.0, 1.0]` → `[4.0, 1.5, 3.0, 1.5]`. The ties at value 1.0
    each get rank (1+2)/2 = 1.5; the 3.0 stays at rank 4.
    """
    indexed = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(indexed):
        j = i
        # extend j while the values match (a tie run)
        while (
            j + 1 < len(indexed)
            and values[indexed[j + 1]] == values[indexed[i]]
        ):
            j += 1
        avg_rank = (i + j) / 2.0 + 1.0  # 1-indexed mean of [i+1 ... j+1]
        for k in range(i, j + 1):
            ranks[indexed[k]] = avg_rank
        i = j + 1
    return ranks


def _pearson(xs: list[float], ys: list[float]) -> float | None:
    """Standard Pearson r over two equal-length lists.

    Returns None when the input is too small (<3) or either side has zero
    variance (rho is undefined when all x's or all y's are identical).
    """
    n = len(xs)
    if n < 3:
        return None
    mean_x = sum(xs) / n
    mean_y = sum(ys) / n
    dx = [x - mean_x for x in xs]
    dy = [y - mean_y for y in ys]
    num = sum(a * b for a, b in zip(dx, dy, strict=True))
    den_x = sum(a * a for a in dx) ** 0.5
    den_y = sum(b * b for b in dy) ** 0.5
    if den_x == 0.0 or den_y == 0.0:
        return None
    return num / (den_x * den_y)


def _spearman(xs: list[float], ys: list[float]) -> float | None:
    """Spearman rank correlation — Pearson of the ranks."""
    if len(xs) != len(ys):
        raise ValueError("length mismatch")
    return _pearson(_rank(xs), _rank(ys))


def _collect_rows() -> list[dict]:
    """Walk every graph artifact dir and yield one row per parseable graph.

    Skips graphs with no patch.diff OR an unparseable one (diff_lines = 0
    isn't informative for correlation) OR a no-op (change_applied=False —
    those have axes=0.0 across the board, would distort the correlation).
    """
    rows: list[dict] = []
    if not ARTIFACTS.exists():
        return rows
    for graph_dir in sorted(ARTIFACTS.iterdir()):
        if not graph_dir.is_dir() or not graph_dir.name.startswith("g-"):
            continue
        patch_path = graph_dir / "patch.diff"
        outcome_path = graph_dir / "outcome.json"
        signature_path = graph_dir / "signature.json"
        if not patch_path.exists() or not outcome_path.exists():
            continue
        diff_text = patch_path.read_text(errors="replace")
        added, removed, files = parse_diff_shape(diff_text)
        if added is None:
            # parse_diff_shape returns Nones for empty / malformed input —
            # those graphs simply don't have a usable patch to correlate.
            continue

        try:
            outcome = json.loads(outcome_path.read_text())
        except json.JSONDecodeError:
            continue
        raw = outcome.get("raw_outcome") or {}
        if raw.get("change_applied") is False:
            # No-op runs have all-zero axes by design — they would skew
            # the correlation (huge bucket of identical 0.0s with random
            # patch sizes). Exclude them; we want signal vs noise on
            # ACTUAL graded refactors.
            continue
        axes = raw.get("axes") or {}
        composite = axes.get("composite")
        if not isinstance(composite, (int, float)):
            continue

        embedding = ""
        if signature_path.exists():
            try:
                embedding = (
                    json.loads(signature_path.read_text()).get("embedding") or ""
                )
            except json.JSONDecodeError:
                embedding = ""

        rows.append(
            {
                "graph_id": graph_dir.name,
                "bucket": _bucket(embedding),
                "diff_lines": float(max(added + removed, 1)),
                "files_touched": float(files or 0),
                "composite": float(composite),
            }
        )
    return rows


def _render_report(rows: list[dict]) -> str:
    """Build the markdown report. Per-bucket Spearman + interpretation."""
    by_bucket: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_bucket[r["bucket"]].append(r)

    lines: list[str] = []
    lines.append("# v0.8 diagnostic-dims backfill — diff_lines vs composite")
    lines.append("")
    lines.append(f"- Artifacts scanned: `{ARTIFACTS}`")
    lines.append(f"- Graphs with usable patch + non-no-op outcome: **{len(rows)}**")
    lines.append("")
    lines.append("## Per-task Spearman ρ (diff_lines, composite)")
    lines.append("")
    lines.append("| bucket | n | ρ(lines, comp) | ρ(files, comp) | mean lines | mean comp |")
    lines.append("|---|---:|---:|---:|---:|---:|")

    # Calibrated buckets first; the review's bar applies to these.
    calibrated = ["error-msg-preservation", "csv-quote-handling", "dict-key-ordering"]
    seen = set()
    for bucket in calibrated:
        seen.add(bucket)
        bucket_rows = by_bucket.get(bucket, [])
        lines.append(_bucket_row(bucket, bucket_rows, calibrated=True))

    other_buckets = sorted(set(by_bucket.keys()) - seen)
    for bucket in other_buckets:
        lines.append(_bucket_row(bucket, by_bucket[bucket], calibrated=False))

    # Aggregate over EVERYTHING — useful sanity check; the bar is per-class.
    all_lines = [r["diff_lines"] for r in rows]
    all_comp = [r["composite"] for r in rows]
    all_files = [r["files_touched"] for r in rows]
    rho_lines = _spearman(all_lines, all_comp)
    rho_files = _spearman(all_files, all_comp)
    lines.append("")
    lines.append("## Aggregate (all buckets pooled)")
    lines.append("")
    lines.append(f"- n = {len(rows)}")
    lines.append(f"- ρ(diff_lines, composite) = {_fmt(rho_lines)}")
    lines.append(f"- ρ(files_touched, composite) = {_fmt(rho_files)}")

    # Verdict against the review's bar.
    lines.append("")
    lines.append("## Verdict (per the v0.8 design review)")
    lines.append("")
    calibrated_rhos: list[float] = []
    for bucket in calibrated:
        bucket_rows = by_bucket.get(bucket, [])
        if len(bucket_rows) >= 3:
            rho = _spearman(
                [r["diff_lines"] for r in bucket_rows],
                [r["composite"] for r in bucket_rows],
            )
            if rho is not None:
                calibrated_rhos.append(rho)
    n_strong = sum(1 for r in calibrated_rhos if abs(r) > 0.3)
    n_weak = sum(1 for r in calibrated_rhos if abs(r) < 0.15)
    if n_strong >= 2:
        verdict = (
            "**PROMOTE-WORTHY**: ≥2 of the 3 calibrated tasks have "
            "|ρ| > 0.3. Per the review, this clears the bar for a follow-up "
            "pre-registration that could make `diff_lines` / `files_touched` "
            "load-bearing."
        )
    elif n_weak == len(calibrated_rhos) and len(calibrated_rhos) >= 2:
        verdict = (
            "**LOG-ONLY (correct disposition)**: every calibrated bucket "
            "has |ρ| < 0.15. The v0.7-style ~4% reduction outcome — diagnostic "
            "axes are worth recording but should NEVER drive the matcher / "
            "Pareto / Thompson loops."
        )
    else:
        verdict = (
            "**NEED-MORE-DATA**: the calibrated-bucket signal is mixed "
            "(some |ρ| in the 0.15–0.30 band, or sample sizes too small for "
            "a confident call). Recommendation: log-only for now; revisit "
            "after the next dogfood doubles the calibrated-task sample."
        )
    lines.append(verdict)
    lines.append("")
    lines.append(
        f"_(Calibrated bucket ρ values used for verdict: "
        f"{[round(r, 3) for r in calibrated_rhos]})_"
    )
    return "\n".join(lines) + "\n"


def _bucket_row(bucket: str, rows: list[dict], *, calibrated: bool) -> str:
    """One markdown table row for a (bucket, [rows]) pair."""
    n = len(rows)
    if n == 0:
        marker = "★ " if calibrated else ""
        return f"| {marker}{bucket} | 0 | — | — | — | — |"
    lines = [r["diff_lines"] for r in rows]
    comps = [r["composite"] for r in rows]
    files = [r["files_touched"] for r in rows]
    rho_lc = _spearman(lines, comps)
    rho_fc = _spearman(files, comps)
    mean_l = sum(lines) / n
    mean_c = sum(comps) / n
    marker = "★ " if calibrated else ""
    return (
        f"| {marker}{bucket} | {n} | {_fmt(rho_lc)} | {_fmt(rho_fc)} | "
        f"{mean_l:.1f} | {mean_c:.2f} |"
    )


def _fmt(x: float | None) -> str:
    return "—" if x is None else f"{x:+.3f}"


def main() -> None:
    rows = _collect_rows()
    report = _render_report(rows)
    REPORT_PATH.write_text(report)
    # Echo the verdict block to stdout so the operator sees it without
    # opening the report.
    for line in report.splitlines():
        print(line)
    print(f"\n[wrote {REPORT_PATH}]")


if __name__ == "__main__":
    main()
