"""v1.2-m1.3 — Signal (i): judge-stack pass-through on real LLM.

Independence-eval signal (i): for each task, run BOTH the curated
extraction and a random baseline through compile_org + real LLM
invocation, then score each output via the v1.0 judge stack.
Paired Wilcoxon tells us whether curated > random with significance.

This is the ONLY script in the v1.2 bundle that costs real API
credit. Default scope (N=5 tasks × 2 extractions × ~5 talents/team)
≈ 50 Claude calls + 10 judge calls. At Haiku rates, ~$0.15-0.30.

Run:
  uv run python scripts/v1_2_judge_demo.py            # N=5 dry run (free)
  uv run python scripts/v1_2_judge_demo.py --execute  # N=5 real LLM calls
  uv run python scripts/v1_2_judge_demo.py --execute --n 10

`--dry-run` (default) exercises every wire WITHOUT spending money;
the harness ALWAYS returns decision=False on dry runs so the
results are uninformative-but-safe (lets CI verify the script
parses + runs without API access).

Outputs:
  - stdout: per-task table of (curated_verdict, random_verdict) +
    overall hit rates + Wilcoxon p-values.
  - references/v1_2_judge_demo_results.json: machine-readable
    results so a follow-up script (or the user) can re-tally without
    re-running.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from liquid_org.composition.ablation import (
    CuratedTaskMapping,
    ablation_compare,
)
from liquid_org.composition.judge_runner import judge_extraction
from liquid_org.composition.llm import AnthropicCaller
from liquid_org.feedback.significance import paired_wilcoxon
from liquid_org.orgs.companies import SEED_COMPANY_TEMPLATES
from liquid_org.talents.seeds import SEED_TALENTS


# Eval-task surface this demo exercises. Picked to span the
# templates v1.2-m1.2 just shipped — code-review, OSS triage,
# regression investigation. Avoids finance (no production task
# matches finance hints today).
CURATED_MAPPINGS: tuple[CuratedTaskMapping, ...] = (
    CuratedTaskMapping(
        task_id="small_pr_review",
        task_description=(
            "Review this small PR: it renames `parse_args(argv)` to "
            "`parse_cli_args(argv)` across 3 files (cli.py, main.py, "
            "tests/test_cli.py). Decide whether to approve, request "
            "changes, or escalate to domain owner. Output: a short "
            "review comment + an approve/changes-requested verdict."
        ),
        template_name="code_review_desk",
        task_type="small_pr_review",
    ),
    CuratedTaskMapping(
        task_id="triage_new_issue",
        task_description=(
            "An issue was filed on a small OSS Python project: "
            "'pip install fails with metadata-generation-failed on "
            "Python 3.14 macOS'. Triage: label appropriately, assign "
            "priority, request additional info if needed, or close as "
            "duplicate. Output: triage decision + 2-line reasoning."
        ),
        template_name="oss_maintainer",
        task_type="triage_new_issue",
    ),
    CuratedTaskMapping(
        task_id="investigate_regression",
        task_description=(
            "Linux kernel regression: a recent commit to the block-io "
            "subsystem caused a 15% throughput drop on NVMe under "
            "high concurrency. Identify the likely cause-of-regression "
            "by examining the diff + the perf trace. Output: most "
            "likely root cause + which subsystem maintainer to loop in."
        ),
        template_name="linux_kernel",
        task_type="investigate_regression",
    ),
    CuratedTaskMapping(
        task_id="incident_postmortem",
        task_description=(
            "A production service had a 23-minute latency incident: "
            "p99 latency spiked 30x while error rate stayed flat. "
            "Database reads were the bottleneck. Author a SHORT "
            "blameless postmortem covering: timeline, contributing "
            "factors, what worked, action items. Output: markdown "
            "postmortem under 300 words."
        ),
        template_name="google_sre",
        task_type="incident_postmortem",
    ),
    CuratedTaskMapping(
        task_id="model_eval_design",
        task_description=(
            "Design an evaluation suite to measure whether a new "
            "LLM checkpoint regressed on multi-turn tool-use tasks. "
            "Output: 5-7 eval categories + a metric per category + "
            "what threshold would block the release."
        ),
        template_name="anthropic_product_eng",
        task_type="model_eval_design",
    ),
    CuratedTaskMapping(
        task_id="risky_change_review",
        task_description=(
            "Review a PR that changes the default SQL transaction "
            "isolation level from READ COMMITTED to REPEATABLE READ "
            "in a high-traffic order-processing service. Output: "
            "approval/rejection + the top 3 concerns + what tests "
            "MUST pass before merge."
        ),
        template_name="code_review_desk",
        task_type="risky_change_review",
    ),
    CuratedTaskMapping(
        task_id="latency_investigation",
        task_description=(
            "An internal search API has degraded from p99=120ms to "
            "p99=450ms over the past 7 days; throughput is unchanged. "
            "Investigate. Output: top-3 hypotheses ranked by "
            "likelihood + the ONE metric/dashboard to check next."
        ),
        template_name="google_sre",
        task_type="latency_investigation",
    ),
    CuratedTaskMapping(
        task_id="merge_external_PR",
        task_description=(
            "An external contributor sent a 200-line PR to your OSS "
            "project that adds a new caching layer using Redis. Should "
            "you merge? Output: merge/changes-requested verdict + 2-3 "
            "specific things they need to fix or document."
        ),
        template_name="oss_maintainer",
        task_type="merge_external_PR",
    ),
    CuratedTaskMapping(
        task_id="dependency_bump_review",
        task_description=(
            "Review a PR that bumps `requests` from 2.31 to 2.32 in a "
            "production Python service. CI passes. Output: approve/"
            "block + 1-line rationale + any non-CI checks the reviewer "
            "should still do."
        ),
        template_name="code_review_desk",
        task_type="dependency_bump_review",
    ),
    CuratedTaskMapping(
        task_id="triage_bug_report",
        task_description=(
            "Triage this Linux kernel bug report: 'kernel oops in "
            "ext4 when mounting an externally-created filesystem with "
            "unusual block size 8192'. Output: priority + which "
            "subsystem maintainer + reproduction steps to request."
        ),
        template_name="linux_kernel",
        task_type="triage_bug_report",
    ),
)


def _factory(pool: list) -> callable:
    """Build an AnthropicCaller-per-talent factory using the talent's
    model_preference. Each talent gets its own caller so the
    underlying Anthropic client is reused per talent (avoids
    re-doing OAuth setup per call)."""
    by_id = {t["id"]: t for t in pool}
    cache: dict[str, AnthropicCaller] = {}

    def factory(talent_id: str):
        if talent_id not in cache:
            talent = by_id[talent_id]
            model = talent.get("model_preference") or "claude-haiku-4-5-20251001"
            cache[talent_id] = AnthropicCaller(model=model)
        return cache[talent_id]

    return factory


def _summarize(label: str, decisions: list[bool]) -> None:
    n = len(decisions)
    if n == 0:
        print(f"  {label:20s}: (no observations)")
        return
    wins = sum(1 for d in decisions if d)
    print(f"  {label:20s}: {wins}/{n} decisions=True ({wins / n:.0%})")


def run(*, n: int, seed: int, dry_run: bool, out_path: Path) -> int:
    rng = random.Random(seed)
    pool = list(SEED_TALENTS)
    templates = list(SEED_COMPANY_TEMPLATES)
    mappings = list(CURATED_MAPPINGS)[:n]
    print(
        f"v1.2 judge demo — N={n} tasks, "
        f"templates={len(templates)}, talents={len(pool)}. "
        f"dry_run={dry_run}, seed={seed}"
    )
    if not dry_run:
        print(
            "REAL LLM CALLS WILL BE MADE. Estimated cost: "
            f"~${0.04 * n:.2f}–${0.10 * n:.2f}."
        )

    factory = _factory(pool)
    rows = ablation_compare(mappings, templates, pool, rng=rng)

    results: list[dict] = []
    paired_curated: list[float] = []
    paired_random_hint: list[float] = []
    paired_random_roles: list[float] = []

    t0 = time.monotonic()
    for i, row in enumerate(rows, start=1):
        print(f"\n[{i}/{n}] {row.task_id}")
        per_row: dict = {
            "task_id": row.task_id,
            "task_description": row.task_description,
        }
        for label, extraction in (
            ("curated", row.curated),
            ("random_template_hint", row.random_template_hint),
            ("random_template_roles", row.random_template_roles),
        ):
            if extraction is None:
                print(f"  {label}: extraction returned None — skip")
                per_row[label] = None
                continue
            print(
                f"  {label}: running "
                f"{len(extraction.members)} talents, "
                f"template={extraction.template_name}, "
                f"task_type={extraction.task_type}"
            )
            judged = judge_extraction(
                task_id=f"{row.task_id}/{label}",
                task_description=row.task_description,
                extraction=extraction,
                caller_factory=factory,
                dry_run=dry_run,
            )
            decision_value = 1.0 if judged.verdict.decision else 0.0
            if label == "curated":
                paired_curated.append(decision_value)
            elif label == "random_template_hint":
                paired_random_hint.append(decision_value)
            elif label == "random_template_roles":
                paired_random_roles.append(decision_value)
            print(
                f"    -> decision={judged.verdict.decision} "
                f"conf={judged.verdict.confidence:.2f} "
                f"({judged.wall_time_s:.1f}s) "
                f"reason={judged.verdict.reason[:80]!r}"
            )
            per_row[label] = {
                "decision": judged.verdict.decision,
                "confidence": judged.verdict.confidence,
                "reason": judged.verdict.reason,
                "wall_time_s": judged.wall_time_s,
                "template_name": judged.extraction.template_name,
                "task_type": judged.extraction.task_type,
                "output_text_excerpt": judged.output_text[:500],
            }
        results.append(per_row)

    elapsed = time.monotonic() - t0
    print(f"\n\n=== SUMMARY (elapsed {elapsed:.1f}s, dry_run={dry_run}) ===")
    _summarize("curated", [bool(v) for v in paired_curated])
    _summarize("random_template_hint", [bool(v) for v in paired_random_hint])
    _summarize("random_template_roles", [bool(v) for v in paired_random_roles])

    # Paired Wilcoxon if we have enough observations.
    def _wilcoxon_or_note(name: str, a: list[float], b: list[float]):
        if len(a) != len(b) or len(a) < 4:
            print(
                f"  Wilcoxon (curated vs {name}): too few paired "
                f"observations (n={min(len(a), len(b))})"
            )
            return None
        try:
            result = paired_wilcoxon(a, b)
            print(
                f"  Wilcoxon (curated vs {name}): W={result.statistic} "
                f"n_effective={result.n_effective} "
                f"p_two_sided={result.p_value:.4f}"
            )
            return {
                "statistic": result.statistic,
                "n_effective": result.n_effective,
                "p_two_sided": result.p_value,
            }
        except Exception as e:
            print(f"  Wilcoxon (curated vs {name}): error {e}")
            return None

    wilcoxon = {
        "curated_vs_random_template_hint": _wilcoxon_or_note(
            "random_template_hint", paired_curated, paired_random_hint
        ),
        "curated_vs_random_template_roles": _wilcoxon_or_note(
            "random_template_roles", paired_curated, paired_random_roles
        ),
    }

    out_path.write_text(
        json.dumps(
            {
                "config": {
                    "n": n,
                    "seed": seed,
                    "dry_run": dry_run,
                    "elapsed_s": elapsed,
                },
                "rows": results,
                "wilcoxon": wilcoxon,
            },
            indent=2,
        )
    )
    print(f"\nResults saved to {out_path}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--n", type=int, default=5)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument(
        "--execute",
        action="store_true",
        help="Make REAL LLM calls. Costs API credit.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("references/v1_2_judge_demo_results.json"),
    )
    args = parser.parse_args()
    return run(
        n=args.n, seed=args.seed, dry_run=not args.execute, out_path=args.out
    )


if __name__ == "__main__":
    raise SystemExit(main())
