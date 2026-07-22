"""v1.2-m1.3 — Ablation demo.

For each (task, curated extraction) mapping, also produce two
randomly-selected baselines (random_template_hint,
random_template_roles) and print all three side-by-side. Diversity
+ shape comparison only — actual outcome judgment is in
`v1_2_judge_demo.py` (signal i, LLM-backed, costs money).

The empirical question this answers: do the curated extractions
LOOK meaningfully different from random picks of the same templates,
or are they near-identical (label-renaming with no real selection
signal)?

Run:
  uv run python scripts/v1_2_ablation_demo.py
  uv run python scripts/v1_2_ablation_demo.py --seed 13
"""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from liquid_org.composition.ablation import (
    CuratedTaskMapping,
    ablation_compare,
)
from liquid_org.composition.extractor import ExtractionResult
from liquid_org.orgs.companies import SEED_COMPANY_TEMPLATES
from liquid_org.talents.seeds import SEED_TALENTS


# Canonical curated mappings — one per supported task. Mix of
# eval-shaped tasks (code-review / OSS / SRE / kernel / ML-product)
# that match the actual production task surface AND a couple of
# finance analysis tasks for breadth. Adding more here automatically
# expands the user-judgment ballot in scripts/v1_2_judgment_sample.py.
CURATED_MAPPINGS: tuple[CuratedTaskMapping, ...] = (
    # Eval-shaped: matches the v1.2-m1.2 templates and the actual
    # production task distribution.
    CuratedTaskMapping(
        task_id="small_pr_review",
        task_description=(
            "Review this small PR: it renames `parse_args(argv)` to "
            "`parse_cli_args(argv)` across 3 files. Decide whether to "
            "approve, request changes, or escalate to domain owner."
        ),
        template_name="code_review_desk",
        task_type="small_pr_review",
    ),
    CuratedTaskMapping(
        task_id="risky_change_review",
        task_description=(
            "Review a PR that changes the default SQL transaction "
            "isolation level from READ COMMITTED to REPEATABLE READ "
            "in a high-traffic order-processing service."
        ),
        template_name="code_review_desk",
        task_type="risky_change_review",
    ),
    CuratedTaskMapping(
        task_id="dependency_bump_review",
        task_description=(
            "Review a PR that bumps `requests` from 2.31 to 2.32 in a "
            "production Python service. CI passes — approve / block?"
        ),
        template_name="code_review_desk",
        task_type="dependency_bump_review",
    ),
    CuratedTaskMapping(
        task_id="triage_new_issue",
        task_description=(
            "Triage an OSS issue: 'pip install fails with "
            "metadata-generation-failed on Python 3.14 macOS'."
        ),
        template_name="oss_maintainer",
        task_type="triage_new_issue",
    ),
    CuratedTaskMapping(
        task_id="merge_external_PR",
        task_description=(
            "An external contributor sent a 200-line PR to your OSS "
            "project adding a Redis caching layer. Merge or "
            "changes-requested?"
        ),
        template_name="oss_maintainer",
        task_type="merge_external_PR",
    ),
    CuratedTaskMapping(
        task_id="investigate_regression",
        task_description=(
            "Linux kernel regression: a recent commit to the block-io "
            "subsystem caused a 15% NVMe throughput drop. Identify "
            "the likely cause-of-regression."
        ),
        template_name="linux_kernel",
        task_type="investigate_regression",
    ),
    CuratedTaskMapping(
        task_id="triage_bug_report",
        task_description=(
            "Triage a Linux kernel bug report: 'kernel oops in ext4 "
            "when mounting an externally-created filesystem with "
            "unusual block size 8192'."
        ),
        template_name="linux_kernel",
        task_type="triage_bug_report",
    ),
    CuratedTaskMapping(
        task_id="incident_postmortem",
        task_description=(
            "Author a blameless postmortem for a 23-minute production "
            "latency incident: p99 latency spiked 30x while error "
            "rate stayed flat; DB reads were the bottleneck."
        ),
        template_name="google_sre",
        task_type="incident_postmortem",
    ),
    CuratedTaskMapping(
        task_id="latency_investigation",
        task_description=(
            "An internal search API has degraded p99 from 120ms to "
            "450ms over 7 days; throughput unchanged. Investigate — "
            "top-3 hypotheses + one metric to check next."
        ),
        template_name="google_sre",
        task_type="latency_investigation",
    ),
    CuratedTaskMapping(
        task_id="model_eval_design",
        task_description=(
            "Design an eval suite to measure whether a new LLM "
            "checkpoint regressed on multi-turn tool-use tasks."
        ),
        template_name="anthropic_product_eng",
        task_type="model_eval_design",
    ),
    # Finance analysis (kept for breadth — match small_investment_bank
    # and small_quant_fund templates).
    CuratedTaskMapping(
        task_id="aapl_stock",
        task_description=(
            "Analyze AAPL stock for the next 4-week window. Produce a "
            "thesis with chart-pattern + fundamentals + options-flow "
            "inputs synthesized into one verdict."
        ),
        template_name="small_investment_bank",
        task_type="stock_thesis",
    ),
    CuratedTaskMapping(
        task_id="aapl_hedged",
        task_description=(
            "Same AAPL thesis as above, but include a hedge structure: "
            "options collar sized so worst-case drawdown is bounded "
            "at 5% over the 4-week window."
        ),
        template_name="small_investment_bank",
        task_type="hedged_swing_trade",
    ),
    CuratedTaskMapping(
        task_id="perp_dex_signal",
        task_description=(
            "Find an alpha signal on a Perp DEX (e.g. Hyperliquid). "
            "Backtest a funding-rate / order-flow factor; report Sharpe "
            "+ drawdown + turnover."
        ),
        template_name="small_quant_fund",
        task_type="signal_research",
    ),
    CuratedTaskMapping(
        task_id="perp_dex_live",
        task_description=(
            "Propose a LIVE position on the previous Perp DEX signal — "
            "include sizing rationale + risk-overlay sign-off."
        ),
        template_name="small_quant_fund",
        task_type="live_position_proposal",
    ),
)


def _team_summary(result: ExtractionResult | None) -> str:
    if result is None:
        return "    (none — extraction returned None)"
    lines = [
        f"    topology={result.topology.name}",
        f"    template={result.template_name}@v{result.template_version} "
        f"task_type={result.task_type or '(role_labels mode)'}",
        f"    {len(result.topology.slots)} slots / "
        f"{len(result.topology.edges)} edges",
        f"    talents: "
        f"{sorted(t['id'] for t in result.members.values())}",
    ]
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()

    rng = random.Random(args.seed) if args.seed is not None else random.Random()
    pool = list(SEED_TALENTS)
    templates = list(SEED_COMPANY_TEMPLATES)

    print(
        f"Ablation: {len(CURATED_MAPPINGS)} tasks vs {len(templates)} "
        f"templates / {len(pool)} talents. seed={args.seed}"
    )
    print()

    rows = ablation_compare(
        list(CURATED_MAPPINGS), templates, pool, rng=rng
    )
    curated_n = 0
    random_h_n = 0
    random_r_n = 0
    same_template_as_curated = 0

    for row in rows:
        print("=" * 78)
        print(f"TASK [{row.task_id}]")
        print(f"  {row.task_description}")
        print()
        print("  --- CURATED ---")
        print(_team_summary(row.curated))
        print()
        print("  --- RANDOM (template + hint) ---")
        print(_team_summary(row.random_template_hint))
        print()
        print("  --- RANDOM (template + roles) ---")
        print(_team_summary(row.random_template_roles))
        print()

        curated_n += int(row.curated is not None)
        random_h_n += int(row.random_template_hint is not None)
        random_r_n += int(row.random_template_roles is not None)
        if (
            row.curated is not None
            and row.random_template_hint is not None
            and row.curated.template_name
            == row.random_template_hint.template_name
        ):
            same_template_as_curated += 1

    print("=" * 78)
    print("ABLATION SUMMARY")
    print(f"  tasks demoed                         : {len(rows)}")
    print(f"  curated extractions succeeded        : {curated_n}/{len(rows)}")
    print(f"  random_template_hint succeeded       : {random_h_n}/{len(rows)}")
    print(f"  random_template_roles succeeded      : {random_r_n}/{len(rows)}")
    print(
        f"  random_template_hint randomly matched "
        f"curated template                     : "
        f"{same_template_as_curated}/{len(rows)} "
        f"(expected {len(rows)/len(templates):.2f})"
    )
    print()
    print(
        "This script measures SHAPE diversity only. For OUTCOME-level "
        "ablation (does curated WIN more than random?), run "
        "scripts/v1_2_judge_demo.py (LLM-backed; costs API credit)."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
