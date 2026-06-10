"""v1.2-m2 — LLM-as-template-picker demo.

For a set of free-text task descriptions, asks the LLM picker to
choose the top-K (template, task_type) extraction hints from the
full SEED_COMPANY_TEMPLATES catalog. Compares the picker's picks
against the hand-curated mappings the analyst-overfit reviewers
flagged — does the picker GENERALIZE in a way the hand-curated
1:1 mapping doesn't?

This is the script that demonstrates v1.2-m2 working without
wiring it into the orchestrator's `_fetch_candidates`. Wiring
remains gated behind `LIQUID_V1_2_EXTRACTOR_ENABLED` (default OFF)
and ships in a separate landing once the picker has bandit
posteriors confirming it's net-positive.

Run:
  uv run python scripts/v1_2_picker_demo.py            # dry-run, free
  uv run python scripts/v1_2_picker_demo.py --execute  # real LLM (Haiku)
  uv run python scripts/v1_2_picker_demo.py --execute --top-k 5
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from liquid_org.composition.picker import (
    DEFAULT_PICKER_MODEL,
    PickerDecision,
    pick_templates,
)
from liquid_org.orgs.companies import SEED_COMPANY_TEMPLATES


# Same canonical task surface the ablation + judge demos use,
# plus a couple of free-text tasks that DON'T have a hand-curated
# mapping in CURATED_MAPPINGS — those are the real generalization
# test (does the picker land on a sensible template for tasks the
# human never explicitly mapped?).
DEMO_TASKS: tuple[tuple[str, str | None], ...] = (
    (
        "small_pr_review",
        "Review this small PR: it renames `parse_args(argv)` to "
        "`parse_cli_args(argv)` across 3 files. Decide whether to "
        "approve, request changes, or escalate.",
    ),
    (
        "risky_change_review",
        "Review a PR that changes the default SQL transaction "
        "isolation level from READ COMMITTED to REPEATABLE READ "
        "in a high-traffic order-processing service.",
    ),
    (
        "triage_new_issue",
        "Triage an OSS issue: 'pip install fails with "
        "metadata-generation-failed on Python 3.14 macOS'.",
    ),
    (
        "investigate_regression",
        "Linux kernel regression: a recent commit to the block-io "
        "subsystem caused a 15% NVMe throughput drop. Identify the "
        "likely cause-of-regression.",
    ),
    (
        "incident_postmortem",
        "Author a blameless postmortem for a 23-minute production "
        "latency incident: p99 latency spiked 30x while error "
        "rate stayed flat; DB reads were the bottleneck.",
    ),
    (
        "model_eval_design",
        "Design an eval suite to measure whether a new LLM "
        "checkpoint regressed on multi-turn tool-use tasks.",
    ),
    (
        "aapl_stock",
        "Analyze AAPL stock for the next 4-week window. Produce a "
        "thesis with chart-pattern + fundamentals + options-flow "
        "inputs synthesized into one verdict.",
    ),
    # No-curated-mapping cases — picker has to generalize:
    (
        None,
        "Decide whether to publish a research blog post draft "
        "describing a new agent-evaluation methodology our team "
        "developed. We want to know if the framing is rigorous + "
        "doesn't oversell.",
    ),
    (
        None,
        "Investigate why our nightly batch job has started OOMing "
        "after a recent dependency bump in the data-processing "
        "library. Identify the regression + propose a mitigation.",
    ),
)


class _DryRunCaller:
    """Returns a fixed empty-picks response so the harness exercises
    every wire WITHOUT making real LLM calls. Demonstrates the
    conservative-fail path (empty picks → caller falls through)."""

    model = "dry-run-stub"

    def __call__(self, prompt: str, **kwargs) -> str:
        del prompt, kwargs
        return '{"picks": []}'


def _format_decisions(decisions: tuple[PickerDecision, ...]) -> str:
    if not decisions:
        return "    (no picks)"
    lines: list[str] = []
    for i, d in enumerate(decisions, start=1):
        lines.append(
            f"    {i}. {d.template_name} / {d.task_type}  "
            f"(conf={d.confidence:.2f})"
        )
        lines.append(f"       reasoning: {d.reasoning}")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--execute",
        action="store_true",
        help="Make REAL Haiku-backed picker calls. Costs ~$0.001/task.",
    )
    parser.add_argument("--top-k", type=int, default=3)
    args = parser.parse_args()

    if args.execute:
        # Lazy import to keep the dry-run path free of credential
        # checks.
        from liquid_org.composition.llm import AnthropicCaller

        client = AnthropicCaller(model=DEFAULT_PICKER_MODEL)
        print(f"v1.2-m2 picker demo — REAL LLM ({DEFAULT_PICKER_MODEL})")
        print(
            f"Estimated cost: ~${0.001 * len(DEMO_TASKS):.3f} for "
            f"{len(DEMO_TASKS)} tasks at top_k={args.top_k}."
        )
    else:
        client = _DryRunCaller()
        print("v1.2-m2 picker demo — DRY RUN (free)")
        print(
            "Picker stub returns empty picks; the harness wiring is "
            "exercised but no real LLM is called. Use --execute for "
            "real picks."
        )

    print()
    templates = list(SEED_COMPANY_TEMPLATES)
    print(
        f"Catalog: {len(templates)} templates, "
        f"{sum(len(t.extraction_hints) for t in templates)} total hints"
    )
    print()

    correct = 0
    has_curated = 0
    for hand_curated, task_description in DEMO_TASKS:
        print("=" * 78)
        print(
            f"TASK: {task_description[:120]}"
            f"{'...' if len(task_description) > 120 else ''}"
        )
        if hand_curated is not None:
            print(f"HAND-CURATED expected task_type: {hand_curated}")
        else:
            print("HAND-CURATED expected task_type: (no curated mapping)")

        decisions = pick_templates(
            task_description, templates, client=client, top_k=args.top_k
        )
        print("PICKER OUTPUT:")
        print(_format_decisions(decisions))

        # Did the picker's top-1 match the hand-curated expectation?
        if hand_curated is not None:
            has_curated += 1
            if decisions and decisions[0].task_type == hand_curated:
                correct += 1
                print(f"  -> TOP-1 MATCH on '{hand_curated}'")
            else:
                top1 = decisions[0].task_type if decisions else "(none)"
                print(
                    f"  -> top-1 was '{top1}', "
                    f"hand-curated was '{hand_curated}'"
                )
        print()

    if has_curated > 0:
        print("=" * 78)
        print(
            f"PICKER vs HAND-CURATED: {correct}/{has_curated} top-1 matches "
            f"({correct / has_curated:.0%})"
        )
        print(
            "Note: this is a SANITY CHECK, not a quality metric. "
            "The picker SHOULD sometimes disagree with hand-curation; "
            "that's why we're moving to it. Outcome-level grading "
            "(signal i, judge stack) is the real signal."
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
