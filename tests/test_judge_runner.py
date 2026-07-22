"""v1.2-m1.3 — Tests for judge_runner (independence-eval signal i).

Focus: harness wiring is correct + dry-run path is safe (cannot
accidentally return decision=True without an LLM call).
"""

from __future__ import annotations

from liquid_org.composition.extractor import extract_subteam
from liquid_org.composition.judge_runner import JudgedRun, judge_extraction
from liquid_org.orgs.companies import SMALL_INVESTMENT_BANK
from liquid_org.talents.seeds import SEED_TALENTS


def test_dry_run_returns_decision_false_without_invoking_llm():
    """Conservative-fail discipline: dry_run must NEVER return
    decision=True. The whole point of dry_run is to exercise wiring
    without spending money or accidentally pumping bandit posteriors
    on stub data."""
    pool = list(SEED_TALENTS)
    extraction = extract_subteam(
        SMALL_INVESTMENT_BANK, task_type="stock_thesis", pool=pool
    )
    assert extraction is not None

    invocations: list[str] = []

    def factory(talent_id: str):
        invocations.append(talent_id)

        def caller(prompt: str, **kwargs):
            raise AssertionError("dry_run must not call this factory's caller")

        return caller

    result = judge_extraction(
        task_id="t1",
        task_description="Analyze a stock",
        extraction=extraction,
        caller_factory=factory,
        dry_run=True,
    )
    assert isinstance(result, JudgedRun)
    assert result.verdict.decision is False
    assert result.verdict.confidence == 0.0
    assert "dry-run" in result.verdict.reason.lower()
    # caller_factory shouldn't have been invoked at all for dry_run
    # (we don't even need stub callers — judge_extraction supplies its
    # own).
    assert invocations == []
    assert result.wall_time_s >= 0


def test_judged_run_carries_extraction_provenance():
    """The JudgedRun.extraction is the SAME ExtractionResult passed
    in — so downstream cohort analysis can group runs by
    (template_name, task_type) without re-deriving from topology
    name strings."""
    pool = list(SEED_TALENTS)
    extraction = extract_subteam(
        SMALL_INVESTMENT_BANK, task_type="stock_thesis", pool=pool
    )
    assert extraction is not None
    result = judge_extraction(
        task_id="t1",
        task_description="...",
        extraction=extraction,
        caller_factory=lambda tid: lambda p, **kw: "stub",
        dry_run=True,
    )
    assert result.extraction is extraction
    assert result.extraction.template_name == "small_investment_bank"
    assert result.extraction.task_type == "stock_thesis"
