"""v1.2-m1.1 — Integration test the v1.2-m1 surface was missing.

The compounding-error reviewer caught a guaranteed-regression bug:
v1.2-m1 tests called `extract_subteam` but NEVER called `compile_org`
on the result. So the extractor could emit topologies that the
runtime compiler rejected (wrong name dispatch, wrong edge patterns,
missing 'planner' slot) and tests still passed green.

This test exercises the END-TO-END contract: every extraction
returned by `extract_subteam` MUST compile via `compile_org` without
raising. If a future template adds a role/pattern combination the
compiler can't handle, THIS test fails — not production.
"""

from __future__ import annotations

import pytest

from liquid_org.composition.extractor import extract_subteam
from liquid_org.composition.llm import LLMCaller
from liquid_org.orgs.companies import (
    SEED_COMPANY_TEMPLATES,
    CompanyTemplate,
)
from liquid_org.runtime.compiler import compile_org
from liquid_org.talents.seeds import SEED_TALENTS, TalentSeed


def _stub_callers(
    pool: list[TalentSeed],
) -> dict[str, LLMCaller]:
    """Build a caller dict that LangGraph + `compile_org` will accept
    without making real LLM calls. Each caller is a no-op lambda
    that returns a stub string. `compile_org` validates that every
    member talent has an LLMCaller; the test doesn't `.invoke()`
    the compiled graph, so the stubs never run."""

    def _stub(prompt: str, *, model: str | None = None) -> str:
        del prompt, model
        return "stub"

    return {t["id"]: _stub for t in pool}


@pytest.mark.parametrize(
    "template", SEED_COMPANY_TEMPLATES, ids=lambda t: t.name
)
def test_every_template_hint_extracts_and_compiles(
    template: CompanyTemplate,
):
    """Each (template, hint) pair must produce a `compile_org`-able
    graph. This is the contract the v1.2-m1 surface silently
    violated — extractor emitted `company:*` topology names that
    `compile_org` had no route for, and `compile_linear_org` /
    `compile_hub_and_spoke_org` rejected the edge patterns the
    templates emit (broadcast/debate/feedback)."""
    pool = list(SEED_TALENTS)
    callers = _stub_callers(pool)
    for hint in template.extraction_hints:
        result = extract_subteam(
            template, task_type=hint.task_type, pool=pool
        )
        assert result is not None, (
            f"{template.name} extraction for {hint.task_type!r} returned None"
        )
        # Compile (don't invoke). Catches all the v1.2-m1 regressions:
        # missing dispatcher route, non-handoff edges, hardcoded
        # 'planner' slot requirement, role_hint convention mismatch.
        graph = compile_org(result.topology, result.members, callers)
        assert graph is not None


def test_role_labels_mode_extractions_also_compile():
    """Same compile-able contract for role_labels mode. Uses the
    default `name_hint="custom"` for the topology suffix."""
    from liquid_org.orgs.companies import SMALL_INVESTMENT_BANK

    pool = list(SEED_TALENTS)
    callers = _stub_callers(pool)
    result = extract_subteam(
        SMALL_INVESTMENT_BANK,
        role_labels=(
            "eq_research_associate",
            "eq_research_director",
            "trader",
        ),
        pool=pool,
    )
    assert result is not None
    graph = compile_org(result.topology, result.members, callers)
    assert graph is not None
