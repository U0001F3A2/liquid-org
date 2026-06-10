"""v1.2-m1.3 — Tests for ablation harness (independence-eval signal ii)."""

from __future__ import annotations

import random


from liquid_org.composition.ablation import (
    AblationRow,
    CuratedTaskMapping,
    ablation_compare,
    random_extraction,
)
from liquid_org.composition.extractor import ExtractionResult
from liquid_org.orgs.companies import (
    SEED_COMPANY_TEMPLATES,
    SMALL_QUANT_FUND,
)
from liquid_org.talents.seeds import SEED_TALENTS


def _pool():
    return list(SEED_TALENTS)


def _templates():
    return list(SEED_COMPANY_TEMPLATES)


# ---------------------------------------------------------------------------
# random_extraction
# ---------------------------------------------------------------------------


def test_random_template_hint_returns_a_valid_extraction():
    rng = random.Random(13)
    result = random_extraction(
        _templates(), _pool(), rng, mode="random_template_hint"
    )
    assert isinstance(result, ExtractionResult)
    # Came from a real template + a real hint
    template_names = {t.name for t in _templates()}
    assert result.template_name in template_names
    assert result.task_type is not None


def test_random_template_roles_returns_a_role_labels_mode_extraction():
    rng = random.Random(13)
    result = random_extraction(
        _templates(), _pool(), rng, mode="random_template_roles"
    )
    assert isinstance(result, ExtractionResult)
    assert result.task_type is None  # role_labels mode signature
    # name_hint defaulted to 'ablation' so signature stays distinct
    # from any curated extraction in bandit-arm space.
    assert result.topology.name.endswith(":ablation")


def test_random_extraction_returns_none_for_empty_template_list():
    rng = random.Random(0)
    assert random_extraction([], _pool(), rng) is None


def test_random_extraction_is_deterministic_with_seeded_rng():
    rng1 = random.Random(42)
    rng2 = random.Random(42)
    r1 = random_extraction(_templates(), _pool(), rng1)
    r2 = random_extraction(_templates(), _pool(), rng2)
    assert r1 is not None
    assert r2 is not None
    assert r1.template_name == r2.template_name
    assert r1.task_type == r2.task_type
    assert tuple(r1.role_labels) == tuple(r2.role_labels)


def test_random_extraction_retries_on_unlucky_picks():
    """If the first random template has no hints, the loop should
    re-roll. Test with a 2-template pool where one has zero hints —
    over many seeds the retry must converge."""
    from liquid_org.orgs.companies import (
        CompanyRole,
        CompanyTemplate,
        CompanyUnit,
    )

    no_hint_template = CompanyTemplate(
        name="no_hint_fixture",
        industry="test",
        why_interesting="zero extraction hints",
        units=(
            CompanyUnit(
                label="only",
                purpose="...",
                roles=(
                    CompanyRole(
                        label="r1",
                        title="R1",
                        responsibilities="...",
                        seniority="mid",
                        talent_id_hint="t-code-reader",
                    ),
                    CompanyRole(
                        label="r2",
                        title="R2",
                        responsibilities="...",
                        seniority="mid",
                        talent_id_hint="t-planner",
                    ),
                ),
            ),
        ),
        communication_patterns=(),
        extraction_hints=(),
    )
    # A second template WITH hints — random_extraction must reach it
    # via retry when the first pick lands on no_hint_template.
    templates = [no_hint_template, SMALL_QUANT_FUND]
    rng = random.Random(7)
    # If retries work, at least one out of 20 should land on the
    # template-with-hints — otherwise the harness would never return.
    successes = 0
    for _ in range(20):
        if random_extraction(
            templates, _pool(), rng, mode="random_template_hint"
        ) is not None:
            successes += 1
    assert successes > 0


# ---------------------------------------------------------------------------
# ablation_compare
# ---------------------------------------------------------------------------


def test_ablation_compare_returns_one_row_per_mapping():
    mappings = [
        CuratedTaskMapping(
            task_id="t1",
            task_description="...",
            template_name="small_investment_bank",
            task_type="stock_thesis",
        ),
        CuratedTaskMapping(
            task_id="t2",
            task_description="...",
            template_name="small_quant_fund",
            task_type="signal_research",
        ),
    ]
    rng = random.Random(0)
    rows = ablation_compare(mappings, _templates(), _pool(), rng=rng)
    assert len(rows) == 2
    for row in rows:
        assert isinstance(row, AblationRow)
        # Curated extraction should resolve (both mappings reference
        # real template + real hint).
        assert row.curated is not None
        # Both random baselines should resolve given the 2-template
        # population.
        assert row.random_template_hint is not None
        assert row.random_template_roles is not None


def test_ablation_compare_curated_none_when_template_name_unknown():
    mappings = [
        CuratedTaskMapping(
            task_id="bad_template",
            task_description="...",
            template_name="this_template_does_not_exist",
            task_type="whatever",
        )
    ]
    rng = random.Random(0)
    rows = ablation_compare(mappings, _templates(), _pool(), rng=rng)
    assert rows[0].curated is None
    # Random baselines still populate — they're independent of the
    # curated mapping's template name.
    assert rows[0].random_template_hint is not None


def test_ablation_compare_curated_none_when_task_type_missing_from_template():
    mappings = [
        CuratedTaskMapping(
            task_id="bad_hint",
            task_description="...",
            template_name="small_investment_bank",
            task_type="not_a_real_hint",
        )
    ]
    rng = random.Random(0)
    rows = ablation_compare(mappings, _templates(), _pool(), rng=rng)
    assert rows[0].curated is None


def test_ablation_compare_is_deterministic():
    mappings = [
        CuratedTaskMapping(
            task_id="t1",
            task_description="...",
            template_name="small_investment_bank",
            task_type="stock_thesis",
        )
    ]
    r1 = ablation_compare(
        mappings, _templates(), _pool(), rng=random.Random(99)
    )
    r2 = ablation_compare(
        mappings, _templates(), _pool(), rng=random.Random(99)
    )
    # Same seed → same random baselines.
    assert r1[0].random_template_hint is not None
    assert r2[0].random_template_hint is not None
    assert (
        r1[0].random_template_hint.template_name
        == r2[0].random_template_hint.template_name
    )
    assert (
        r1[0].random_template_hint.task_type
        == r2[0].random_template_hint.task_type
    )
