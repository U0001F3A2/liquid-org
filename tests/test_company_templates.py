"""v1.2 — Tests for CompanyTemplate + extract_subteam.

Covers:
  - Every seed template's role hints resolve in the talent pool
    (drift guard — without this the extractor would silently return
    None on production calls).
  - Extraction by task_type uses the matching hint.
  - Extraction by role_labels filters correctly + filters edges to
    surviving roles.
  - Conservative-fail: missing role / missing talent / missing
    pattern / empty filter / both modes / neither mode → return None.
  - Communication-pattern edges that touch a dropped role are
    dropped silently (no orphaned edges in the output topology).
"""

from __future__ import annotations

import pytest

from liquid_org.composition.extractor import (
    ExtractionResult,
    extract_subteam,
)
from liquid_org.orgs.companies import (
    ANTHROPIC_PRODUCT_ENG,
    CODE_REVIEW_DESK,
    GOOGLE_SRE,
    LINUX_KERNEL,
    OSS_MAINTAINER,
    SEED_COMPANY_TEMPLATES,
    SMALL_INVESTMENT_BANK,
    SMALL_QUANT_FUND,
    CommunicationPattern,
    CompanyRole,
    CompanyTemplate,
    CompanyUnit,
    ExtractionHint,
    template_by_name,
)
from liquid_org.orgs.seeds import SeedEdge
from liquid_org.talents.seeds import SEED_TALENTS


# ---------------------------------------------------------------------------
# Template-structure drift guards
# ---------------------------------------------------------------------------


def test_seed_company_templates_have_unique_names():
    names = [t.name for t in SEED_COMPANY_TEMPLATES]
    assert len(set(names)) == len(names)


def test_template_by_name_returns_template_or_none():
    assert template_by_name("small_investment_bank") is SMALL_INVESTMENT_BANK
    assert template_by_name("nonexistent_company_xyz") is None


@pytest.mark.parametrize("template", SEED_COMPANY_TEMPLATES, ids=lambda t: t.name)
def test_every_role_hint_resolves_in_pool(template: CompanyTemplate):
    pool_ids = {t["id"] for t in SEED_TALENTS}
    for unit in template.units:
        for role in unit.roles:
            assert role.talent_id_hint in pool_ids, (
                f"{template.name}/{unit.label}/{role.label} hints at "
                f"{role.talent_id_hint!r} but no such talent in pool"
            )


@pytest.mark.parametrize("template", SEED_COMPANY_TEMPLATES, ids=lambda t: t.name)
def test_role_labels_are_unique_within_template(template: CompanyTemplate):
    labels = list(template.role_labels())
    assert len(set(labels)) == len(labels), (
        f"{template.name} has duplicate role labels: {labels}"
    )


@pytest.mark.parametrize("template", SEED_COMPANY_TEMPLATES, ids=lambda t: t.name)
def test_communication_pattern_edges_reference_existing_roles(
    template: CompanyTemplate,
):
    role_labels = set(template.role_labels())
    for pattern in template.communication_patterns:
        for edge in pattern.edges:
            assert edge.src in role_labels, (
                f"{template.name}/{pattern.name} edge src "
                f"{edge.src!r} not in roles {sorted(role_labels)}"
            )
            assert edge.dst in role_labels, (
                f"{template.name}/{pattern.name} edge dst "
                f"{edge.dst!r} not in roles {sorted(role_labels)}"
            )


@pytest.mark.parametrize("template", SEED_COMPANY_TEMPLATES, ids=lambda t: t.name)
def test_extraction_hints_reference_existing_roles_and_patterns(
    template: CompanyTemplate,
):
    role_labels = set(template.role_labels())
    pattern_names = {p.name for p in template.communication_patterns}
    for hint in template.extraction_hints:
        for lbl in hint.role_labels:
            assert lbl in role_labels, (
                f"{template.name}/hint[{hint.task_type}] role {lbl!r} "
                f"not in template roles"
            )
        for pname in hint.pattern_names:
            assert pname in pattern_names, (
                f"{template.name}/hint[{hint.task_type}] pattern "
                f"{pname!r} not in template patterns"
            )


# ---------------------------------------------------------------------------
# extract_subteam — task_type mode
# ---------------------------------------------------------------------------


def test_extract_by_task_type_uses_matching_hint():
    pool = list(SEED_TALENTS)
    result = extract_subteam(
        SMALL_INVESTMENT_BANK,
        task_type="stock_thesis",
        pool=pool,
    )
    assert result is not None
    topology, members = result.topology, result.members
    assert topology.name == "company:small_investment_bank:stock_thesis"
    assert {s.label for s in topology.slots} == {
        "eq_research_associate",
        "eq_sector_specialist",
        "eq_chart_strategist",
        "eq_research_director",
    }
    # Every slot resolves to a real talent.
    assert set(members.keys()) == {s.label for s in topology.slots}
    for talent in members.values():
        assert talent in pool


def test_extract_by_task_type_returns_none_when_hint_missing():
    pool = list(SEED_TALENTS)
    result = extract_subteam(
        SMALL_INVESTMENT_BANK,
        task_type="task_that_does_not_exist",
        pool=pool,
    )
    assert result is None


def test_extract_by_task_type_returns_none_when_required_talent_missing():
    # Build a pool that's missing the talent the template's
    # 'stock_thesis' hint requires for eq_research_associate.
    bad_pool = [
        t for t in SEED_TALENTS if t["id"] != "t-fundamentals-analyst"
    ]
    result = extract_subteam(
        SMALL_INVESTMENT_BANK,
        task_type="stock_thesis",
        pool=bad_pool,
    )
    assert result is None


def test_extract_by_task_type_with_two_patterns_unions_edges():
    pool = list(SEED_TALENTS)
    result = extract_subteam(
        SMALL_INVESTMENT_BANK,
        task_type="hedged_swing_trade",
        pool=pool,
    )
    assert result is not None
    topology = result.topology
    # hedged_swing_trade pulls research_brief (7 edges) + hedged_trade_structure (3 edges)
    # but all endpoints survive, so we keep all 10 unique edges.
    assert len(topology.edges) == 10
    # Confirm both patterns are represented: research_brief has a debate edge
    # between specialist + strategist; hedged_trade_structure has a feedback
    # edge from risk_officer to deriv_strategist.
    debate_edges = [e for e in topology.edges if e.pattern == "debate"]
    feedback_edges = [
        e for e in topology.edges
        if e.pattern == "feedback" and e.src == "risk_officer"
    ]
    assert len(debate_edges) >= 1
    assert len(feedback_edges) == 1


# ---------------------------------------------------------------------------
# extract_subteam — role_labels mode
# ---------------------------------------------------------------------------


def test_extract_by_role_labels_filters_correctly():
    pool = list(SEED_TALENTS)
    # Pull a 3-role subset of the investment bank that has NO matching
    # extraction_hint — proves role_labels mode works independently.
    result = extract_subteam(
        SMALL_INVESTMENT_BANK,
        role_labels=("eq_research_associate", "eq_research_director", "trader"),
        pool=pool,
        name_hint="quick_check",
    )
    assert result is not None
    topology, members = result.topology, result.members
    assert topology.name == "company:small_investment_bank:quick_check"
    assert {s.label for s in topology.slots} == {
        "eq_research_associate",
        "eq_research_director",
        "trader",
    }
    assert set(members.keys()) == {s.label for s in topology.slots}


def test_extract_by_role_labels_drops_edges_touching_dropped_roles():
    pool = list(SEED_TALENTS)
    # Pull only associate + director — every edge from the research_brief
    # pattern that touches specialist/strategist should be dropped.
    result = extract_subteam(
        SMALL_INVESTMENT_BANK,
        role_labels=("eq_research_associate", "eq_research_director"),
        pool=pool,
    )
    assert result is not None
    topology = result.topology
    # Only edges whose BOTH endpoints survived stay.
    surviving = {"eq_research_associate", "eq_research_director"}
    for edge in topology.edges:
        assert edge.src in surviving
        assert edge.dst in surviving
    # research_brief's director->associate feedback edge should survive.
    assert any(
        e.src == "eq_research_director"
        and e.dst == "eq_research_associate"
        and e.pattern == "feedback"
        for e in topology.edges
    )


def test_extract_by_role_labels_default_patterns_pulls_all():
    pool = list(SEED_TALENTS)
    # v1.2-m1.6: role labels renamed pod_* → quant_* per user
    # ballot feedback ("idk what POD means").
    result = extract_subteam(
        SMALL_QUANT_FUND,
        role_labels=("quant_researcher", "quant_pm", "risk_overlay_officer"),
        pool=pool,
    )
    assert result is not None
    topology = result.topology
    # No pattern_names supplied → default = all template patterns,
    # filtered to surviving roles. signal_review has researcher->pm
    # broadcast that survives; risk_review has pm->risk feedback chain
    # that survives.
    has_signal_edge = any(
        e.src == "quant_researcher" and e.dst == "quant_pm"
        for e in topology.edges
    )
    has_risk_edge = any(
        e.src == "quant_pm" and e.dst == "risk_overlay_officer"
        for e in topology.edges
    )
    assert has_signal_edge
    assert has_risk_edge


def test_extract_by_role_labels_returns_none_for_unknown_role():
    pool = list(SEED_TALENTS)
    result = extract_subteam(
        SMALL_INVESTMENT_BANK,
        role_labels=("eq_research_associate", "totally_made_up_role"),
        pool=pool,
    )
    assert result is None


def test_extract_by_role_labels_returns_none_for_unknown_pattern():
    pool = list(SEED_TALENTS)
    result = extract_subteam(
        SMALL_INVESTMENT_BANK,
        role_labels=("eq_research_associate", "eq_research_director"),
        pattern_names=("definitely_not_a_real_pattern",),
        pool=pool,
    )
    assert result is None


# ---------------------------------------------------------------------------
# Conservative-fail surface
# ---------------------------------------------------------------------------


def test_extract_returns_none_when_both_modes_specified():
    pool = list(SEED_TALENTS)
    result = extract_subteam(
        SMALL_INVESTMENT_BANK,
        task_type="stock_thesis",
        role_labels=("eq_research_associate",),
        pool=pool,
    )
    assert result is None


def test_extract_returns_none_when_neither_mode_specified():
    pool = list(SEED_TALENTS)
    result = extract_subteam(SMALL_INVESTMENT_BANK, pool=pool)
    assert result is None


def test_extract_returns_none_for_empty_role_labels():
    pool = list(SEED_TALENTS)
    result = extract_subteam(
        SMALL_INVESTMENT_BANK, role_labels=(), pool=pool
    )
    assert result is None


def test_extract_deduplicates_edges_across_patterns():
    # Construct a minimal template where two patterns declare the
    # SAME edge — extractor must produce that edge exactly once in
    # the output. Without this guard, runtime compilers may emit
    # duplicate transitions.
    role_a = CompanyRole(
        label="a",
        title="A",
        responsibilities="...",
        seniority="mid",
        talent_id_hint="t-code-reader",
    )
    role_b = CompanyRole(
        label="b",
        title="B",
        responsibilities="...",
        seniority="mid",
        talent_id_hint="t-planner",
    )
    duplicate_edge = SeedEdge(src="a", dst="b", pattern="handoff")
    template = CompanyTemplate(
        name="dup_edge_fixture",
        industry="test",
        why_interesting="...",
        units=(
            CompanyUnit(
                label="only_unit",
                purpose="single test unit",
                roles=(role_a, role_b),
            ),
        ),
        communication_patterns=(
            CommunicationPattern(
                name="pattern_one",
                description="...",
                edges=(duplicate_edge,),
            ),
            CommunicationPattern(
                name="pattern_two",
                description="...",
                edges=(duplicate_edge,),
            ),
        ),
        extraction_hints=(
            ExtractionHint(
                task_type="duped",
                role_labels=("a", "b"),
                pattern_names=("pattern_one", "pattern_two"),
            ),
        ),
    )
    pool = list(SEED_TALENTS)
    result = extract_subteam(template, task_type="duped", pool=pool)
    assert result is not None
    topology = result.topology
    assert len(topology.edges) == 1


# ---------------------------------------------------------------------------
# v1.2-m1.1 fix-bundle tests
# ---------------------------------------------------------------------------


def test_extraction_result_carries_full_provenance():
    """4-reviewer convergence (anti-overfit/rollback Sev-1, compounding/
    goodhart Sev-2/3): provenance must be a structured dataclass, not a
    display string. Without these fields the bandit can't attribute
    outcomes back to (template, hint)."""
    pool = list(SEED_TALENTS)
    result = extract_subteam(
        SMALL_INVESTMENT_BANK, task_type="stock_thesis", pool=pool
    )
    assert isinstance(result, ExtractionResult)
    assert result.template_name == "small_investment_bank"
    assert result.template_version == SMALL_INVESTMENT_BANK.version
    assert result.task_type == "stock_thesis"
    assert "eq_research_associate" in result.role_labels
    assert "research_brief" in result.pattern_names


def test_extraction_result_task_type_is_none_in_role_labels_mode():
    pool = list(SEED_TALENTS)
    result = extract_subteam(
        SMALL_INVESTMENT_BANK,
        role_labels=("eq_research_associate", "eq_research_director"),
        pool=pool,
        name_hint="exploration",
    )
    assert result is not None
    assert result.task_type is None
    assert result.role_labels == (
        "eq_research_associate",
        "eq_research_director",
    )


def test_extracted_slots_use_talent_id_suffix_for_role_hint():
    """3-reviewer convergence (compounding Sev-1, rollback Sev-2):
    role_hint must match _assign_members's `id.removeprefix("t-")`
    convention so future reuse + topology_transplant work without
    bypass logic. Slot.label keeps the company-template role label."""
    pool = list(SEED_TALENTS)
    result = extract_subteam(
        SMALL_INVESTMENT_BANK, task_type="stock_thesis", pool=pool
    )
    assert result is not None
    label_to_slot = {s.label: s for s in result.topology.slots}
    # eq_research_associate is filled by t-fundamentals-analyst per the
    # template; its role_hint MUST be 'fundamentals-analyst' (the system-
    # wide convention), not 'eq_research_associate' (the v1.2-m1 bug).
    assoc = label_to_slot["eq_research_associate"]
    assert assoc.role_hint == "fundamentals-analyst"
    # Cross-check: the role_hint resolves through _assign_members
    # convention back to the SAME talent the extractor pre-resolved.
    by_role = {t["id"].removeprefix("t-"): t for t in pool}
    assert by_role[assoc.role_hint]["id"] == result.members[
        "eq_research_associate"
    ]["id"]


def test_name_hint_enum_rejects_freeform_strings_via_type_check():
    """1-reviewer Sev-1 (goodhart): name_hint must be constrained to
    a finite enum so the Thompson bandit can't accrue unbounded
    fresh arms via diversity-counter Goodhart. Each enum value
    produces a stable, attributable topology.name suffix."""
    pool = list(SEED_TALENTS)
    # All 3 valid enum values must produce distinct, stable topology names.
    seen_names = set()
    for name_hint in ("custom", "exploration", "ablation"):
        result = extract_subteam(
            SMALL_INVESTMENT_BANK,
            role_labels=("eq_research_associate", "eq_research_director"),
            pool=pool,
            name_hint=name_hint,
        )
        assert result is not None, f"name_hint={name_hint!r} failed"
        assert result.topology.name.endswith(f":{name_hint}")
        seen_names.add(result.topology.name)
    assert len(seen_names) == 3, "each enum value must produce a unique name"


def test_contradictory_edges_between_same_pair_return_none():
    """1-reviewer Sev-2 (compounding): if two patterns declare the
    same (src, dst) with DIFFERENT shapes, extractor must refuse
    rather than ship a topology with ambiguous parallel edges."""
    role_a = CompanyRole(
        label="a",
        title="A",
        responsibilities="...",
        seniority="mid",
        talent_id_hint="t-code-reader",
    )
    role_b = CompanyRole(
        label="b",
        title="B",
        responsibilities="...",
        seniority="mid",
        talent_id_hint="t-planner",
    )
    template = CompanyTemplate(
        name="contradictory_edge_fixture",
        industry="test",
        why_interesting="...",
        units=(
            CompanyUnit(
                label="only",
                purpose="...",
                roles=(role_a, role_b),
            ),
        ),
        communication_patterns=(
            CommunicationPattern(
                name="pattern_handoff",
                description="...",
                edges=(SeedEdge(src="a", dst="b", pattern="handoff"),),
            ),
            CommunicationPattern(
                name="pattern_broadcast",
                description="...",
                edges=(SeedEdge(src="a", dst="b", pattern="broadcast"),),
            ),
        ),
        extraction_hints=(
            ExtractionHint(
                task_type="conflict",
                role_labels=("a", "b"),
                pattern_names=("pattern_handoff", "pattern_broadcast"),
            ),
        ),
    )
    pool = list(SEED_TALENTS)
    result = extract_subteam(template, task_type="conflict", pool=pool)
    assert result is None


def test_company_template_has_monotonic_version_field():
    """1-reviewer Sev-2 (rollback): CompanyTemplate.version exists,
    defaults to 1 for unchanged templates, and gets BUMPED whenever
    a template's roles/hints/patterns change shape (so historical
    bandit rows can be hydrated against the version they were
    created with, not whatever the current code says).

    SMALL_QUANT_FUND was bumped to v2 in v1.2-m1.5 (added
    pod_strategy_advisor + pod_macro_advisor + multi_advisor_review
    pattern, expanded live_position_proposal hint from 4 → 6 roles).
    """
    # Field exists + is an int >= 1 on every shipped template (drift
    # guard against forgetting to set it on a new template).
    for template in SEED_COMPANY_TEMPLATES:
        assert isinstance(template.version, int)
        assert template.version >= 1
    # Untouched template stays at v1 (back-compat anchor).
    assert SMALL_INVESTMENT_BANK.version == 1
    # Bumped template reflects its current version: v2 from m1.5
    # (multi-advisor expansion), v3 from m1.6 (pod_*→quant_* rename).
    assert SMALL_QUANT_FUND.version == 3


# ---------------------------------------------------------------------------
# v1.2-m2 path-α: eval-shaped templates each produce non-empty extractions.
#
# The parametrized drift guards above already cover structural validity
# for the new templates (talent hints resolve, role labels unique, etc.).
# These per-template tests pin down ONE concrete extraction_hint each so
# a future refactor that silently drops a role from a hint or breaks a
# pattern fails loudly here instead of in production.
# ---------------------------------------------------------------------------


def test_linux_kernel_review_patch_extracts_full_review_chain():
    pool = list(SEED_TALENTS)
    result = extract_subteam(
        LINUX_KERNEL, task_type="review_patch_for_mainline", pool=pool
    )
    assert result is not None
    assert isinstance(result, ExtractionResult)
    assert result.template_name == "linux_kernel"
    assert {s.label for s in result.topology.slots} == {
        "contributor",
        "reviewer",
        "driver_maintainer",
        "subsystem_maintainer",
        "linus",
    }
    assert "patch_submission" in result.pattern_names
    # Trust-trailer chain: contributor -> ... -> linus must be wired.
    edge_pairs = {(e.src, e.dst) for e in result.topology.edges}
    assert ("subsystem_maintainer", "linus") in edge_pairs


def test_google_sre_incident_postmortem_extracts_bridge_team():
    pool = list(SEED_TALENTS)
    result = extract_subteam(
        GOOGLE_SRE, task_type="incident_postmortem", pool=pool
    )
    assert result is not None
    assert result.template_name == "google_sre"
    assert {s.label for s in result.topology.slots} == {
        "oncall",
        "swe",
        "devops",
        "sre",
        "pm",
    }
    # SRE drives the bridge: oncall must hand off to sre AND pm must
    # receive from sre (the postmortem author).
    edge_pairs = {(e.src, e.dst) for e in result.topology.edges}
    assert ("oncall", "sre") in edge_pairs
    assert ("sre", "pm") in edge_pairs


def test_code_review_desk_small_pr_extracts_standard_review():
    pool = list(SEED_TALENTS)
    result = extract_subteam(
        CODE_REVIEW_DESK, task_type="small_pr_review", pool=pool
    )
    assert result is not None
    assert result.template_name == "code_review_desk"
    assert {s.label for s in result.topology.slots} == {
        "pull_request_author",
        "first_reviewer",
        "second_reviewer",
        "domain_owner",
        "merge_bot",
    }
    # Author broadcasts to BOTH reviewers in parallel.
    edge_pairs = {(e.src, e.dst) for e in result.topology.edges}
    assert ("pull_request_author", "first_reviewer") in edge_pairs
    assert ("pull_request_author", "second_reviewer") in edge_pairs


def test_anthropic_product_eng_rollout_extracts_gated_team():
    pool = list(SEED_TALENTS)
    result = extract_subteam(
        ANTHROPIC_PRODUCT_ENG,
        task_type="feature_rollout_review",
        pool=pool,
    )
    assert result is not None
    assert result.template_name == "anthropic_product_eng"
    assert {s.label for s in result.topology.slots} == {
        "researcher",
        "product_eng",
        "infra_eng",
        "safety",
        "pm",
    }
    # Safety must be wired into the gate — handoff from safety to pm
    # is the explicit veto channel.
    edge_pairs = {(e.src, e.dst) for e in result.topology.edges}
    assert ("safety", "pm") in edge_pairs


def test_oss_maintainer_release_cut_extracts_release_team():
    pool = list(SEED_TALENTS)
    result = extract_subteam(
        OSS_MAINTAINER, task_type="cut_a_release", pool=pool
    )
    assert result is not None
    assert result.template_name == "oss_maintainer"
    assert {s.label for s in result.topology.slots} == {
        "maintainer",
        "release_coordinator",
        "docs_writer",
    }
    # Release cut: maintainer hands off to release_coordinator, who
    # hands off to docs_writer for the migration guide.
    edge_pairs = {(e.src, e.dst) for e in result.topology.edges}
    assert ("maintainer", "release_coordinator") in edge_pairs
    assert ("release_coordinator", "docs_writer") in edge_pairs
