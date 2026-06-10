"""v1.2 — CompanyTemplate: real-world org structures as extractable
team templates.

This module encodes whole companies (or coherent sub-organizations of
companies) as `CompanyTemplate` dataclasses. The `extract_subteam`
function in `liquid_org/composition/extractor.py` filters a template
down to a runnable `(SeedTopology, members)` pair for a specific task.

Why this exists (see `references/v1_2_composer_design.md` for full
rationale): the v1.1 analysis demo showed that picking from 5 seed
topologies + 14 talents collapses to a tiny diversity surface,
because the topologies have hardcoded code-refactor `role_hint`s and
the talents are a flat pool. Encoding REAL companies (investment
bank, quant fund, newsroom, hospital, ...) and EXTRACTING sub-teams
gives the composition layer a much richer prior. Equity-research
desks in real banks pair an associate with a sector specialist; we
should be able to instantiate THAT shape for a stock-analysis task,
not reinvent it.

# v1.4-m8 — YAML externalization

Previously this file inlined 7 `CompanyTemplate` instances as 2,000+
lines of Python dict literals. The catalog now lives at
`references/data/company_templates.yaml` and is hydrated by
`liquid_org.orgs.companies_loader.load_company_templates()` at module
import time. Editing a template means editing YAML, not Python —
the dataclass schema in this file is the source of truth for the
shape; the YAML is the data.

# Design conventions

All dataclasses are `frozen=True, kw_only=True` (precedent: v1.0 M1.1
RawCandidate, v1.0 M2.1 ClassificationResult, v1.1 M1 MutationResult).

`talent_id_hint` MUST reference an existing `TalentSeed.id` in
`liquid_org/talents/seeds.py`. Drift between hints and the actual
talent pool would silently produce extractors that return None for
every task; the unit test
`test_company_templates::test_every_role_hint_resolves_in_pool`
guards against this.

Communication-pattern `edges` use ROLE labels (not unit labels) so
the extractor can map them into the output `SeedTopology` directly.

Extraction hints are an EXPLICIT mapping from task-type strings to
role subsets. The pure-function extractor uses them; the future
v1.2-m2 LLM-as-template-picker will choose which template + which
hint based on a task description.
"""

from __future__ import annotations

from dataclasses import dataclass

from liquid_org.orgs.seeds import SeedEdge


@dataclass(frozen=True, kw_only=True)
class CompanyRole:
    """One role within a CompanyUnit.

    `talent_id_hint` is the existing `TalentSeed.id` whose persona
    most closely matches this real-world role. The extractor uses it
    to materialize the role into a runnable team member.
    """

    label: str  # stable id used as slot label, e.g. "eq_research_associate"
    title: str  # human-readable title for docs / traces
    responsibilities: str  # 1-line description of daily work
    seniority: str  # "junior" | "mid" | "senior" | "exec"
    talent_id_hint: str  # MUST exist in liquid_org.talents.seeds.SEED_TALENTS


@dataclass(frozen=True, kw_only=True)
class CompanyUnit:
    """A top-level unit (department / desk / squad / brigade / etc.)
    of a `CompanyTemplate`."""

    label: str
    purpose: str  # 1-line — what this unit does for the company
    roles: tuple[CompanyRole, ...]


@dataclass(frozen=True, kw_only=True)
class CommunicationPattern:
    """A named communication pattern within the company. Edges use
    ROLE labels (not unit labels), so the extractor can copy edges
    that touch surviving roles directly into the output topology.

    Pattern names are human-readable identifiers ("morning huddle",
    "brain trust review") — used by `ExtractionHint.pattern_names`
    and visible in traces.
    """

    name: str
    description: str
    edges: tuple[SeedEdge, ...]


@dataclass(frozen=True, kw_only=True)
class ExtractionHint:
    """Pre-curated extraction recipe — for `task_type`, pull these
    roles and instantiate these communication patterns.

    The pure-function extractor uses these directly. The future
    LLM-as-template-picker uses them as exemplars when synthesizing
    a new task→roles mapping.
    """

    task_type: str
    role_labels: tuple[str, ...]
    pattern_names: tuple[str, ...]


@dataclass(frozen=True, kw_only=True)
class CompanyTemplate:
    """A real-world organization encoded as a sub-team-extractable
    template.

    `units` is the structural skeleton; `communication_patterns` is
    the dynamic shape (who talks to whom in what shape);
    `extraction_hints` is the curated mapping from task types to
    sub-teams the template can support well.

    `version` is a monotonic integer the recorder persists alongside
    template_name when an extracted graph runs. Bump it whenever a
    template's roles, talent hints, or comm patterns change in a way
    that would invalidate historical rows pointing at the old shape.
    Without this, label drift silently changes the semantics of past
    bandit observations — added per v1.2 adversarial review
    (`references/v1_2_review_rollback.md` S2).
    """

    name: str
    industry: str
    why_interesting: str  # 1-sentence structural distinctiveness
    units: tuple[CompanyUnit, ...]
    communication_patterns: tuple[CommunicationPattern, ...]
    extraction_hints: tuple[ExtractionHint, ...]
    version: int = 1

    def role_labels(self) -> tuple[str, ...]:
        """All role labels across all units (for fast membership checks)."""
        return tuple(r.label for u in self.units for r in u.roles)

    def role(self, label: str) -> CompanyRole | None:
        for unit in self.units:
            for r in unit.roles:
                if r.label == label:
                    return r
        return None


# ===========================================================================
# v1.4-m8 — load the 7 templates from references/data/company_templates.yaml
# ===========================================================================
# Module-import-time load. Cached in SEED_COMPANY_TEMPLATES + the named
# constants below. Loader failures (missing YAML, schema violation) raise
# at import — preferable to a silently-empty tuple that would let
# downstream extractor calls return None for every task.

from liquid_org.orgs.companies_loader import load_company_templates  # noqa: E402

SEED_COMPANY_TEMPLATES: tuple[CompanyTemplate, ...] = load_company_templates()


def template_by_name(name: str) -> CompanyTemplate | None:
    """Runtime lookup. Returns None on unknown name — used by
    composition / extractor / picker paths that need to handle
    "name not in catalog" gracefully.

    For module-import-time named-constant binding, use
    `_template_or_raise` instead — silent None at import time would
    propagate through the v1.2 API as cryptic AttributeErrors
    deeper in the call chain.
    """
    for t in SEED_COMPANY_TEMPLATES:
        if t.name == name:
            return t
    return None


def _template_or_raise(name: str) -> CompanyTemplate:
    """v1.4-m9.1 Fix #6 (Compounding S2.1): strict variant used to
    bind module-level constants. Raises KeyError at import time if
    the catalog drops or renames a named template — much louder
    than silently binding the constant to None and only failing
    when a caller tries to do `SMALL_INVESTMENT_BANK.role_labels()`.
    """
    template = template_by_name(name)
    if template is None:
        raise KeyError(
            f"company template {name!r} not in YAML catalog at "
            f"references/data/company_templates.yaml; either rename / "
            f"re-add it OR remove the named-constant import here"
        )
    return template


# Named-template constants — preserve the v1.2+ public API. Every existing
# `from liquid_org.orgs.companies import SMALL_INVESTMENT_BANK` call site
# continues to resolve to the same template instance after the YAML move.
# v1.4-m9.1: use _template_or_raise so a typo / missing YAML entry fails
# loud at module import instead of silently binding to None.
SMALL_INVESTMENT_BANK = _template_or_raise("small_investment_bank")
SMALL_QUANT_FUND = _template_or_raise("small_quant_fund")
LINUX_KERNEL = _template_or_raise("linux_kernel")
GOOGLE_SRE = _template_or_raise("google_sre")
CODE_REVIEW_DESK = _template_or_raise("code_review_desk")
ANTHROPIC_PRODUCT_ENG = _template_or_raise("anthropic_product_eng")
OSS_MAINTAINER = _template_or_raise("oss_maintainer")


__all__ = [
    "ANTHROPIC_PRODUCT_ENG",
    "CODE_REVIEW_DESK",
    "GOOGLE_SRE",
    "LINUX_KERNEL",
    "OSS_MAINTAINER",
    "SEED_COMPANY_TEMPLATES",
    "SMALL_INVESTMENT_BANK",
    "SMALL_QUANT_FUND",
    "CommunicationPattern",
    "CompanyRole",
    "CompanyTemplate",
    "CompanyUnit",
    "ExtractionHint",
    "template_by_name",
]
