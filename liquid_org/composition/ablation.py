"""v1.2-m1.3 — Independence-eval signal (ii): random-hint ablation.

Adversarial reviewer #3 (anti-overfit) flagged that every layer of
v1.2 was written by Claude: the catalog, the talent_id_hint mapping,
the templates, the extractor, the tests, the demo. Tests at
`test_company_templates.py` are tautological (re-read template,
assert extractor returns it). Without an independent measurement,
the system has no way to distinguish "the extractor composed a good
team" from "the human-written extraction hint already encoded a
good team and the extractor just unpacked it."

This module is the BASELINE that makes that distinction queryable:
for any extraction the curated `extract_subteam(template,
task_type=hint)` path produces, we can ALSO produce a randomly-
selected counterpart. The user (or the v1.0 judge stack) can then
compare both teams' OUTCOMES on the same task. If curated does not
beat random with Wilcoxon-significant lift, the human curation IS
the signal — not the system.

Two random modes:
  - `random_template_hint`: pick a random template and one of ITS
    canned hints. Tests whether the system's TEMPLATE-CHOICE matters
    (compared to picking any template's curated team for the task).
  - `random_template_roles`: pick a random template + a random
    subset of its roles + a random subset of its patterns. Tests
    whether HAND-CURATED extraction hints matter at all.

The harness here is pure-Python (no LLM). Actual outcome scoring
lives in `liquid_org/composition/judge_runner.py` (signal i), which
runs the extracted team via `compile_org` + scores via `judge_diff`.

Wilcoxon analysis: this module produces `AblationRow` records; the
caller feeds the paired outcomes to `liquid_org.feedback.significance.
paired_wilcoxon` (v0.9.2 module). No new stats code here.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Literal

from liquid_org.composition.extractor import ExtractionResult, extract_subteam
from liquid_org.orgs.companies import CompanyTemplate
from liquid_org.talents.seeds import TalentSeed

AblationMode = Literal["random_template_hint", "random_template_roles"]


@dataclass(frozen=True, kw_only=True)
class AblationRow:
    """One paired observation. `curated` is from the canonical
    `extract_subteam(template, task_type=hint)` path; `random_*` are
    the baselines.

    Any field can be None when extraction failed (no matching hint,
    pool gap, etc.) — the caller must handle that explicitly when
    feeding to Wilcoxon (drop the pair).
    """

    task_id: str
    task_description: str
    curated: ExtractionResult | None
    random_template_hint: ExtractionResult | None
    random_template_roles: ExtractionResult | None


def random_extraction(
    templates: list[CompanyTemplate],
    pool: list[TalentSeed],
    rng: random.Random,
    *,
    mode: AblationMode = "random_template_hint",
    max_attempts: int = 20,
) -> ExtractionResult | None:
    """Return a randomly-selected `ExtractionResult` from `templates`.

    Two modes:

      - `random_template_hint` — uniform-random pick over `templates`,
        then uniform-random pick over THAT template's
        `extraction_hints`. Returns None if the chosen template has
        zero hints OR the pool can't satisfy the chosen hint's
        talent assignments. Retries up to `max_attempts` times to
        avoid an unlucky pick producing a vacuous None.

      - `random_template_roles` — uniform-random template, then a
        uniform-random size in [2, min(6, len(template.role_labels()))]
        plus a uniform-random role subset of that size + all of the
        template's patterns (the extractor's edge-survival filter
        prunes irrelevant ones). Same retry cap.

    `rng` is injectable for deterministic tests.
    """
    if not templates:
        return None

    for _ in range(max_attempts):
        template = rng.choice(templates)

        if mode == "random_template_hint":
            if not template.extraction_hints:
                continue
            hint = rng.choice(template.extraction_hints)
            result = extract_subteam(
                template, task_type=hint.task_type, pool=pool
            )
            if result is not None:
                return result
            continue

        # mode == "random_template_roles"
        all_roles = list(template.role_labels())
        if len(all_roles) < 2:
            continue
        upper = min(len(all_roles), 6)
        n = rng.randint(2, upper)
        chosen = tuple(rng.sample(all_roles, n))
        result = extract_subteam(
            template,
            role_labels=chosen,
            pool=pool,
            name_hint="ablation",
        )
        if result is not None:
            return result
    return None


@dataclass(frozen=True, kw_only=True)
class CuratedTaskMapping:
    """How a single task maps to the canonical curated extraction.
    Caller-supplied — there's no global registry yet (the v1.2-m2
    LLM-as-template-picker will be that registry once it ships)."""

    task_id: str
    task_description: str
    template_name: str
    task_type: str  # one of the template's ExtractionHint.task_type values


def ablation_compare(
    mappings: list[CuratedTaskMapping],
    templates: list[CompanyTemplate],
    pool: list[TalentSeed],
    *,
    rng: random.Random | None = None,
) -> list[AblationRow]:
    """For each (task, curated_template, curated_task_type), produce
    one `AblationRow` containing the curated extraction plus both
    random baselines.

    `templates` is the population the random extractors sample from —
    typically `SEED_COMPANY_TEMPLATES` from `liquid_org.orgs.companies`.
    `mappings` are the tasks under test; the curated `template_name` /
    `task_type` must resolve to an existing template + hint, else the
    `curated` field is None for that row.

    Caller responsibility: feed the paired outcomes (after running
    each ExtractionResult through actual evaluation — see
    `judge_runner.py`) to
    `liquid_org.feedback.significance.paired_wilcoxon`.
    """
    sampler = rng if rng is not None else random.Random()
    template_by_name = {t.name: t for t in templates}
    rows: list[AblationRow] = []

    for m in mappings:
        curated: ExtractionResult | None = None
        template = template_by_name.get(m.template_name)
        if template is not None:
            curated = extract_subteam(
                template, task_type=m.task_type, pool=pool
            )

        random_hint = random_extraction(
            templates, pool, sampler, mode="random_template_hint"
        )
        random_roles = random_extraction(
            templates, pool, sampler, mode="random_template_roles"
        )

        rows.append(
            AblationRow(
                task_id=m.task_id,
                task_description=m.task_description,
                curated=curated,
                random_template_hint=random_hint,
                random_template_roles=random_roles,
            )
        )
    return rows


__all__ = [
    "AblationMode",
    "AblationRow",
    "CuratedTaskMapping",
    "ablation_compare",
    "random_extraction",
]
