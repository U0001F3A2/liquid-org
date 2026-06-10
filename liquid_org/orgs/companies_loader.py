"""v1.4-m8 — Load CompanyTemplate instances from a YAML catalog.

Per the v1.4 cleanup plan §m8: `liquid_org/orgs/companies.py` was
2,114 LOC of inlined Python dict literals — a data catalog
masquerading as code, ~10% of the entire `liquid_org/` LOC. The
catalog now lives at `references/data/company_templates.yaml`
(human-editable + diff-friendly) and this loader hydrates it into
the same frozen+kw_only dataclasses the rest of the system
already consumes.

Conservative-fail discipline (precedent: v0.9 + v1.0 M2.1):
schema violations raise `MalformedTemplateError` at module-import
time so a bad YAML doesn't ship as a silently-empty
SEED_COMPANY_TEMPLATES tuple. The 6+ tests under
`tests/test_companies_loader.py` exercise the error surface.

The public API the rest of the system uses
(`SEED_COMPANY_TEMPLATES`, `template_by_name`, the named template
constants `SMALL_INVESTMENT_BANK` etc.) is preserved verbatim in
`companies.py` — every existing call site continues to work.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from liquid_org.orgs.seeds import SeedEdge

# Resolve the default YAML path relative to the repo root. The
# loader can be pointed at a different path for tests; production
# always uses the default.
_PACKAGE_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_YAML_PATH = _PACKAGE_ROOT / "references" / "data" / "company_templates.yaml"


class MalformedTemplateError(ValueError):
    """Raised when the YAML schema doesn't match what the dataclasses
    expect. The message names the offending template + field so an
    operator can fix the YAML without re-deriving the schema."""


def _require(d: dict, key: str, *, where: str) -> Any:
    if key not in d:
        raise MalformedTemplateError(
            f"{where}: missing required field {key!r}; "
            f"got keys {sorted(d.keys())}"
        )
    return d[key]


def _build_role(raw: dict, *, where: str):
    # Late import keeps the loader importable even if companies.py
    # is mid-construction (m8 boot-order safety).
    from liquid_org.orgs.companies import CompanyRole

    return CompanyRole(
        label=_require(raw, "label", where=where),
        title=_require(raw, "title", where=where),
        responsibilities=_require(raw, "responsibilities", where=where),
        seniority=_require(raw, "seniority", where=where),
        talent_id_hint=_require(raw, "talent_id_hint", where=where),
    )


def _build_unit(raw: dict, *, where: str):
    from liquid_org.orgs.companies import CompanyUnit

    roles_raw = _require(raw, "roles", where=where)
    if not isinstance(roles_raw, list):
        raise MalformedTemplateError(
            f"{where}/roles: expected list, got {type(roles_raw).__name__}"
        )
    return CompanyUnit(
        label=_require(raw, "label", where=where),
        purpose=_require(raw, "purpose", where=where),
        roles=tuple(
            _build_role(r, where=f"{where}/roles[{i}]")
            for i, r in enumerate(roles_raw)
        ),
    )


def _build_edge(raw: dict, *, where: str) -> SeedEdge:
    return SeedEdge(
        src=_require(raw, "src", where=where),
        dst=_require(raw, "dst", where=where),
        pattern=_require(raw, "pattern", where=where),
    )


def _build_pattern(raw: dict, *, where: str):
    from liquid_org.orgs.companies import CommunicationPattern

    edges_raw = _require(raw, "edges", where=where)
    if not isinstance(edges_raw, list):
        raise MalformedTemplateError(
            f"{where}/edges: expected list, got {type(edges_raw).__name__}"
        )
    return CommunicationPattern(
        name=_require(raw, "name", where=where),
        description=_require(raw, "description", where=where),
        edges=tuple(
            _build_edge(e, where=f"{where}/edges[{i}]")
            for i, e in enumerate(edges_raw)
        ),
    )


def _build_hint(raw: dict, *, where: str):
    from liquid_org.orgs.companies import ExtractionHint

    # v1.4-m9.1 Fix #3 (Drift S1.2): `role_labels` and `pattern_names`
    # MUST be lists in YAML. Without the isinstance check, a YAML
    # bug like `role_labels: foo` (missing the `-` bullet that
    # signals a list) silently passes `tuple("foo")` →
    # `("f", "o", "o")` per-character corruption that surfaces
    # downstream as "unknown role 'f'" with no signal that the
    # YAML is malformed. Match the isinstance guard the
    # _build_unit / _build_template helpers already have.
    role_labels = _require(raw, "role_labels", where=where)
    if not isinstance(role_labels, list):
        raise MalformedTemplateError(
            f"{where}/role_labels: expected list, "
            f"got {type(role_labels).__name__}"
        )
    pattern_names = _require(raw, "pattern_names", where=where)
    if not isinstance(pattern_names, list):
        raise MalformedTemplateError(
            f"{where}/pattern_names: expected list, "
            f"got {type(pattern_names).__name__}"
        )
    return ExtractionHint(
        task_type=_require(raw, "task_type", where=where),
        role_labels=tuple(role_labels),
        pattern_names=tuple(pattern_names),
    )


def _build_template(raw: dict, *, where: str):
    from liquid_org.orgs.companies import CompanyTemplate

    units_raw = _require(raw, "units", where=where)
    patterns_raw = _require(raw, "communication_patterns", where=where)
    hints_raw = _require(raw, "extraction_hints", where=where)
    for label, value in (
        ("units", units_raw),
        ("communication_patterns", patterns_raw),
        ("extraction_hints", hints_raw),
    ):
        if not isinstance(value, list):
            raise MalformedTemplateError(
                f"{where}/{label}: expected list, got {type(value).__name__}"
            )
    return CompanyTemplate(
        name=_require(raw, "name", where=where),
        industry=_require(raw, "industry", where=where),
        why_interesting=_require(raw, "why_interesting", where=where),
        units=tuple(
            _build_unit(u, where=f"{where}/units[{i}]")
            for i, u in enumerate(units_raw)
        ),
        communication_patterns=tuple(
            _build_pattern(p, where=f"{where}/communication_patterns[{i}]")
            for i, p in enumerate(patterns_raw)
        ),
        extraction_hints=tuple(
            _build_hint(h, where=f"{where}/extraction_hints[{i}]")
            for i, h in enumerate(hints_raw)
        ),
        # v1.4-m9.1 Fix #3 (Rollback S1.1): require explicit
        # `version:` in the YAML. The default=1 fallback silently
        # buckets new templates as v1 even when their shape changed
        # — the operator MUST think about whether the change
        # invalidates historical bandit rows. Loud-fail on omission
        # forces the conversation.
        version=_require(raw, "version", where=where),
    )


def load_company_templates(
    path: Path | None = None,
) -> tuple:
    """Parse the YAML catalog at `path` (default
    `references/data/company_templates.yaml`) into a tuple of
    `CompanyTemplate` instances.

    Raises `MalformedTemplateError` on schema violation; raises
    `FileNotFoundError` if the YAML doesn't exist (which would
    almost always indicate the loader is being used outside the
    repo root). Both are loud-fail by design — silently returning
    an empty tuple would let downstream code think there are no
    templates, which would be a much harder bug to diagnose.
    """
    yaml_path = path or DEFAULT_YAML_PATH
    if not yaml_path.is_file():
        raise FileNotFoundError(
            f"company_templates YAML not found at {yaml_path!r}; "
            f"DEFAULT_YAML_PATH resolves relative to the package root "
            f"({_PACKAGE_ROOT!r})"
        )
    with yaml_path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    if not isinstance(raw, dict):
        raise MalformedTemplateError(
            f"{yaml_path}: expected top-level dict with 'templates' key; "
            f"got {type(raw).__name__}"
        )
    templates_raw = _require(raw, "templates", where=str(yaml_path))
    if not isinstance(templates_raw, list):
        raise MalformedTemplateError(
            f"{yaml_path}/templates: expected list, "
            f"got {type(templates_raw).__name__}"
        )
    return tuple(
        _build_template(t, where=f"templates[{i}]")
        for i, t in enumerate(templates_raw)
    )


__all__ = [
    "DEFAULT_YAML_PATH",
    "MalformedTemplateError",
    "load_company_templates",
]
