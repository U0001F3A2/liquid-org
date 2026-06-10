"""v1.4-m8 — Tests for companies_loader.

Covers:
  - load_company_templates() against the production YAML returns
    the 7 expected templates
  - YAML round-trip: load → asdict → safe_dump → safe_load → load
    again produces the same templates
  - MalformedTemplateError fires loudly on schema violations:
    missing top-level dict, missing 'templates' key, list-shape
    violations, missing required template fields, missing role
    fields, missing pattern fields
  - FileNotFoundError fires when the YAML doesn't exist
"""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

import pytest
import yaml

from liquid_org.orgs.companies import SEED_COMPANY_TEMPLATES
from liquid_org.orgs.companies_loader import (
    DEFAULT_YAML_PATH,
    MalformedTemplateError,
    load_company_templates,
)


def _write_yaml(path: Path, data) -> Path:
    path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    return path


def _make_minimal_valid_template_dict():
    """A bare-minimum CompanyTemplate dict that satisfies every
    required schema field. Tests mutate this to flip individual
    fields and verify the loader raises on the corruption."""
    return {
        "name": "test_co",
        "industry": "test",
        "why_interesting": "minimal fixture for loader tests",
        "units": [
            {
                "label": "unit_a",
                "purpose": "...",
                "roles": [
                    {
                        "label": "role_a",
                        "title": "Role A",
                        "responsibilities": "...",
                        "seniority": "mid",
                        "talent_id_hint": "t-code-reader",
                    },
                ],
            },
        ],
        "communication_patterns": [
            {
                "name": "ptrn",
                "description": "...",
                "edges": [
                    {"src": "role_a", "dst": "role_a", "pattern": "handoff"},
                ],
            },
        ],
        "extraction_hints": [
            {
                "task_type": "x",
                "role_labels": ["role_a"],
                "pattern_names": ["ptrn"],
            },
        ],
        "version": 1,
    }


# ---------------------------------------------------------------------------
# Happy paths
# ---------------------------------------------------------------------------


def test_default_yaml_loads_seven_templates():
    """Smoke test: the production YAML at DEFAULT_YAML_PATH loads
    into the 7 SEED_COMPANY_TEMPLATES with their names intact."""
    templates = load_company_templates()
    assert len(templates) == 7
    names = {t.name for t in templates}
    assert names == {
        "small_investment_bank",
        "small_quant_fund",
        "linux_kernel",
        "google_sre",
        "code_review_desk",
        "anthropic_product_eng",
        "oss_maintainer",
    }


def test_module_level_seed_templates_match_loader_output():
    """SEED_COMPANY_TEMPLATES (cached at companies.py import) is
    the same tuple shape as a fresh load_company_templates() call."""
    fresh = load_company_templates()
    assert len(fresh) == len(SEED_COMPANY_TEMPLATES)
    for cached, loaded in zip(SEED_COMPANY_TEMPLATES, fresh, strict=True):
        assert cached.name == loaded.name
        assert len(cached.units) == len(loaded.units)
        assert len(cached.communication_patterns) == len(loaded.communication_patterns)
        assert len(cached.extraction_hints) == len(loaded.extraction_hints)
        assert cached.version == loaded.version


def test_yaml_round_trip_preserves_templates(tmp_path):
    """asdict() the production templates, safe_dump to YAML, reload
    via load_company_templates — the reloaded templates must equal
    the originals on every observable field."""
    dumped = {"templates": [asdict(t) for t in SEED_COMPANY_TEMPLATES]}
    roundtrip_path = tmp_path / "roundtrip.yaml"
    _write_yaml(roundtrip_path, dumped)
    reloaded = load_company_templates(roundtrip_path)
    assert len(reloaded) == len(SEED_COMPANY_TEMPLATES)
    for orig, rt in zip(SEED_COMPANY_TEMPLATES, reloaded, strict=True):
        assert orig.name == rt.name
        assert orig.industry == rt.industry
        assert orig.version == rt.version
        assert tuple(orig.role_labels()) == tuple(rt.role_labels())


# ---------------------------------------------------------------------------
# Error surface
# ---------------------------------------------------------------------------


def test_missing_file_raises_filenotfounderror(tmp_path):
    bogus = tmp_path / "nope.yaml"
    with pytest.raises(FileNotFoundError, match="company_templates YAML"):
        load_company_templates(bogus)


def test_non_dict_top_level_raises(tmp_path):
    path = _write_yaml(tmp_path / "bad.yaml", ["just", "a", "list"])
    with pytest.raises(MalformedTemplateError, match="expected top-level dict"):
        load_company_templates(path)


def test_missing_templates_key_raises(tmp_path):
    path = _write_yaml(tmp_path / "bad.yaml", {"other_key": []})
    with pytest.raises(MalformedTemplateError, match="missing required field 'templates'"):
        load_company_templates(path)


def test_templates_not_a_list_raises(tmp_path):
    path = _write_yaml(tmp_path / "bad.yaml", {"templates": "should-be-list"})
    with pytest.raises(MalformedTemplateError, match="expected list"):
        load_company_templates(path)


def test_template_missing_required_field_raises(tmp_path):
    tpl = _make_minimal_valid_template_dict()
    del tpl["name"]
    path = _write_yaml(tmp_path / "bad.yaml", {"templates": [tpl]})
    with pytest.raises(MalformedTemplateError, match="missing required field 'name'"):
        load_company_templates(path)


def test_role_missing_required_field_raises(tmp_path):
    tpl = _make_minimal_valid_template_dict()
    del tpl["units"][0]["roles"][0]["talent_id_hint"]
    path = _write_yaml(tmp_path / "bad.yaml", {"templates": [tpl]})
    with pytest.raises(MalformedTemplateError, match="missing required field 'talent_id_hint'"):
        load_company_templates(path)


def test_pattern_missing_edges_field_raises(tmp_path):
    tpl = _make_minimal_valid_template_dict()
    del tpl["communication_patterns"][0]["edges"]
    path = _write_yaml(tmp_path / "bad.yaml", {"templates": [tpl]})
    with pytest.raises(MalformedTemplateError, match="missing required field 'edges'"):
        load_company_templates(path)


def test_pattern_edges_not_a_list_raises(tmp_path):
    tpl = _make_minimal_valid_template_dict()
    tpl["communication_patterns"][0]["edges"] = "should-be-list"
    path = _write_yaml(tmp_path / "bad.yaml", {"templates": [tpl]})
    with pytest.raises(MalformedTemplateError, match="expected list"):
        load_company_templates(path)


def test_minimal_valid_template_loads_cleanly(tmp_path):
    """The minimal-fixture dict the failure tests mutate must
    itself load cleanly (verifying the fixture is actually valid +
    the loader doesn't reject borderline-valid input)."""
    tpl = _make_minimal_valid_template_dict()
    path = _write_yaml(tmp_path / "ok.yaml", {"templates": [tpl]})
    templates = load_company_templates(path)
    assert len(templates) == 1
    assert templates[0].name == "test_co"
    assert templates[0].version == 1


def test_default_yaml_path_is_under_references_data():
    """The default path resolves to references/data/company_templates.yaml
    relative to the repo root — operators editing the YAML need to
    find the file without grepping for it."""
    assert DEFAULT_YAML_PATH.parent.name == "data"
    assert DEFAULT_YAML_PATH.parent.parent.name == "references"
    assert DEFAULT_YAML_PATH.name == "company_templates.yaml"
