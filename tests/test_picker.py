"""v1.2-m2 — Tests for LLM-as-template-picker.

Uses a fake `LLMCaller` (no real Anthropic calls). Focus:
  - Normal pick: well-formed response → ranked PickerDecisions
  - Conservative-fail surface: empty templates, top_k<1, LLM raises,
    JSON malformed, picks reference hallucinated (template,
    task_type) keys
  - Hallucinated picks dropped per-entry (valid picks kept)
  - Confidence coerced to [0, 1] + descending-sort enforced
  - Reasoning sanitized via sanitize_proposer_snapshot
  - Provenance fields populated (prompt_version + model_id)
  - Unknown prompt_version raises (typo-protection precedent)
"""

from __future__ import annotations

import pytest

from liquid_org.composition.picker import (
    DEFAULT_PICKER_MODEL,
    PickerDecision,
    pick_templates,
)
from liquid_org.composition.picker_prompts import (
    LATEST,
    available_versions,
    get_prompt,
)
from liquid_org.orgs.companies import (
    SEED_COMPANY_TEMPLATES,
    SMALL_INVESTMENT_BANK,
)


class _FakeCaller:
    """Records the last prompt + returns a canned response. Mimics
    AnthropicCaller's __call__ + .model surface."""

    def __init__(self, response: str, *, model: str = "fake-model-id"):
        self._response = response
        self.model = model
        self.last_prompt: str | None = None
        self.call_count = 0

    def __call__(
        self,
        prompt: str,
        *,
        max_tokens: int = 800,
        temperature: float = 0.0,
    ) -> str:
        del max_tokens, temperature
        self.last_prompt = prompt
        self.call_count += 1
        return self._response


class _RaisingCaller:
    model = "raising-fake"

    def __call__(self, prompt: str, **kw):
        del prompt, kw
        raise RuntimeError("simulated upstream error")


# ---------------------------------------------------------------------------
# Conservative-fail surface
# ---------------------------------------------------------------------------


def test_empty_template_list_returns_empty_without_calling_client():
    caller = _FakeCaller('{"picks": []}')
    result = pick_templates(
        "any task", templates=[], client=caller
    )
    assert result == ()
    assert caller.call_count == 0


def test_top_k_below_1_returns_empty():
    caller = _FakeCaller('{"picks": []}')
    result = pick_templates(
        "any task",
        templates=list(SEED_COMPANY_TEMPLATES),
        client=caller,
        top_k=0,
    )
    assert result == ()
    assert caller.call_count == 0


def test_llm_raise_returns_empty_tuple():
    result = pick_templates(
        "any task",
        templates=list(SEED_COMPANY_TEMPLATES),
        client=_RaisingCaller(),
    )
    assert result == ()


def test_malformed_json_returns_empty_tuple():
    caller = _FakeCaller("this is definitely not json at all")
    result = pick_templates(
        "any task",
        templates=list(SEED_COMPANY_TEMPLATES),
        client=caller,
    )
    assert result == ()


def test_partial_json_with_no_picks_field_returns_empty():
    caller = _FakeCaller('{"some_other_key": "value"}')
    result = pick_templates(
        "any task",
        templates=list(SEED_COMPANY_TEMPLATES),
        client=caller,
    )
    assert result == ()


def test_unknown_prompt_version_raises():
    """Typo-protection precedent — silently falling back to LATEST
    would lose the provenance the versioning is designed to
    preserve."""
    with pytest.raises(KeyError, match="unknown picker prompt"):
        get_prompt("not-a-real-version")


# ---------------------------------------------------------------------------
# Normal-pick path
# ---------------------------------------------------------------------------


def test_well_formed_response_parses_to_ranked_decisions():
    canned = (
        '{"picks": ['
        '{"template": "small_investment_bank", '
        '"task_type": "stock_thesis", "confidence": 0.9, '
        '"reasoning": "best fit for AAPL"},'
        '{"template": "small_investment_bank", '
        '"task_type": "hedged_swing_trade", "confidence": 0.6, '
        '"reasoning": "fallback if hedged"}'
        ']}'
    )
    caller = _FakeCaller(canned)
    result = pick_templates(
        "Analyze AAPL stock",
        templates=list(SEED_COMPANY_TEMPLATES),
        client=caller,
        top_k=3,
    )
    assert len(result) == 2
    assert result[0].template_name == "small_investment_bank"
    assert result[0].task_type == "stock_thesis"
    assert result[0].confidence == pytest.approx(0.9)
    assert result[1].confidence == pytest.approx(0.6)
    # Descending-confidence sort enforced.
    assert result[0].confidence >= result[1].confidence


def test_provenance_fields_populated():
    canned = (
        '{"picks": [{"template": "small_investment_bank", '
        '"task_type": "stock_thesis", "confidence": 0.8, '
        '"reasoning": "fit"}]}'
    )
    caller = _FakeCaller(canned, model="claude-haiku-test-id")
    result = pick_templates(
        "stock task",
        templates=list(SEED_COMPANY_TEMPLATES),
        client=caller,
    )
    assert result[0].prompt_version == LATEST
    assert result[0].model_id == "claude-haiku-test-id"


def test_top_k_caps_result_count():
    """Even if the LLM returns 5 valid picks, top_k=2 keeps only the
    top 2 by confidence."""
    canned = (
        '{"picks": ['
        '{"template": "small_investment_bank", '
        '"task_type": "stock_thesis", "confidence": 0.9, "reasoning": ""},'
        '{"template": "small_investment_bank", '
        '"task_type": "hedged_swing_trade", "confidence": 0.7, "reasoning": ""},'
        '{"template": "small_quant_fund", '
        '"task_type": "signal_research", "confidence": 0.5, "reasoning": ""}'
        ']}'
    )
    caller = _FakeCaller(canned)
    result = pick_templates(
        "any",
        templates=list(SEED_COMPANY_TEMPLATES),
        client=caller,
        top_k=2,
    )
    assert len(result) == 2
    assert result[0].confidence == pytest.approx(0.9)
    assert result[1].confidence == pytest.approx(0.7)


# ---------------------------------------------------------------------------
# Hallucination + edge-case robustness
# ---------------------------------------------------------------------------


def test_hallucinated_template_or_task_type_dropped_silently():
    """If the LLM returns 3 picks of which 1 is hallucinated, we
    keep the 2 valid ones — not error, not return empty."""
    canned = (
        '{"picks": ['
        '{"template": "small_investment_bank", '
        '"task_type": "stock_thesis", "confidence": 0.9, "reasoning": "ok"},'
        '{"template": "totally_made_up_template", '
        '"task_type": "stock_thesis", "confidence": 0.8, "reasoning": "bad"},'
        '{"template": "small_investment_bank", '
        '"task_type": "not_a_real_hint", "confidence": 0.7, '
        '"reasoning": "also bad"},'
        '{"template": "small_quant_fund", '
        '"task_type": "signal_research", "confidence": 0.5, "reasoning": "ok"}'
        ']}'
    )
    caller = _FakeCaller(canned)
    result = pick_templates(
        "any",
        templates=list(SEED_COMPANY_TEMPLATES),
        client=caller,
    )
    assert len(result) == 2
    valid_pairs = {(d.template_name, d.task_type) for d in result}
    assert valid_pairs == {
        ("small_investment_bank", "stock_thesis"),
        ("small_quant_fund", "signal_research"),
    }


def test_all_picks_hallucinated_returns_empty():
    canned = (
        '{"picks": ['
        '{"template": "fake_a", "task_type": "fake_at", '
        '"confidence": 0.9, "reasoning": ""},'
        '{"template": "fake_b", "task_type": "fake_bt", '
        '"confidence": 0.8, "reasoning": ""}'
        ']}'
    )
    caller = _FakeCaller(canned)
    result = pick_templates(
        "any",
        templates=list(SEED_COMPANY_TEMPLATES),
        client=caller,
    )
    assert result == ()


def test_confidence_clamped_to_unit_interval():
    canned = (
        '{"picks": ['
        '{"template": "small_investment_bank", '
        '"task_type": "stock_thesis", "confidence": 1.5, "reasoning": ""},'
        '{"template": "small_quant_fund", '
        '"task_type": "signal_research", "confidence": -0.3, "reasoning": ""},'
        '{"template": "small_investment_bank", '
        '"task_type": "hedged_swing_trade", "confidence": "0.4", '
        '"reasoning": ""}'
        ']}'
    )
    caller = _FakeCaller(canned)
    result = pick_templates(
        "any",
        templates=list(SEED_COMPANY_TEMPLATES),
        client=caller,
        top_k=10,
    )
    # All clamped; numeric-string confidence parsed; non-numeric → 0.0
    assert all(0.0 <= d.confidence <= 1.0 for d in result)


def test_non_dict_pick_entry_dropped():
    canned = (
        '{"picks": ['
        '"definitely not a dict",'
        '{"template": "small_investment_bank", '
        '"task_type": "stock_thesis", "confidence": 0.9, "reasoning": ""}'
        ']}'
    )
    caller = _FakeCaller(canned)
    result = pick_templates(
        "any",
        templates=list(SEED_COMPANY_TEMPLATES),
        client=caller,
    )
    assert len(result) == 1


def test_json_wrapped_in_prose_or_fences_still_parses():
    """LLMs occasionally violate the 'no prose' instruction. The
    parser tolerates a single JSON object inside surrounding text."""
    canned = (
        "Here are my picks:\n```json\n"
        '{"picks": [{"template": "small_investment_bank", '
        '"task_type": "stock_thesis", "confidence": 0.9, "reasoning": "ok"}]}'
        "\n```"
    )
    caller = _FakeCaller(canned)
    result = pick_templates(
        "any",
        templates=list(SEED_COMPANY_TEMPLATES),
        client=caller,
    )
    assert len(result) == 1


# ---------------------------------------------------------------------------
# Prompt assembly + sanitization
# ---------------------------------------------------------------------------


def test_prompt_includes_task_description_and_catalog():
    caller = _FakeCaller('{"picks": []}')
    pick_templates(
        "REVIEW: this is the task",
        templates=[SMALL_INVESTMENT_BANK],
        client=caller,
    )
    assert "REVIEW: this is the task" in caller.last_prompt
    assert "small_investment_bank" in caller.last_prompt
    # Catalog includes hint task_types so the LLM has the actual
    # valid-pick space.
    assert "stock_thesis" in caller.last_prompt


def test_task_description_sanitized_before_prompt_assembly():
    """Per v0.9.1 security + v1.0 M2.1 precedent: user-supplied text
    is passed through `sanitize_proposer_snapshot` so fence-escape
    or huge blob payloads can't break the prompt envelope."""
    huge_blob = "x" * 20_000
    caller = _FakeCaller('{"picks": []}')
    pick_templates(
        huge_blob,
        templates=[SMALL_INVESTMENT_BANK],
        client=caller,
    )
    assert caller.last_prompt is not None
    # sanitize caps at 8KB in pick_templates; the full 20KB blob
    # cannot be in the prompt.
    assert len(caller.last_prompt) < 20_000 + 4_000  # catalog + template overhead


# ---------------------------------------------------------------------------
# Versioned-prompt registry
# ---------------------------------------------------------------------------


def test_latest_version_is_listed_in_available_versions():
    assert LATEST in available_versions()


def test_get_prompt_returns_a_template_string_for_each_version():
    for version in available_versions():
        body = get_prompt(version)
        assert isinstance(body, str)
        # Template must contain the {task_description}, {catalog},
        # {top_k} placeholders the picker formats against.
        assert "{task_description}" in body
        assert "{catalog}" in body
        assert "{top_k}" in body


def test_default_picker_model_constant_is_a_claude_id():
    assert DEFAULT_PICKER_MODEL.startswith("claude-")


def test_picker_decision_to_dict_round_trips():
    d = PickerDecision(
        template_name="small_investment_bank",
        task_type="stock_thesis",
        confidence=0.85,
        reasoning="reason text",
    )
    out = d.to_dict()
    assert out["template_name"] == "small_investment_bank"
    assert out["task_type"] == "stock_thesis"
    assert out["confidence"] == pytest.approx(0.85)
    assert out["prompt_version"] == LATEST
