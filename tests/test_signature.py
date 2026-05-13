"""Signature extraction tests — fake LLM, schema validation."""

from __future__ import annotations

import json

import pytest

from liquid_org.composition.signature import extract_signature


class FakeLLM:
    def __init__(self, response: str) -> None:
        self.response = response

    def __call__(self, prompt: str, *, max_tokens: int = 2048) -> str:
        return self.response


def _ok_response(**overrides) -> str:
    base = {
        "embedding": "Refactor the authentication module for clarity.",
        "tool_requirements": ["pytest", "ruff"],
        "decision_depth": "multi-step",
        "output_modality": "code-patch",
    }
    base.update(overrides)
    return json.dumps(base)


def test_happy_path_returns_typed_signature():
    sig = extract_signature("Refactor auth/login.py", client=FakeLLM(_ok_response()))
    assert sig["decision_depth"] == "multi-step"
    assert sig["output_modality"] == "code-patch"
    assert "pytest" in sig["tool_requirements"]
    assert sig["embedding"].endswith(".")


def test_rejects_invalid_decision_depth():
    bad = _ok_response(decision_depth="ultra")
    with pytest.raises(ValueError, match="decision_depth"):
        extract_signature("x", client=FakeLLM(bad))


def test_rejects_invalid_output_modality():
    bad = _ok_response(output_modality="something-else")
    with pytest.raises(ValueError, match="output_modality"):
        extract_signature("x", client=FakeLLM(bad))


def test_rejects_missing_keys():
    partial = json.dumps({"embedding": "x", "tool_requirements": []})
    with pytest.raises(ValueError, match="missing"):
        extract_signature("x", client=FakeLLM(partial))


def test_rejects_empty_embedding():
    bad = _ok_response(embedding="   ")
    with pytest.raises(ValueError, match="embedding"):
        extract_signature("x", client=FakeLLM(bad))


def test_strips_markdown_fences():
    fenced = f"```json\n{_ok_response()}\n```"
    sig = extract_signature("x", client=FakeLLM(fenced))
    assert sig["decision_depth"] == "multi-step"
