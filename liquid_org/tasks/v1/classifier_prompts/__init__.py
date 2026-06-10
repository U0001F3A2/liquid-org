"""v1.0 M2 — versioned quality-classifier prompts.

Mirrors `liquid_org/eval/judge_prompts/` shape (which v0.9 M3-prep
established as the production pattern for evaluator prompts). Each
version's prompt body lives in its own `vN.py` so:

  - rolling the LATEST constant takes one line
  - old verdicts stay attributable to the exact prompt text that
    produced them (`ClassificationResult.prompt_version` field)
  - calibration runs can replay against a specific frozen prompt

Add a new version when the prompt body changes meaningfully — minor
typo fixes can ride the existing version, but rubric changes (new
criterion, weighting tweak) cut a new version.
"""

from __future__ import annotations


LATEST = "v1"

_REGISTRY: dict[str, str] = {}


def register(version: str, template: str) -> None:
    """Add a prompt body to the registry. Called by each `vN.py`
    module at import time."""
    _REGISTRY[version] = template


def get_prompt(version: str) -> str:
    """Return the prompt template for `version`. Raises KeyError
    on unknown versions so callers fail loudly instead of silently
    falling back to a different prompt."""
    if version not in _REGISTRY:
        raise KeyError(
            f"Unknown classifier prompt version {version!r}. "
            f"Known: {sorted(_REGISTRY)}"
        )
    return _REGISTRY[version]


# Eager import of every shipped version so the registry is fully
# populated by the time callers read LATEST. Add new imports here
# when a vN.py module ships.
from liquid_org.tasks.v1.classifier_prompts import v1  # noqa: E402, F401


__all__ = ["LATEST", "get_prompt", "register"]
