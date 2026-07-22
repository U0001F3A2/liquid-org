"""Versioned prompts for `liquid_org.composition.picker`.

Once a prompt version ships AND has bandit posteriors built on its
picks, the prompt body is FROZEN. Any byte-level change ⇒ new
version number. The picker's pick for any given task is therefore
forever attributable to a specific, immutable prompt body — same
contract as `liquid_org.eval.judge_prompts` and
`liquid_org.tasks.v1.classifier_prompts`.

`LATEST` is the production default. Older versions stay importable
forever so a graph's pick can be re-derived under its original
prompt even after the default has moved on.

Usage:

    from liquid_org.composition.picker_prompts import LATEST, get_prompt
    template = get_prompt(LATEST)

`pick_templates(..., prompt_version=...)` is the only sanctioned
entry point in production code.
"""

from __future__ import annotations

from liquid_org.composition.picker_prompts import v1

LATEST = "v1"

_REGISTRY: dict[str, str] = {
    "v1": v1.PROMPT,
}


def get_prompt(version: str) -> str:
    """Return the immutable prompt template for `version`.

    Raises `KeyError` (loudly) on unknown versions — a typo in a
    `prompt_version=` kwarg should never silently fall back to
    LATEST because that would lose the provenance the versioning
    is designed to preserve.
    """
    if version not in _REGISTRY:
        available = ", ".join(sorted(_REGISTRY))
        raise KeyError(
            f"unknown picker prompt version {version!r}; "
            f"available versions: {available}"
        )
    return _REGISTRY[version]


def available_versions() -> tuple[str, ...]:
    """All known versions, sorted. Used by tests + diagnostic tooling."""
    return tuple(sorted(_REGISTRY))


__all__ = ["LATEST", "get_prompt", "available_versions"]
