"""Versioned prompts for v1.3-m4 promoter's talent-proposal gate.

Same contract as `liquid_org.eval.judge_prompts`,
`liquid_org.composition.picker_prompts`, etc.: once a prompt
version ships AND has buffer-row promotion_evidence with that
prompt_version stamp, the body is FROZEN. New version on any
change so historical promotion decisions stay attributable to
the prompt that produced them.

Why a separate registry from `judge_prompts`:

The v1.3-m5 adversarial review (3 reviewers — Goodhart S1.1 +
anti-overfit S1a + drift S1.2) flagged that `judge_diff` is
calibrated for CODE DIFFS — its prompt explicitly says "strict
reviewer of code diffs" with few-shots about argparse/CLI
changes. The promoter was feeding it `persona_prompt` strings
in the `diff` arg as if they were diffs, which is a calibration
violation that the `prompt_version="v3"` stamp papers over.

This module ships prompts calibrated for PERSONA QUALITY
gating: given a proposed persona + the failure trace excerpts
the inventor was clustering on, judge whether the persona is a
PLAUSIBLE FIT (not whether it's a "real diff").
"""

from __future__ import annotations

from liquid_org.feedback.promoter_prompts import v1

LATEST = "v1"

_REGISTRY: dict[str, str] = {
    "v1": v1.PROMPT,
}


def get_prompt(version: str) -> str:
    """Return the immutable prompt template for `version`.

    Raises `KeyError` on unknown versions — typo protection;
    silently falling back to LATEST would lose the provenance
    the versioning is designed to preserve."""
    if version not in _REGISTRY:
        available = ", ".join(sorted(_REGISTRY))
        raise KeyError(
            f"unknown promoter prompt version {version!r}; "
            f"available versions: {available}"
        )
    return _REGISTRY[version]


def available_versions() -> tuple[str, ...]:
    return tuple(sorted(_REGISTRY))


__all__ = ["LATEST", "available_versions", "get_prompt"]
