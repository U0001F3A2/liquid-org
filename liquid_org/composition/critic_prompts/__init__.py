"""Versioned prompts for the PROPOSAL CRITIC (`proposal_critic.py`).

This is a SEPARATE version namespace from the judge
(`liquid_org.eval.judge_prompts`). The two evaluators ask different
questions at different points in the pipeline:

  - the JUDGE inspects a realized diff AFTER composition + run ("did this
    code actually change behavior?") and FAILS CLOSED (refuse on error);
  - the CRITIC inspects a PROPOSAL BEFORE composition ("is this mutation
    worth the compute?") and FAILS OPEN (pass-through on error, so a
    critic outage never starves the mutation pipeline).

Same immutability contract as the judge registry: **once a prompt
version ships, its body is FROZEN. New few-shots / wording / any
byte-level change ⇒ new version number.** Every critique is forever
attributable to a specific, immutable prompt body.

`LATEST` is the production default. Older versions stay importable
forever for replay / audit.

Usage:

    from liquid_org.composition.critic_prompts import LATEST, get_critic_prompt
    template = get_critic_prompt(LATEST)         # current production prompt
    template_v1 = get_critic_prompt("v1")        # frozen prompt

`critique_proposal(..., prompt_version=...)` is the sanctioned entry
point in production code; tests and scripts may import
`get_critic_prompt` directly.
"""

from __future__ import annotations

from liquid_org.composition.critic_prompts import v1

# v1 is the current (and only) production critic prompt. Future versions
# stay importable for replay / auditing once they ship.
LATEST = "v1"

_REGISTRY: dict[str, str] = {
    "v1": v1.PROMPT,
}


def get_critic_prompt(version: str) -> str:
    """Return the immutable critic-prompt template for `version`.

    Raises `KeyError` (loudly) on unknown versions — a typo in a
    `prompt_version=` kwarg should never silently fall back to LATEST,
    because that would lose the provenance the versioning preserves.
    Mirrors `liquid_org.eval.judge_prompts.get_prompt`.
    """
    if version not in _REGISTRY:
        available = ", ".join(sorted(_REGISTRY))
        raise KeyError(
            f"unknown critic prompt version {version!r}; "
            f"available versions: {available}"
        )
    return _REGISTRY[version]


def available_versions() -> tuple[str, ...]:
    """All known versions, sorted. Used by tests + diagnostic tooling."""
    return tuple(sorted(_REGISTRY))


__all__ = ["LATEST", "get_critic_prompt", "available_versions"]
