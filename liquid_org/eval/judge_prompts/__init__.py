"""Versioned prompts for `liquid_org.eval.judge`.

**The contract: once a prompt version ships AND has a calibration result
on file, the prompt body is FROZEN. New few-shots, new instructions, or
any byte-level change ⇒ new version number.** The judge verdict for any
given diff is therefore forever attributable to a specific, immutable
prompt body, which is what makes re-calibration and historical
comparison meaningful.

`LATEST` is the production default. Older versions stay importable
forever so we can re-run a graph's judge under its original prompt
even after the default has moved on. See `README.md` for the full
contract.

Usage:

    from liquid_org.eval.judge_prompts import LATEST, get_prompt
    template = get_prompt(LATEST)              # current production prompt
    template_v1 = get_prompt("v1")             # frozen calibrated prompt

`judge_diff(..., prompt_version=...)` is the only sanctioned entry
point in production code; tests and scripts may import `get_prompt`
directly.
"""

from __future__ import annotations

from liquid_org.eval.judge_prompts import v1, v2, v3, v4, v5

# v4 is the current production default. v1/v2/v3 stay available for
# replay / auditing. v4 adds two examples (REAL + FAKE bug-fix shape)
# on top of v3 to close the calibration-vs-deployment mismatch caught
# by the v0.9 M2 adversarial review (#3 drift): v3's 6 few-shots are
# all extract-helper or CLI-flag — zero bug-fix examples. v0.9 M3's
# grader will gate real-repo bug-fix patches; uncalibrated verdicts
# on that traffic class were a HIGH-priority finding.
#
# v1.5 GOODHART-3 (opt-in): v5 = v4 + Examples 9 + 10 anchoring the
# vacuous-diff attack class (whitespace-only / comment-only / pure-
# deletion). LATEST stays at v4 because v5 is uncalibrated; the
# load-bearing defense is the grader-side `diff_has_executable_content`
# gate inside `liquid_org.orchestration.self_mod`. Operators (or replay
# / audit tooling) who want the v5 few-shots pass `prompt_version="v5"`
# explicitly to `judge_diff`.
LATEST = "v4"

_REGISTRY: dict[str, str] = {
    "v1": v1.PROMPT,
    "v2": v2.PROMPT,
    "v3": v3.PROMPT,
    "v4": v4.PROMPT,
    "v5": v5.PROMPT,
}


def get_prompt(version: str) -> str:
    """Return the immutable prompt template for `version`.

    Raises `KeyError` (loudly) on unknown versions — a typo in a
    `prompt_version=` kwarg should never silently fall back to LATEST
    because that would lose the provenance the versioning is designed
    to preserve.
    """
    if version not in _REGISTRY:
        available = ", ".join(sorted(_REGISTRY))
        raise KeyError(
            f"unknown judge prompt version {version!r}; "
            f"available versions: {available}"
        )
    return _REGISTRY[version]


def available_versions() -> tuple[str, ...]:
    """All known versions, sorted. Used by tests + diagnostic tooling."""
    return tuple(sorted(_REGISTRY))


__all__ = ["LATEST", "get_prompt", "available_versions"]
