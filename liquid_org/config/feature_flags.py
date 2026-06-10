"""Runtime feature-flags read from env vars.

Used to gate fresh composition paths (v1.2 extractor → orchestrator
wiring) so they can be disabled at runtime WITHOUT a code revert
when production observations go sideways. Flags default to OFF —
opting in is an explicit env-var set, not a deployment surprise.

Why a separate module: keeps the env-var keys in ONE place
(searchable, documentable, refusable to silently rename), and lets
test harnesses use `monkeypatch.setenv(...)` against the canonical
key without importing the consuming module.

Convention: every flag has the prefix `LIQUID_`, parses 'truthy'
case-insensitively as in `{1, true, yes, on}`, and ships with a
boolean default in this file.
"""

from __future__ import annotations

import os

_TRUTHY = frozenset({"1", "true", "yes", "on"})


def _parse(value: str | None, *, default: bool) -> bool:
    if value is None:
        return default
    return value.strip().lower() in _TRUTHY


# v1.2 — when False, the orchestrator's `_fetch_candidates` MUST
# NOT invoke `extract_subteam`; the composer falls through to
# bandit + mutator paths only. Default OFF until the v1.2-m1.1
# fix bundle + independence-eval signals clear (see
# `references/v1_2_adversarial_review_synthesis.md` strategy B).
EXTRACTOR_ENABLED_ENV = "LIQUID_V1_2_EXTRACTOR_ENABLED"


def extractor_enabled() -> bool:
    return _parse(os.environ.get(EXTRACTOR_ENABLED_ENV), default=False)


# v1.5 (self-dev) — RESERVED. The empirical-apply driver
# (composition/topology_apply.empirical_apply) is built + tested but
# NOT yet wired into approve_review_pending_topology, so this flag
# currently gates nothing. When the wiring lands (deferred — needs a
# live grader-backed evaluator), True will mean: approving a topology
# suggestion applies it to a base topology, RUNS + EVALUATES the
# mutant, and keeps it only if it beats a paired baseline. Until then,
# topology approval stays a status-only transition. Default OFF.
TOPOLOGY_APPLY_ENABLED_ENV = "LIQUID_V1_5_TOPOLOGY_APPLY_ENABLED"


def topology_apply_enabled() -> bool:
    return _parse(os.environ.get(TOPOLOGY_APPLY_ENABLED_ENV), default=False)


__all__ = [
    "EXTRACTOR_ENABLED_ENV",
    "TOPOLOGY_APPLY_ENABLED_ENV",
    "extractor_enabled",
    "topology_apply_enabled",
]
