"""liquid-org integrations: read-only adapters bridging liquid-org's scored
retrieval primitives to external tools.

B0 ships the first integration: a READ-ONLY ranking adapter for hermes-agent's
skill store (`~/.hermes/skills/**/SKILL.md`). hermes ranks skills by a dumb
alphabetical list and GCs by inactivity; this package reuses liquid-org's
signature matcher + a small outcome ledger to produce a SCORED ranking —
preview/report ONLY, with ZERO retention/prune/archive logic (Codex guardrail:
ranking is separated from retention until real per-skill evidence exists).

Public surface:
  - `SkillLedger`        — append-only per-skill outcome ledger (skill_ledger).
  - `HermesSkillRanker`  — read-only scan + rank adapter (hermes_skill_ranker).
"""

from __future__ import annotations

from liquid_org.integrations.hermes_skill_ranker import (
    HermesSkillRanker,
    RankedSkill,
    SkillEntry,
)
from liquid_org.integrations.skill_ablation import (
    AblationResult,
    run_paired_ablation,
)
from liquid_org.integrations.skill_ledger import SkillLedger, SkillOutcomeEvent

__all__ = [
    "AblationResult",
    "HermesSkillRanker",
    "RankedSkill",
    "SkillEntry",
    "SkillLedger",
    "SkillOutcomeEvent",
    "run_paired_ablation",
]
