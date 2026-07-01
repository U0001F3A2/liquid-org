"""Tests for the A (shadow-observation) telemetry path + C-lite SKILL.md.

Proves, BY RUNNING:
  (a) record_shadow_observation writes a queryable telemetry event stamped with
      the distinct source "shadow-v1", carrying ranker_top1 / loaded_skill in
      its evidence payload.
  (b) SEPARATION / metric-laundering guard: rank() output is byte/score-IDENTICAL
      with vs without a pile of shadow events in the ledger — shadow events never
      affect ranking — AND the exclusion is BY SOURCE, not merely the mass gate
      (shadow rows whose summed confidence would clear min_effective_evidence are
      still ignored by query()).
  (c) the liquid-rank SKILL.md frontmatter parses (name + description) and the
      body contains the EXECUTE-the-CLI invocation; no engagement-specific
      coupling.

SYNTHETIC fixtures only — a tmp skills dir + tmp JSONL ledger. Nothing touches
the real ~/.hermes. The matcher LLM call is faked deterministically (offline).
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from liquid_org.integrations.hermes_skill_ranker import (
    HermesSkillRanker,
    _parse_frontmatter,
    parse_skill_file,
)
from liquid_org.integrations.skill_ledger import (
    SHADOW_OUTCOME_SOURCE,
    SkillLedger,
    canonical_task_key,
)

# Reuse the deterministic offline stand-ins + synthetic fixtures from the B0/B1
# test module so the ranker runs without an API key.
from tests.test_integrations.test_hermes_skill_ranker import (  # noqa: E402
    SKILLS,
    _FakeMatcherClient,
    _stub_signature_fn,
)


@pytest.fixture
def skills_dir(tmp_path):
    """A tmp ~/.hermes/skills-shaped tree: <skill>/SKILL.md per skill."""
    root = tmp_path / "skills"
    for name, (fm, body) in SKILLS.items():
        d = root / name
        d.mkdir(parents=True)
        (d / "SKILL.md").write_text(f"---\n{fm}---\n{body}", encoding="utf-8")
    return root


@pytest.fixture
def ledger_path(tmp_path):
    return tmp_path / "ledger.jsonl"


def _make_ranker(skills_dir, ledger=None, min_evidence=3):
    return HermesSkillRanker(
        skills_dir=skills_dir,
        ledger=ledger,
        min_evidence=min_evidence,
        signature_fn=_stub_signature_fn,
        match_client=_FakeMatcherClient(),
    )


# ---------------------------------------------------------------------------
# (a) shadow event is written and queryable under source "shadow-v1"
# ---------------------------------------------------------------------------
def test_record_shadow_observation_writes_queryable_event(ledger_path):
    led = SkillLedger(ledger_path)
    sig = _stub_signature_fn("migrate a sqlite database schema")
    ev = led.record_shadow_observation(
        task_signature=sig,
        ranker_top1="beta-migrate",
        loaded_skill="alpha-cleanup",
        outcome_score=None,
        content_hash="h1",
        evidence_ref="run-shadow-1",
    )
    # Stamped with the DISTINCT shadow source (not the causal/observed one).
    assert ev.outcome_source == SHADOW_OUTCOME_SOURCE
    # Confidence via the cap formula (observed + surfaced) -> tiny, <= 0.20.
    assert ev.attribution_confidence <= 0.20
    # The actually-loaded skill is the row's `skill` field.
    assert ev.skill == "alpha-cleanup"
    # task_signature stored canonically so a future scoped read could match.
    assert ev.task_signature == canonical_task_key(sig)
    # None outcome_score stays a valid float in the column...
    assert ev.outcome_score == 0.0
    # ...with the captured fields (incl. None-ness) in the evidence payload.
    payload = json.loads(ev.evidence_ref)
    assert payload["shadow"] is True
    assert payload["ranker_top1"] == "beta-migrate"
    assert payload["loaded_skill"] == "alpha-cleanup"
    assert payload["outcome_score"] is None

    # The row is actually queryable from disk (telemetry is persisted).
    rows = led._read_events()
    shadow_rows = [r for r in rows if r.get("outcome_source") == SHADOW_OUTCOME_SOURCE]
    assert len(shadow_rows) == 1
    assert shadow_rows[0]["skill"] == "alpha-cleanup"

    # A real (non-None) outcome_score is stored verbatim.
    ev2 = led.record_shadow_observation(
        task_signature=sig, ranker_top1="beta-migrate",
        loaded_skill="beta-migrate", outcome_score=0.7,
    )
    assert ev2.outcome_score == pytest.approx(0.7)
    assert json.loads(ev2.evidence_ref)["outcome_score"] == pytest.approx(0.7)


# ---------------------------------------------------------------------------
# (b) SEPARATION: shadow events NEVER affect rank() — byte/score identical
# ---------------------------------------------------------------------------
def test_shadow_never_affects_rank(skills_dir, ledger_path):
    """A pile of shadow events in the ledger leaves rank() output identical —
    per-skill combined_score AND ordering byte/score-equal. Even 200 of them."""
    task = "migrate a sqlite database schema safely"
    task_key = canonical_task_key(_stub_signature_fn(task))
    entry = parse_skill_file(skills_dir / "beta-migrate" / "SKILL.md")

    # Baseline ranking over an empty ledger.
    empty = SkillLedger(ledger_path)
    base_rank = _make_ranker(skills_dir, ledger=empty).rank(task)

    # Now flood the SAME ledger with shadow events for the top skill's name,
    # under this task's key + content hash (i.e. maximally "tempting" to leak).
    flooded_path = ledger_path.parent / "flooded.jsonl"
    flooded = SkillLedger(flooded_path)
    for i in range(200):
        flooded.record_shadow_observation(
            task_signature=_stub_signature_fn(task),
            ranker_top1="beta-migrate",
            loaded_skill="beta-migrate",
            outcome_score=1.0,
            content_hash=entry.content_hash,
            evidence_ref=f"shadow-{i}",
        )
    flooded_rank = _make_ranker(skills_dir, ledger=flooded).rank(task)

    # Identical ordering...
    assert [r.name for r in base_rank] == [r.name for r in flooded_rank]
    # ...and identical per-skill scores + used_outcome (no shadow leaked in).
    by_name_base = {r.name: r for r in base_rank}
    for r in flooded_rank:
        b = by_name_base[r.name]
        assert r.combined_score == b.combined_score
        assert r.skill_success_score == b.skill_success_score
        assert r.evidence_count == b.evidence_count
        assert r.used_outcome is False
    # Unused task_key kept for parity with the seeded-key form above.
    assert task_key


def test_shadow_excluded_by_source_not_just_mass(skills_dir, ledger_path):
    """The exclusion is BY SOURCE, independent of the mass gate: shadow events
    whose SUMMED confidence WOULD clear min_effective_evidence are still dropped
    by query() — it returns (None, 0, 0.0) for that skill."""
    task = "migrate a sqlite database schema safely"
    sig = _stub_signature_fn(task)
    task_key = canonical_task_key(sig)
    entry = parse_skill_file(skills_dir / "beta-migrate" / "SKILL.md")

    led = SkillLedger(ledger_path)
    # Give each shadow event a NON-ZERO capped confidence (residual_z=3.0 ->
    # observed*surfaced cap = 0.20*0.05 = 0.01 each). 150 of them sum to ~1.5,
    # well over min_effective_evidence=1.0 — so the MASS gate alone would NOT
    # exclude them. They must be dropped purely BY SOURCE.
    for i in range(150):
        led.record_shadow_observation(
            task_signature=sig,
            ranker_top1="beta-migrate",
            loaded_skill="beta-migrate",
            outcome_score=1.0,
            residual_z=3.0,
            content_hash=entry.content_hash,
            evidence_ref=f"s-{i}",
        )
    one_conf = led.record_shadow_observation(
        task_signature=sig, ranker_top1="beta-migrate", residual_z=3.0,
        loaded_skill="beta-migrate", content_hash=entry.content_hash,
    ).attribution_confidence
    # Sanity: each event carries real confidence, and the summed shadow mass
    # really would clear the gate if it were ever counted.
    assert one_conf > 0.0
    assert 150 * one_conf >= HermesSkillRanker.min_effective_evidence

    # query() drops them all BY SOURCE — no aggregate, no count, no mass.
    agg, n, mass = led.query(
        "beta-migrate", task_signature=task_key, content_hash=entry.content_hash
    )
    assert agg is None
    assert n == 0
    assert mass == 0.0

    # And the full ranker treats beta-migrate as having no outcome evidence.
    ranked = _make_ranker(skills_dir, ledger=led).rank(task)
    beta = next(r for r in ranked if r.name == "beta-migrate")
    assert beta.used_outcome is False
    assert beta.skill_success_score is None


# ---------------------------------------------------------------------------
# (c) liquid-rank SKILL.md frontmatter parses + EXECUTE-the-CLI instruction
# ---------------------------------------------------------------------------
def _skill_md_path() -> Path:
    # tests/test_integrations/ -> repo root -> skills/liquid-rank/SKILL.md
    return (
        Path(__file__).resolve().parents[2]
        / "skills"
        / "liquid-rank"
        / "SKILL.md"
    )


def test_liquid_rank_skill_frontmatter():
    path = _skill_md_path()
    assert path.exists(), f"missing SKILL.md at {path}"
    text = path.read_text(encoding="utf-8")

    # Parse via the ranker's own frontmatter parser (the one hermes effectively
    # uses to discover the skill).
    fm, body = _parse_frontmatter(text)
    assert fm.get("name") == "liquid-rank"
    assert fm.get("description")  # non-empty description present

    # parse_skill_file (the real discovery path) accepts it as a valid entry.
    entry = parse_skill_file(path)
    assert entry is not None
    assert entry.name == "liquid-rank"
    assert entry.description

    # Body must EXECUTE the CLI (the module invocation), not merely reference it.
    assert "python" in body
    assert "-m liquid_org.integrations.hermes_skill_ranker" in body

    # Framed as relevance ranking, opt-in — NOT learned quality / reward, NOT
    # default-automatic selection.
    low = (fm["description"] + body).lower()
    assert "relevance" in low
    assert "opt-in" in low or "opt in" in low
    assert "reward" in low  # explicitly disclaims reward
    assert "not" in low

    # No engagement-specific coupling: it must not hard-code a particular task,
    # client, or run name.
    assert "engagement" not in low
