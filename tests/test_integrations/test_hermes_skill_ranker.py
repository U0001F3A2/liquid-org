"""Tests for the B0 hermes skill ranking adapter + outcome ledger.

SYNTHETIC fixtures only — a tmp skills dir with 3 fake SKILL.md files and a
seeded JSONL ledger. NOTHING here touches the real ~/.hermes.

The matcher (`match_signature`) is an LLM call; we inject a deterministic fake
`LLMCaller` (`_FakeMatcherClient`) that scores candidates by token overlap and
emits the exact `{"rankings": [...]}` JSON the matcher parses — so every
acceptance criterion runs offline with no API key.

Acceptance criteria proven by running:
  (a) a task matching skill X, with seeded successful outcome events for X,
      ranks X ABOVE pure alphabetical order.
  (b) the adapter refuses to score a stale/missing skill path (skips it, no
      exception).
  (c) below the min_evidence threshold, ranking falls back to
      signature+similarity (the outcome score does NOT dominate).
"""

from __future__ import annotations

import json

import pytest

from liquid_org.integrations.hermes_skill_ranker import (
    HermesSkillRanker,
    parse_skill_file,
)
from liquid_org.integrations.skill_ledger import (
    OBSERVED_OUTCOME_SOURCE,
    SkillLedger,
    SkillOutcomeEvent,
    attribution_confidence,
    canonical_task_key,
)


# ---------------------------------------------------------------------------
# Deterministic offline stand-ins for the LLM collaborators
# ---------------------------------------------------------------------------
def _stub_signature_fn(task: str, *, client=None):
    """Deterministic TaskSignature inference — no LLM, no network."""
    return {
        "embedding": task,
        "tool_requirements": [],
        "decision_depth": "one-shot",
        "output_modality": "report",
    }


class _FakeMatcherClient:
    """A fake LLMCaller for `match_signature`.

    `match_signature` builds a prompt embedding the target + candidates as JSON
    and expects strict `{"rankings": [...]}` back. We parse the candidate
    graph_ids + their embedding text out of the prompt and score each by
    token-overlap with the target embedding, returning the matcher's schema.
    Deterministic and offline."""

    def _tokens(self, s: str) -> set[str]:
        return {t for t in "".join(c if c.isalnum() else " " for c in s.lower()).split()}

    def __call__(self, prompt: str, *, max_tokens: int = 2048, temperature=None) -> str:
        # The prompt contains the TARGET json and one json block per candidate.
        # Extract target embedding (first "embedding": "...") and each
        # candidate's graph_id + embedding from its json head.
        import re

        target_m = re.search(r'"embedding":\s*"([^"]*)"', prompt)
        target_tokens = self._tokens(target_m.group(1) if target_m else "")

        rankings = []
        # Each candidate head is a json object with graph_id + signature.embedding.
        for block in re.finditer(
            r'"graph_id":\s*"([^"]+)".*?"embedding":\s*"([^"]*)"',
            prompt,
            re.DOTALL,
        ):
            gid, emb = block.group(1), block.group(2)
            cand_tokens = self._tokens(emb)
            inter = target_tokens & cand_tokens
            union = target_tokens | cand_tokens
            score = (len(inter) / len(union)) if union else 0.0
            rankings.append({"graph_id": gid, "score": round(score, 4), "reasoning": "stub"})

        rankings.sort(key=lambda r: -r["score"])
        return json.dumps({"rankings": rankings})


# ---------------------------------------------------------------------------
# Synthetic fixtures
# ---------------------------------------------------------------------------
SKILLS = {
    "alpha-cleanup": (
        "name: alpha-cleanup\n"
        "description: tidy temporary files and prune logs\n",
        "Removes scratch files. Nothing about databases here.\n",
    ),
    "beta-migrate": (
        "name: beta-migrate\n"
        "description: migrate a sqlite database schema safely\n",
        "Handles sqlite database schema migration with rollback.\n",
    ),
    "gamma-report": (
        "name: gamma-report\n"
        "description: write a status report from metrics\n",
        "Generates a markdown status report.\n",
    ),
}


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
# Ledger unit behavior
# ---------------------------------------------------------------------------
def test_ledger_append_and_confidence_weighted_query(ledger_path):
    led = SkillLedger(ledger_path)
    led.append(
        SkillOutcomeEvent(
            skill="beta-migrate",
            content_hash="h1",
            task_signature=None,
            loaded_skill=True,
            outcome_score=1.0,
            outcome_source="org-outcome",
            attribution_confidence=1.0,
            ts=1.0,
            evidence_ref="run-1",
        )
    )
    # Keyword-style append (terse seeding).
    led.append(skill="beta-migrate", content_hash="h1", outcome_score=0.0,
               attribution_confidence=1.0)
    agg, n, total_conf = led.query("beta-migrate", content_hash="h1")
    assert n == 2
    assert total_conf == pytest.approx(2.0)  # confidence mass = 1.0 + 1.0
    # Weighted mean of 1.0 and 0.0 is 0.5, SHRUNK by mass/(mass+k) = 2/(2+1).
    assert agg == pytest.approx(0.5 * (2.0 / 3.0))


def test_ledger_query_no_evidence_is_none_not_zero(ledger_path):
    led = SkillLedger(ledger_path)
    agg, n, total_conf = led.query("never-seen")
    assert agg is None  # None == "no data", distinct from a real 0.0 average
    assert n == 0
    assert total_conf == 0.0


def test_ledger_skips_unloaded_and_zero_confidence(ledger_path):
    led = SkillLedger(ledger_path)
    led.append(skill="x", outcome_score=1.0, loaded_skill=False, attribution_confidence=1.0)
    led.append(skill="x", outcome_score=1.0, loaded_skill=True, attribution_confidence=0.0)
    agg, n, total_conf = led.query("x")
    # neither event is admissible evidence -> no aggregate, no mass
    assert agg is None and n == 0 and total_conf == 0.0


def test_ledger_low_confidence_downweights(ledger_path):
    led = SkillLedger(ledger_path)
    # One strong-positive low-confidence event + one neutral high-confidence one.
    led.append(skill="x", outcome_score=1.0, attribution_confidence=0.1)
    led.append(skill="x", outcome_score=0.0, attribution_confidence=1.0)
    agg, n, total_conf = led.query("x")
    assert n == 2
    assert total_conf == pytest.approx(1.1)  # confidence mass
    # Weighted mean = (0.1*1 + 1.0*0) / 1.1 ~= 0.0909 (the low-conf 1.0 cannot
    # dominate), THEN shrunk by mass/(mass+k) = 1.1/(1.1+1.0).
    assert agg == pytest.approx((0.1 / 1.1) * (1.1 / 2.1))


# ---------------------------------------------------------------------------
# Parsing / read-only / stale-skip behavior  (criterion b)
# ---------------------------------------------------------------------------
def test_parse_frontmatter_name_description(skills_dir):
    entry = parse_skill_file(skills_dir / "beta-migrate" / "SKILL.md")
    assert entry is not None
    assert entry.name == "beta-migrate"
    assert "sqlite" in entry.description
    assert entry.content_hash  # sha256 hex


def test_missing_skill_path_skipped_no_exception(tmp_path):
    missing = tmp_path / "ghost" / "SKILL.md"
    with pytest.warns(UserWarning):
        entry = parse_skill_file(missing)
    assert entry is None  # criterion (b): skipped, not raised


def test_scan_skips_stale_and_does_not_raise(skills_dir):
    # Add a stale/empty SKILL.md (no frontmatter, no body) — must be skipped.
    stale = skills_dir / "stale-skill"
    stale.mkdir()
    (stale / "SKILL.md").write_text("---\n---\n", encoding="utf-8")
    ranker = _make_ranker(skills_dir)
    with pytest.warns(UserWarning):
        entries = ranker.scan_skills()
    names = {e.name for e in entries}
    assert "stale-skill" not in names  # criterion (b)
    assert names == set(SKILLS)


def test_scan_is_read_only(skills_dir):
    """Ranking/scan must not write, move, or delete anything under skills_dir."""
    before = {p: p.read_bytes() for p in skills_dir.rglob("*") if p.is_file()}
    ranker = _make_ranker(skills_dir)
    ranker.rank("migrate a sqlite database schema")
    after = {p: p.read_bytes() for p in skills_dir.rglob("*") if p.is_file()}
    assert before == after  # identical file set + bytes -> read-only


# ---------------------------------------------------------------------------
# Criterion (a): seeded outcomes lift X above alphabetical order
# ---------------------------------------------------------------------------
def test_outcome_lifts_skill_above_alphabetical(skills_dir, ledger_path):
    """Task matches beta-migrate; seed >=min_evidence successful events for it.
    beta-migrate must rank #1, beating the alphabetical leader alpha-cleanup."""
    # Confirm the alphabetical baseline ranks alpha-cleanup first.
    assert sorted(SKILLS) [0] == "alpha-cleanup"

    task = "migrate a sqlite database schema safely"
    # Events must be stored under THIS task's canonical signature key, else the
    # scoped query (BUG 1 fix) drops them. Mirror the ranker's own derivation.
    task_key = canonical_task_key(_stub_signature_fn(task))

    entry = parse_skill_file(skills_dir / "beta-migrate" / "SKILL.md")
    led = SkillLedger(ledger_path)
    for i in range(3):  # confidence mass = 3.0 >> min_effective_evidence
        led.append(
            skill="beta-migrate",
            content_hash=entry.content_hash,
            task_signature=task_key,
            outcome_score=1.0,
            attribution_confidence=1.0,
            outcome_source="org-outcome",
            evidence_ref=f"run-{i}",
        )

    ranker = _make_ranker(skills_dir, ledger=led, min_evidence=3)
    ranked = ranker.rank(task)

    assert ranked[0].name == "beta-migrate"  # criterion (a)
    assert ranked[0].name != "alpha-cleanup"  # beats alphabetical leader
    top = next(r for r in ranked if r.name == "beta-migrate")
    assert top.used_outcome is True
    assert top.evidence_count == 3
    # success_score is the SHRUNK aggregate: weighted mean 1.0 * mass/(mass+k)
    # = 1.0 * 3/(3+1) = 0.75. Still strong enough to lift beta-migrate to #1.
    assert top.skill_success_score == pytest.approx(0.75)


# ---------------------------------------------------------------------------
# Criterion (c): below threshold, outcome does NOT dominate
# ---------------------------------------------------------------------------
def test_below_min_evidence_falls_back_to_similarity(skills_dir, ledger_path):
    """A task that semantically matches gamma-report, but a HUGE positive
    outcome seeded for the SEMANTICALLY-IRRELEVANT alpha-cleanup as MANY tiny-
    confidence events whose summed mass (< min_effective_evidence=1.0) does not
    clear the confidence-MASS gate. The thin outcome must NOT promote
    alpha-cleanup; ranking must equal the no-ledger (signature+content)
    ranking. This is the BUG 2 fix: a flood of tiny-conf events (high raw COUNT)
    no longer activates the blend."""
    task = "write a status report from metrics"
    task_key = canonical_task_key(_stub_signature_fn(task))

    led = SkillLedger(ledger_path)
    alpha_entry = parse_skill_file(skills_dir / "alpha-cleanup" / "SKILL.md")
    # 10 events (raw count >> old min_evidence=3) but total mass = 10*0.05 = 0.5
    # < min_effective_evidence=1.0, so the outcome axis must stay inert.
    for i in range(10):
        led.append(
            skill="alpha-cleanup",
            content_hash=alpha_entry.content_hash,
            task_signature=task_key,
            outcome_score=1.0,
            attribution_confidence=0.05,
            evidence_ref=f"a-{i}",
        )

    with_ledger = _make_ranker(skills_dir, ledger=led, min_evidence=3).rank(task)
    no_ledger = _make_ranker(skills_dir, ledger=None).rank(task)

    # criterion (c): below-threshold outcome is ignored -> identical ordering.
    assert [r.name for r in with_ledger] == [r.name for r in no_ledger]
    # And none of the with-ledger entries actually used the outcome axis.
    assert all(not r.used_outcome for r in with_ledger)
    # The semantically-matching skill wins on similarity, not the thin-outcome one.
    assert with_ledger[0].name == "gamma-report"


def test_report_is_preview_only_string(skills_dir, ledger_path):
    """report() returns a preview string and performs no retention. Smoke: it
    mentions the preview-only contract and the skill names."""
    ranker = _make_ranker(skills_dir)
    out = ranker.report("migrate a sqlite database schema")
    assert "preview only" in out
    assert "beta-migrate" in out


# ===========================================================================
# B1 acceptance criteria (a)-(d) — proven by running
# ===========================================================================


def test_acceptance_a_task_scoping_isolation(skills_dir, ledger_path):
    """(a) TASK-SCOPING: events stored under task A's signature do NOT change
    the ranking for an unrelated task B. BUG 1 fix."""
    task_a = "migrate a sqlite database schema safely"
    task_b = "write a status report from metrics"
    key_a = canonical_task_key(_stub_signature_fn(task_a))
    assert key_a != canonical_task_key(_stub_signature_fn(task_b))

    entry = parse_skill_file(skills_dir / "beta-migrate" / "SKILL.md")
    led = SkillLedger(ledger_path)
    # Seed a strong positive outcome for beta-migrate, but ONLY under task A.
    for i in range(3):
        led.append(
            skill="beta-migrate",
            content_hash=entry.content_hash,
            task_signature=key_a,
            outcome_score=1.0,
            attribution_confidence=1.0,
            evidence_ref=f"a-{i}",
        )

    # Ranking task B must be identical with and without the (A-scoped) ledger.
    with_ledger = _make_ranker(skills_dir, ledger=led).rank(task_b)
    no_ledger = _make_ranker(skills_dir, ledger=None).rank(task_b)
    assert [r.name for r in with_ledger] == [r.name for r in no_ledger]
    assert all(not r.used_outcome for r in with_ledger)

    # Sanity: the SAME events DO activate when we rank task A.
    on_a = _make_ranker(skills_dir, ledger=led).rank(task_a)
    beta_on_a = next(r for r in on_a if r.name == "beta-migrate")
    assert beta_on_a.used_outcome is True


def test_acceptance_b_effective_evidence_mass_gate(skills_dir, ledger_path):
    """(b) EFFECTIVE-EVIDENCE GATE: many tiny-confidence events whose summed
    mass < min_effective_evidence do NOT activate the blend (ranking ==
    no-ledger); enough confidence MASS does."""
    task = "migrate a sqlite database schema safely"
    key = canonical_task_key(_stub_signature_fn(task))
    entry = parse_skill_file(skills_dir / "beta-migrate" / "SKILL.md")

    # Thin: 10 events * 0.05 = 0.5 mass < 1.0 -> inert.
    thin = SkillLedger(ledger_path)
    for i in range(10):
        thin.append(skill="beta-migrate", content_hash=entry.content_hash,
                    task_signature=key, outcome_score=1.0,
                    attribution_confidence=0.05, evidence_ref=f"t-{i}")
    thin_rank = _make_ranker(skills_dir, ledger=thin).rank(task)
    no_ledger = _make_ranker(skills_dir, ledger=None).rank(task)
    assert [r.name for r in thin_rank] == [r.name for r in no_ledger]
    assert all(not r.used_outcome for r in thin_rank)

    # Thick: 2 events * 1.0 = 2.0 mass >= 1.0 -> activates (and lifts).
    thick_path = ledger_path.parent / "thick.jsonl"
    thick = SkillLedger(thick_path)
    for i in range(2):
        thick.append(skill="beta-migrate", content_hash=entry.content_hash,
                     task_signature=key, outcome_score=1.0,
                     attribution_confidence=1.0, evidence_ref=f"k-{i}")
    thick_rank = _make_ranker(skills_dir, ledger=thick).rank(task)
    beta = next(r for r in thick_rank if r.name == "beta-migrate")
    assert beta.used_outcome is True
    assert thick_rank[0].name == "beta-migrate"


def test_acceptance_c_shrinkage_pulls_toward_neutral(ledger_path):
    """(c) SHRINKAGE: low total confidence pulls the aggregate toward neutral
    vs the SAME outcomes at high confidence."""
    # Low mass: two events at conf 0.2 (mass 0.4), all outcome 1.0.
    low = SkillLedger(ledger_path)
    for i in range(2):
        low.append(skill="x", outcome_score=1.0, attribution_confidence=0.2)
    low_agg, _, low_mass = low.query("x")

    # High mass: same outcomes (1.0) but conf 5.0 each (mass 10.0).
    high_path = ledger_path.parent / "high.jsonl"
    high = SkillLedger(high_path)
    for i in range(2):
        high.append(skill="x", outcome_score=1.0, attribution_confidence=5.0)
    high_agg, _, high_mass = high.query("x")

    # Weighted mean is 1.0 in BOTH cases; only shrinkage differs.
    assert low_mass == pytest.approx(0.4)
    assert high_mass == pytest.approx(10.0)
    assert low_agg == pytest.approx(1.0 * (0.4 / 1.4))   # ~0.286
    assert high_agg == pytest.approx(1.0 * (10.0 / 11.0))  # ~0.909
    assert low_agg < high_agg          # thin evidence pulled toward 0
    assert low_agg < 0.5 < high_agg    # low is below neutral-mid, high is above


def test_acceptance_d_observed_confidence_capped(ledger_path):
    """(d) CAP: attribution_confidence for an observed, surfaced, high-fanout
    event is tiny and never exceeds 0.20; the pure formula matches the spec."""
    # Observed + surfaced + many loaded skills + strong z -> tiny, well under cap.
    conf = attribution_confidence(
        source="observed", usage="surfaced",
        num_loaded_skills=16, context_quality=1.0, residual_z=3.0,
    )
    # 0.20 * 0.05 * (1/sqrt(16)) * 1.0 * min(1, 3) = 0.20*0.05*0.25 = 0.0025.
    assert conf == pytest.approx(0.20 * 0.05 * 0.25 * 1.0 * 1.0)
    assert conf <= 0.20

    # The HARD CAP: even the most favorable observed event cannot exceed 0.20.
    best_observed = attribution_confidence(
        source="observed", usage="used_in_trace",
        num_loaded_skills=1, context_quality=1.0, residual_z=100.0,
    )
    assert best_observed == pytest.approx(0.20)
    assert best_observed <= 0.20

    # Spec checks on the other factors.
    # source caps:
    base = dict(usage="used_in_trace", num_loaded_skills=1,
                context_quality=1.0, residual_z=1.0)
    assert attribution_confidence(source="matched", **base) == pytest.approx(0.50)
    assert attribution_confidence(source="ablation", **base) == pytest.approx(0.80)
    assert attribution_confidence(source="randomized", **base) == pytest.approx(1.00)
    # unknown source/usage fail closed to 0.
    assert attribution_confidence(source="bogus", **base) == 0.0
    assert attribution_confidence(
        source="randomized", usage="bogus", num_loaded_skills=1,
        context_quality=1.0, residual_z=1.0) == 0.0
    # context_quality clamps to <=0.5 effect when caller passes 0.5 (confound
    # keys absent); signal_strength saturates at 1.
    half_ctx = attribution_confidence(
        source="randomized", usage="used_in_trace", num_loaded_skills=1,
        context_quality=0.5, residual_z=0.3)
    assert half_ctx == pytest.approx(1.0 * 1.0 * 1.0 * 0.5 * 0.3)


def test_record_observation_is_capped_and_quarantined(ledger_path):
    """record_observation appends an observed-source event hard-capped at 0.20,
    stores the canonical task key, and never exceeds the cap. Quarantine: it
    only appends (no prune/promote)."""
    led = SkillLedger(ledger_path)
    sig = _stub_signature_fn("migrate a sqlite database schema")
    ev = led.record_observation(
        skill="beta-migrate",
        num_loaded_skills=4,
        residual_z=2.0,
        outcome_score=1.0,
        content_hash="h1",
        task_signature=sig,
        hashes={"model": "m1", "team": "t1"},
        evidence_ref="run-xyz",
        usage="loaded",
    )
    assert ev.outcome_source == OBSERVED_OUTCOME_SOURCE
    assert ev.attribution_confidence <= 0.20
    # 0.20 * 0.40(loaded) * (1/sqrt(4)) * 1.0(hashes present) * min(1,2)
    assert ev.attribution_confidence == pytest.approx(0.20 * 0.40 * 0.5 * 1.0 * 1.0)
    # task_signature stored in canonical form so a future scoped query matches.
    assert ev.task_signature == canonical_task_key(sig)
    # A negative outcome lowers the SCORE, not the confidence.
    neg = led.record_observation(
        skill="beta-migrate", num_loaded_skills=4, residual_z=2.0,
        outcome_score=-1.0, content_hash="h1", task_signature=sig,
        hashes={"model": "m1"}, usage="loaded")
    assert neg.outcome_score == -1.0
    assert neg.attribution_confidence == pytest.approx(ev.attribution_confidence)


def test_canonical_task_key_is_order_stable():
    """canonical_task_key is invariant to dict key order (so scoping is robust)."""
    a = {"embedding": "t", "tool_requirements": ["pytest"],
         "decision_depth": "one-shot", "output_modality": "report"}
    b = {"output_modality": "report", "decision_depth": "one-shot",
         "tool_requirements": ["pytest"], "embedding": "t"}
    assert canonical_task_key(a) == canonical_task_key(b)
    # Different content -> different key.
    c = dict(a, embedding="other")
    assert canonical_task_key(c) != canonical_task_key(a)
