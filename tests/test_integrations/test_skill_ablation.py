"""Tests for the paired-ablation EVIDENCE FACTORY (B).

STUBS ONLY — no real hermes calls, no LLM. The hermes_runner, grader, and
signature_fn are all injected, so these tests exercise the harness + the new
causal ledger path (`record_ablation_observation` / `ABLATION_OUTCOME_SOURCE`)
end to end without any external dependency.

Acceptance (proved here by running):
  (a) paired_delta computed correctly from a stub grader, INCLUDING a
      negative-delta case that lowers outcome_score, not confidence.
  (b) record_ablation_observation writes an event under "ablation-v1" with
      capped confidence <= 0.80.
  (c) GATE ADMITS: 2 ablation events with |delta|>=1 → query() returns mass>=1.0
      and a non-None aggregate; contrast a shadow-only ledger which stays
      (None, 0, 0.0).
"""

from __future__ import annotations

import pytest

from liquid_org.integrations.skill_ablation import (
    AblationResult,
    run_paired_ablation,
)
from liquid_org.integrations.skill_ledger import (
    ABLATION_OUTCOME_SOURCE,
    SHADOW_OUTCOME_SOURCE,
    SkillLedger,
    attribution_confidence,
    canonical_task_key,
)


# --------------------------------------------------------------------- stubs
def _stub_signature_fn(task):
    """Deterministic stub signature: never calls extract_signature / an LLM."""
    return {"task": task, "axis": "stub"}


def _make_runner(tag_with="WITH", tag_without="WITHOUT"):
    """Runner that returns a distinct opaque output per arm, so the grader can
    score the two arms differently."""

    def runner(task, *, skill):
        return tag_with if skill is not None else tag_without

    return runner


def _grader_from_map(score_map):
    """Grader keyed on the runner's opaque output string."""

    def grader(task, output):
        return score_map[output]

    return grader


# ----------------------------------------------------- (a) paired_delta math
def test_paired_delta_positive(tmp_path):
    ledger = SkillLedger(tmp_path / "led.jsonl")
    res = run_paired_ablation(
        "build a parser",
        "parsing-skill",
        hermes_runner=_make_runner(),
        grader=_grader_from_map({"WITH": 0.9, "WITHOUT": 0.1}),
        ledger=ledger,
        signature_fn=_stub_signature_fn,
        repeats=1,
    )
    assert isinstance(res, AblationResult)
    assert res.s_with == [0.9]
    assert res.s_without == [0.1]
    assert res.paired_deltas == pytest.approx([0.8])
    assert res.mean_delta == pytest.approx(0.8)
    assert res.repeats == 1
    # task_signature on the result is the canonical key the events stored under.
    assert res.task_signature == canonical_task_key(_stub_signature_fn("build a parser"))


def test_paired_delta_negative_lowers_score_not_confidence(tmp_path):
    """A NEGATIVE delta (skill HURT) is valid negative evidence: outcome_score
    goes negative, but confidence is computed from |delta| and stays at the cap."""
    ledger = SkillLedger(tmp_path / "led.jsonl")
    res = run_paired_ablation(
        "noisy task",
        "harmful-skill",
        hermes_runner=_make_runner(),
        # WITH scores LOWER than WITHOUT → the skill hurt.
        grader=_grader_from_map({"WITH": 0.0, "WITHOUT": 1.0}),
        ledger=ledger,
        signature_fn=_stub_signature_fn,
        repeats=1,
    )
    assert res.paired_deltas == pytest.approx([-1.0])

    (event,) = res.events
    # Score reflects the SIGN (negative): the skill hurt.
    assert event.outcome_score == pytest.approx(-1.0)
    # Confidence uses |delta|=1.0 → exactly the ablation cap, NOT lowered by sign.
    assert event.attribution_confidence == pytest.approx(0.80)
    expected = attribution_confidence(
        source="ablation",
        usage="used_in_trace",
        num_loaded_skills=1,
        context_quality=1.0,
        residual_z=-1.0,
    )
    assert event.attribution_confidence == pytest.approx(expected)


# ---------------------------------- (b) event written under ablation-v1, <=0.80
def test_event_recorded_under_ablation_source_with_capped_confidence(tmp_path):
    ledger = SkillLedger(tmp_path / "led.jsonl")
    res = run_paired_ablation(
        "task X",
        "skill-A",
        hermes_runner=_make_runner(),
        grader=_grader_from_map({"WITH": 1.0, "WITHOUT": 0.0}),
        ledger=ledger,
        signature_fn=_stub_signature_fn,
        repeats=1,
    )
    (event,) = res.events
    assert event.outcome_source == ABLATION_OUTCOME_SOURCE == "ablation-v1"
    assert event.loaded_skill is True
    assert 0.0 < event.attribution_confidence <= 0.80
    # |delta|=1 → exactly the cap.
    assert event.attribution_confidence == pytest.approx(0.80)

    # And it is on disk under that source.
    rows = ledger._read_events()
    assert len(rows) == 1
    assert rows[0]["outcome_source"] == "ablation-v1"


def test_confidence_capped_below_080_for_small_delta(tmp_path):
    """A sub-unit |delta| scales signal_strength below 1 → confidence < 0.80,
    proving 0.80 is the cap (at |delta|>=1), not a constant."""
    ledger = SkillLedger(tmp_path / "led.jsonl")
    res = run_paired_ablation(
        "task Y",
        "skill-B",
        hermes_runner=_make_runner(),
        grader=_grader_from_map({"WITH": 0.6, "WITHOUT": 0.3}),  # delta = 0.3
        ledger=ledger,
        signature_fn=_stub_signature_fn,
        repeats=1,
    )
    (event,) = res.events
    assert res.paired_deltas == pytest.approx([0.3])
    # 0.80 * 1.0 * 1.0 * 1.0 * min(1, 0.3) = 0.24
    assert event.attribution_confidence == pytest.approx(0.24)
    assert event.attribution_confidence < 0.80


# ---------------------------------------------- (c) GATE ADMITS causal evidence
def test_gate_admits_two_ablation_events(tmp_path):
    """2 ablation events with |delta|>=1 → query() returns mass>=1.0 and a
    non-None aggregate. This is the intended unblock the mass gate exists for."""
    ledger = SkillLedger(tmp_path / "led.jsonl")
    res = run_paired_ablation(
        "task Z",
        "skill-C",
        hermes_runner=_make_runner(),
        grader=_grader_from_map({"WITH": 1.0, "WITHOUT": 0.0}),  # delta = +1.0
        ledger=ledger,
        signature_fn=_stub_signature_fn,
        repeats=2,
    )
    assert res.repeats == 2
    assert res.paired_deltas == pytest.approx([1.0, 1.0])

    task_key = res.task_signature
    aggregate, count, mass = ledger.query("skill-C", task_key)

    # ablation-v1 is NOT excluded by query() (only shadow-v1 is) → both counted.
    assert count == 2
    # 2 events x 0.80 = 1.60 of confidence mass, clearing the default 1.0 gate.
    assert mass == pytest.approx(1.60)
    assert mass >= 1.0
    assert aggregate is not None
    # Positive deltas → positive (shrunk) aggregate.
    assert aggregate > 0.0


def test_shadow_only_ledger_stays_blocked(tmp_path):
    """CONTRAST: a ledger holding only shadow rows returns (None, 0, 0.0) — the
    shadow source is excluded by construction, so the gate never admits it."""
    ledger = SkillLedger(tmp_path / "led.jsonl")
    sig = {"task": "task Z", "axis": "stub"}
    for _ in range(2):
        ledger.record_shadow_observation(
            task_signature=sig,
            ranker_top1="skill-C",
            loaded_skill="skill-C",
            outcome_score=1.0,
        )
    # Every stored row is shadow-v1.
    rows = ledger._read_events()
    assert len(rows) == 2
    assert all(r["outcome_source"] == SHADOW_OUTCOME_SOURCE for r in rows)

    result = ledger.query("skill-C", canonical_task_key(sig))
    assert result == (None, 0, 0.0)


def test_negative_delta_admitted_but_lowers_aggregate(tmp_path):
    """Negative causal evidence is ADMITTED (counted, full mass) but drives the
    aggregate negative — evidence the skill hurt, not absence of evidence."""
    ledger = SkillLedger(tmp_path / "led.jsonl")
    res = run_paired_ablation(
        "task neg",
        "skill-bad",
        hermes_runner=_make_runner(),
        grader=_grader_from_map({"WITH": 0.0, "WITHOUT": 1.0}),  # delta = -1.0
        ledger=ledger,
        signature_fn=_stub_signature_fn,
        repeats=2,
    )
    aggregate, count, mass = ledger.query("skill-bad", res.task_signature)
    assert count == 2
    assert mass == pytest.approx(1.60)  # confidence unaffected by sign
    assert aggregate is not None
    assert aggregate < 0.0  # the score is negative


def test_repeats_must_be_positive(tmp_path):
    ledger = SkillLedger(tmp_path / "led.jsonl")
    with pytest.raises(ValueError):
        run_paired_ablation(
            "t",
            "s",
            hermes_runner=_make_runner(),
            grader=_grader_from_map({"WITH": 1.0, "WITHOUT": 0.0}),
            ledger=ledger,
            signature_fn=_stub_signature_fn,
            repeats=0,
        )
