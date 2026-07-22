"""v1.5 (self-dev) Cycle 3 — empirical topology-apply driver.

Covers the deterministic suggestion→mutant core and the empirical
gate's control flow (run → evaluate → keep/reject → record), driven
with stub LLM callers + a fake evaluator (no live API).
"""

from __future__ import annotations

from liquid_org.composition.topology_apply import (
    ApplyStatus,
    apply_suggestion_to_topology,
    empirical_apply,
)
from liquid_org.config.feature_flags import topology_apply_enabled
from liquid_org.feedback.auto_evolve import human_review_required_now
from liquid_org.orgs.seeds import LINEAR, SeedEdge
from liquid_org.store.db import create_all, make_engine
from liquid_org.talents.seeds import seed_talents_into


# ---------------------------------------------------------------------------
# apply_suggestion_to_topology — deterministic core
# ---------------------------------------------------------------------------


def test_add_edge_appends_new_edge():
    # LINEAR has no reader->auditor edge; add a broadcast one.
    mutant = apply_suggestion_to_topology(
        LINEAR,
        {"kind": "add_edge", "src": "reader", "dst": "auditor",
         "pattern": "broadcast"},
    )
    assert mutant is not None
    assert SeedEdge("reader", "auditor", "broadcast") in mutant.edges
    assert mutant.name.startswith("linear~add:")


def test_add_edge_existing_is_noop():
    # reader->proposer already exists in LINEAR.
    assert apply_suggestion_to_topology(
        LINEAR,
        {"kind": "add_edge", "src": "reader", "dst": "proposer",
         "pattern": "handoff"},
    ) is None


def test_add_edge_invalid_pattern_rejected():
    assert apply_suggestion_to_topology(
        LINEAR,
        {"kind": "add_edge", "src": "reader", "dst": "auditor",
         "pattern": "telepathy"},
    ) is None


def test_add_edge_unknown_label_rejected():
    assert apply_suggestion_to_topology(
        LINEAR,
        {"kind": "add_edge", "src": "ghost", "dst": "auditor",
         "pattern": "handoff"},
    ) is None


def test_remove_edge_drops_edge():
    mutant = apply_suggestion_to_topology(
        LINEAR, {"kind": "remove_edge", "src": "reader", "dst": "proposer"},
    )
    assert mutant is not None
    assert all(
        (e.src, e.dst) != ("reader", "proposer") for e in mutant.edges
    )


def test_remove_edge_missing_is_noop():
    assert apply_suggestion_to_topology(
        LINEAR, {"kind": "remove_edge", "src": "reader", "dst": "auditor"},
    ) is None


def test_swap_edge_pattern_changes_pattern():
    mutant = apply_suggestion_to_topology(
        LINEAR,
        {"kind": "swap_edge_pattern", "src": "reader", "dst": "proposer",
         "pattern": "broadcast"},
    )
    assert mutant is not None
    flipped = {(e.src, e.dst): e.pattern for e in mutant.edges}
    assert flipped[("reader", "proposer")] == "broadcast"


def test_swap_to_same_pattern_is_noop():
    assert apply_suggestion_to_topology(
        LINEAR,
        {"kind": "swap_edge_pattern", "src": "reader", "dst": "proposer",
         "pattern": "handoff"},
    ) is None


def test_unknown_kind_rejected():
    assert apply_suggestion_to_topology(
        LINEAR, {"kind": "teleport", "src": "reader", "dst": "proposer"},
    ) is None


def test_accepts_typed_topology_suggestion(monkeypatch):
    # v1.5 cycle 6 (type review #4): the producer's typed
    # TopologySuggestion is accepted directly (normalized via to_dict),
    # producing the SAME mutant as the equivalent raw dict.
    from liquid_org.composition.reflector import TopologySuggestion

    typed = TopologySuggestion(
        kind="swap_edge_pattern", src="reader", dst="proposer",
        pattern="broadcast", rationale="r", confidence=0.8,
    )
    from_typed = apply_suggestion_to_topology(LINEAR, typed)
    from_dict = apply_suggestion_to_topology(LINEAR, {
        "kind": "swap_edge_pattern", "src": "reader", "dst": "proposer",
        "pattern": "broadcast",
    })
    assert from_typed is not None
    assert from_typed == from_dict


# ---------------------------------------------------------------------------
# empirical_apply — the gate (control flow with stubs)
# ---------------------------------------------------------------------------


def _seeded_engine():
    e = make_engine("sqlite:///:memory:")
    create_all(e)
    seed_talents_into(e)
    return e


def _stub_factory(member):
    def caller(prompt: str, *, max_tokens: int = 2048, **kwargs) -> str:
        return f"output from {member['id']}"

    caller.model = "stub"
    return caller


def _sig() -> dict:
    return {
        "embedding": "task",
        "tool_requirements": ["pytest"],
        "decision_depth": "one-shot",
        "output_modality": "code-patch",
    }


_RUNNABLE_SWAP = {
    "kind": "swap_edge_pattern", "src": "reader", "dst": "proposer",
    "pattern": "broadcast",
}


class _SeqEvaluator:
    """Returns `base_score` for the first `samples` calls (the paired
    baseline runs) then `mutant_score` for the next `samples` calls
    (the mutant runs). Lets a stub-driven test simulate a mutant that
    wins/loses against its OWN same-task baseline deterministically."""

    def __init__(self, base_score: float, mutant_score: float, samples: int):
        self._scores = [base_score] * samples + [mutant_score] * samples
        self._i = 0

    def __call__(self, gid: str, state: dict) -> float:
        s = self._scores[self._i]
        self._i += 1
        return s


def test_empirical_apply_keeps_winner():
    engine = _seeded_engine()
    result = empirical_apply(
        engine, _RUNNABLE_SWAP,
        base_topology=LINEAR, task="refactor",
        evaluator=_SeqEvaluator(0.5, 0.9, samples=2),
        samples=2,
        llm_factory=_stub_factory, signature=_sig(),
    )
    assert result.kept is True
    assert result.mutant_graph_id is not None
    assert result.mutant_score == 0.9
    assert result.baseline_score == 0.5


def test_empirical_apply_rejects_loser():
    engine = _seeded_engine()
    result = empirical_apply(
        engine, _RUNNABLE_SWAP,
        base_topology=LINEAR, task="refactor",
        evaluator=_SeqEvaluator(0.5, 0.3, samples=2),
        samples=2,
        llm_factory=_stub_factory, signature=_sig(),
    )
    assert result.kept is False
    assert "did not beat" in result.reason


def test_empirical_apply_margin_blocks_marginal_winner():
    # A mutant that's only trivially above baseline must NOT be kept
    # when a margin is required — kills the N=1-noise / inert-edge
    # pocketing the reviewers flagged.
    engine = _seeded_engine()
    result = empirical_apply(
        engine, _RUNNABLE_SWAP,
        base_topology=LINEAR, task="refactor",
        evaluator=_SeqEvaluator(0.50, 0.51, samples=2),
        samples=2, min_margin=0.1,
        llm_factory=_stub_factory, signature=_sig(),
    )
    assert result.kept is False


def test_empirical_apply_rejects_invalid_suggestion():
    engine = _seeded_engine()
    result = empirical_apply(
        engine, {"kind": "add_edge", "src": "reader", "dst": "proposer",
                 "pattern": "handoff"},  # no-op (edge exists)
        base_topology=LINEAR, task="refactor",
        evaluator=_SeqEvaluator(0.5, 1.0, samples=2), samples=2,
        llm_factory=_stub_factory, signature=_sig(),
    )
    assert result.kept is False
    assert result.status is ApplyStatus.INVALID_SUGGESTION
    assert result.mutant_graph_id is None


def test_empirical_apply_conservative_fail_on_unrunnable_mutant():
    # add_edge auditor->proposer closes a cycle (proposer->runner->
    # auditor->proposer); the DAG compiler can't topo-order it and
    # raises. The gate must REJECT, not propagate.
    engine = _seeded_engine()
    fan_in = {"kind": "add_edge", "src": "auditor", "dst": "proposer",
              "pattern": "handoff"}
    result = empirical_apply(
        engine, fan_in,
        base_topology=LINEAR, task="refactor",
        evaluator=_SeqEvaluator(0.5, 1.0, samples=2), samples=2,
        llm_factory=_stub_factory, signature=_sig(),
    )
    assert result.kept is False
    assert result.status is ApplyStatus.MUTANT_FAILED


def test_empirical_apply_invokes_record_outcome_callback():
    engine = _seeded_engine()
    recorded: list[tuple] = []
    empirical_apply(
        engine, _RUNNABLE_SWAP,
        base_topology=LINEAR, task="refactor",
        evaluator=_SeqEvaluator(0.5, 0.9, samples=2), samples=2,
        llm_factory=_stub_factory, signature=_sig(),
        record_outcome=lambda gid, kept, score: recorded.append(
            (gid, kept, score)
        ),
    )
    assert len(recorded) == 1
    gid, kept, score = recorded[0]
    assert kept is True
    assert score == 0.9


def test_empirical_apply_withholds_recording_under_autoevolve(monkeypatch):
    # Gate coupling: when autoevolve is live and no human approved, a
    # KEPT mutant is NOT auto-recorded — the verdict is returned for a
    # human to act on. Prevents a closed structural self-mod loop.
    monkeypatch.setenv("LIQUID_V1_3_M6_2_AUTOEVOLVE_ENABLED", "1")
    engine = _seeded_engine()
    recorded: list[tuple] = []
    result = empirical_apply(
        engine, _RUNNABLE_SWAP,
        base_topology=LINEAR, task="refactor",
        evaluator=_SeqEvaluator(0.5, 0.9, samples=2), samples=2,
        llm_factory=_stub_factory, signature=_sig(),
        record_outcome=lambda gid, kept, score: recorded.append(
            (gid, kept, score)
        ),
    )
    assert result.kept is True
    assert result.recording_withheld is True
    assert recorded == [], "recording must be withheld pending human review"


def test_empirical_apply_human_approved_records_under_autoevolve(monkeypatch):
    monkeypatch.setenv("LIQUID_V1_3_M6_2_AUTOEVOLVE_ENABLED", "1")
    engine = _seeded_engine()
    recorded: list[tuple] = []
    result = empirical_apply(
        engine, _RUNNABLE_SWAP,
        base_topology=LINEAR, task="refactor",
        evaluator=_SeqEvaluator(0.5, 0.9, samples=2), samples=2,
        llm_factory=_stub_factory, signature=_sig(),
        record_outcome=lambda gid, kept, score: recorded.append(
            (gid, kept, score)
        ),
        human_approved=True,
    )
    assert result.kept is True
    assert result.recording_withheld is False
    assert len(recorded) == 1


# ---------------------------------------------------------------------------
# Feature flag
# ---------------------------------------------------------------------------


def test_topology_apply_flag_defaults_off(monkeypatch):
    monkeypatch.delenv("LIQUID_V1_5_TOPOLOGY_APPLY_ENABLED", raising=False)
    assert topology_apply_enabled() is False


def test_topology_apply_flag_on_when_truthy(monkeypatch):
    monkeypatch.setenv("LIQUID_V1_5_TOPOLOGY_APPLY_ENABLED", "1")
    assert topology_apply_enabled() is True


# ---------------------------------------------------------------------------
# v1.5 cycle 4 — SEMANTIC tests (harness v2 gate 3): key off real run
# inputs, fail under a wrong-logic variant, not just broken wiring.
# ---------------------------------------------------------------------------


def test_baseline_runs_on_general_compiler_not_native(monkeypatch):
    # Behaviorally asserts the Goodhart Sev-1 fix the batch-1 stub never
    # proved: empirical_apply must run the LINEAR baseline on the GENERAL
    # DAG compiler (same as the mutant), NOT the hand-coded linear
    # compiler. Tripwire: if compile_linear_org is ever invoked during
    # the run, the test fails. (Without force_general, the LINEAR base
    # would route to compile_linear_org and trip this.)
    import liquid_org.runtime.compiler as compiler_mod

    def _tripwire(*a, **k):
        raise AssertionError(
            "compile_linear_org was used — baseline did NOT run on the "
            "general compiler; the mutant-vs-base comparison is invalid."
        )

    monkeypatch.setattr(compiler_mod, "compile_linear_org", _tripwire)
    engine = _seeded_engine()
    result = empirical_apply(
        engine, _RUNNABLE_SWAP,
        base_topology=LINEAR, task="refactor",
        evaluator=_SeqEvaluator(0.5, 0.9, samples=2), samples=2,
        llm_factory=_stub_factory, signature=_sig(),
    )
    # It ran to a verdict (didn't trip the wire, didn't fail to run).
    assert result.status in (ApplyStatus.KEPT, ApplyStatus.REJECTED)


def test_median_not_mean_decides_keep():
    # A high-variance mutant whose MEDIAN loses but whose MEAN would win
    # must be REJECTED — proves the keep rule uses median, not mean, and
    # that `samples` actually aggregates (a wrong mean-based impl keeps).
    # base median 0.50; mutant samples [0.40, 0.40, 0.95] -> median 0.40
    # (loses) but mean 0.583 (would win).
    engine = _seeded_engine()

    class _VarEval:
        def __init__(self):
            self._scores = [0.5, 0.5, 0.5] + [0.40, 0.40, 0.95]
            self._i = 0

        def __call__(self, gid, state):
            s = self._scores[self._i]
            self._i += 1
            return s

    result = empirical_apply(
        engine, _RUNNABLE_SWAP,
        base_topology=LINEAR, task="refactor",
        evaluator=_VarEval(), samples=3,
        llm_factory=_stub_factory, signature=_sig(),
    )
    assert result.status is ApplyStatus.REJECTED
    assert result.mutant_score == 0.40  # median, not the 0.583 mean


def test_kept_status_distinct_from_withheld(monkeypatch):
    # The status enum keeps KEPT and KEPT_WITHHELD distinct (the batch-1
    # kept:bool+reason flattening couldn't).
    monkeypatch.delenv("LIQUID_V1_3_M6_2_AUTOEVOLVE_ENABLED", raising=False)
    engine = _seeded_engine()
    result = empirical_apply(
        engine, _RUNNABLE_SWAP, base_topology=LINEAR, task="refactor",
        evaluator=_SeqEvaluator(0.5, 0.9, samples=2), samples=2,
        llm_factory=_stub_factory, signature=_sig(),
    )
    assert result.status is ApplyStatus.KEPT
    assert result.recording_withheld is False


def test_human_review_required_now_helper(monkeypatch):
    # The shared fail-closed coupling (used by promoter + topology_apply
    # so the policy can't drift).
    monkeypatch.delenv("LIQUID_V1_3_M6_2_AUTOEVOLVE_ENABLED", raising=False)
    assert human_review_required_now() is False
    monkeypatch.setenv("LIQUID_V1_3_M6_2_AUTOEVOLVE_ENABLED", "1")
    assert human_review_required_now() is True
    assert human_review_required_now(human_approved=True) is False
