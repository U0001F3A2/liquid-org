"""Feedback recorder tests."""

from __future__ import annotations

import pytest
import sqlalchemy as sa

from liquid_org.eval.grader import GraderResult
from liquid_org.feedback.recorder import (
    AXES,
    _ast_score,
    _pytest_fraction,
    _ruff_fraction,
    grader_result_to_axes,
    record_outcome_for_graph,
)
from liquid_org.orgs.schema import org_edges, org_graphs, org_nodes
from liquid_org.store.db import create_all, make_engine
from liquid_org.talents.schema import talents
from liquid_org.talents.seeds import seed_talents_into


def _good_grader_result() -> GraderResult:
    return GraderResult(
        ruff_ok=True,
        pytest_ok=True,
        ast_validation={
            "auth.py": {
                "login": {
                    "function_preserved": True,
                    "signature_match": True,
                    "node_count_delta": 0,
                },
            },
        },
        raw={"ruff": "", "pytest": ""},
    )


def _bad_grader_result() -> GraderResult:
    return GraderResult(
        ruff_ok=False,
        pytest_ok=False,
        ast_validation={
            "auth.py": {
                "login": {
                    "function_preserved": True,
                    "signature_match": False,  # signature drift
                    "node_count_delta": 5,
                },
            },
        },
        raw={"ruff": "", "pytest": ""},
    )


def _insert_graph(engine, graph_id: str, *, talent_ids: list[str]):
    with engine.begin() as conn:
        conn.execute(
            org_graphs.insert().values(
                id=graph_id,
                task_signature_v2={
                    "embedding": "",
                    "tool_requirements": [],
                    "decision_depth": "multi-step",
                    "output_modality": "code-patch",
                },
                runtime_config={"runtime": "langgraph", "topology": "linear"},
            )
        )
        for ordinal, tid in enumerate(talent_ids):
            conn.execute(
                org_nodes.insert().values(
                    graph_id=graph_id,
                    talent_id=tid,
                    node_label=f"slot{ordinal}",
                    ordinal=ordinal,
                )
            )
        for src, dst in zip(talent_ids[:-1], talent_ids[1:], strict=False):
            conn.execute(
                org_edges.insert().values(
                    graph_id=graph_id,
                    src_node_label=src,
                    dst_node_label=dst,
                    comm_pattern="handoff",
                )
            )


def _seeded_engine_with_graph(graph_id: str = "g-1"):
    engine = make_engine("sqlite:///:memory:")
    create_all(engine)
    seed_talents_into(engine)
    _insert_graph(
        engine,
        graph_id,
        talent_ids=[
            "t-code-reader",
            "t-refactor-proposer",
            "t-test-runner",
            "t-lint-auditor",
        ],
    )
    return engine


def test_ast_score_empty_validation_is_one():
    assert _ast_score({}) == 1.0


def test_ast_score_all_preserved_is_one():
    validation = {
        "f.py": {
            "a": {"function_preserved": True, "signature_match": True, "node_count_delta": 0},
            "b": {"function_preserved": True, "signature_match": True, "node_count_delta": 0},
        }
    }
    assert _ast_score(validation) == 1.0


def test_ast_score_half_drift_is_half():
    validation = {
        "f.py": {
            "a": {"function_preserved": True, "signature_match": True, "node_count_delta": 0},
            "b": {"function_preserved": True, "signature_match": False, "node_count_delta": 5},
        }
    }
    assert _ast_score(validation) == 0.5


def test_grader_result_to_axes_composite_is_mean():
    """v0.1 invariant: the four frozen axes (ruff/pytest/ast/composite)
    keep their formulas. v0.7 adds extra keys but the existing values
    must not move — this is the frozen v0.1 baseline."""
    axes = grader_result_to_axes(_good_grader_result())
    v01 = {k: axes[k] for k in ("ruff", "pytest", "ast", "composite")}
    assert v01 == {"ruff": 1.0, "pytest": 1.0, "ast": 1.0, "composite": 1.0}

    bad = grader_result_to_axes(_bad_grader_result())
    # ruff=0, pytest=0, ast=0 (signature_match=False) -> composite=0
    v01_bad = {k: bad[k] for k in ("ruff", "pytest", "ast", "composite")}
    assert v01_bad == {"ruff": 0.0, "pytest": 0.0, "ast": 0.0, "composite": 0.0}


def test_bug_fix_axes_vacuous_for_non_bugfix_callers():
    """v0.9 M3.1 — `repro_red_to_green` and `regression_subset_green`
    are None on every non-bug-fix GraderResult (grade_refactor and
    self-mod paths don't populate them). The recorder must collapse
    None → 1.0 vacuous so existing dashboards / z-scoring stay
    byte-stable. Mirror of the v0.8 `coverage_changed_lines` convention.

    This is the Adv M3 #3 + #4 + #5 finding: the bug-fix axes were
    silently dropped before M3.1 because `grader_result_to_axes` didn't
    know about them. The fix is to extend the return dict; this test
    pins the vacuous-pass behavior so we don't regress to "missing key"
    semantics that crash recorder consumers."""
    axes = grader_result_to_axes(_good_grader_result())
    assert axes["repro_red_to_green"] == 1.0
    assert axes["regression_subset_green"] == 1.0
    # AXES tuple must list the new keys — `_fetch_prior_axes` reads
    # AXES to know what to pool. Missing from AXES = invisible to the
    # matcher / Pareto / Thompson stack.
    assert "repro_red_to_green" in AXES
    assert "regression_subset_green" in AXES
    assert "bug_fix_composite" in AXES


def test_bug_fix_axes_populated_for_bugfix_grader_result():
    """v0.9 M3.1 — when `grade_bug_fix` returns a GraderResult with
    explicit repro/regression values, the recorder surfaces them
    verbatim (not the vacuous-1.0 collapse).

    Pins the round-trip semantics that M4's real_repo_dogfood will rely
    on: a half-fixed bug (1/2 repro tests green) lands in the DB as a
    real 0.5, not collapsed to 1.0."""
    half_fixed = GraderResult(
        ruff_ok=True,
        pytest_ok=False,  # one regression test failed
        ast_validation={},  # bug-fix path has no AST validation
        raw={"ruff": "", "pytest": ""},
        repro_red_to_green=0.5,
        regression_subset_green=0.75,
    )
    axes = grader_result_to_axes(half_fixed)
    assert axes["repro_red_to_green"] == 0.5
    assert axes["regression_subset_green"] == 0.75


def test_bug_fix_composite_excludes_vacuous_ast_boost():
    """v0.9 M3.1 — the new `bug_fix_composite` is the mean of
    ruff_fraction, pytest_fraction, repro_red_to_green, and
    regression_subset_green. CRUCIALLY it does NOT include `ast` (the
    vacuous-1.0 boost was the Adv M3 #4 finding #1 bias).

    For a bug-fix trial with perfect signals, bug_fix_composite=1.0.
    For a half-broken bug-fix trial it's strictly < 1.0 — proving the
    bias-free shape that the M5 auto-merge gate needs."""
    perfect_bugfix = GraderResult(
        ruff_ok=True,
        pytest_ok=True,
        ast_validation={},  # vacuous-1.0 ast, but bug_fix_composite ignores it
        raw={"ruff": "", "pytest": ""},
        # All four bug-fix-composite-feeding axes at 1.0
        repro_red_to_green=1.0,
        regression_subset_green=1.0,
    )
    axes = grader_result_to_axes(perfect_bugfix)
    assert axes["bug_fix_composite"] == 1.0

    # Now: zero out the repro signal. ast still vacuously 1.0; the
    # legacy `composite` stays inflated (= (ruff + pytest + ast) / 3
    # = 1.0). But `bug_fix_composite` must drop to 3/4 = 0.75 because
    # the repro axis is the load-bearing signal.
    repro_failed = GraderResult(
        ruff_ok=True,
        pytest_ok=False,  # because the repro didn't flip
        ast_validation={},
        raw={"ruff": "", "pytest": ""},
        repro_red_to_green=0.0,  # the bug is NOT fixed
        regression_subset_green=1.0,
    )
    axes_repro_failed = grader_result_to_axes(repro_failed)
    # Legacy composite is the v0.1 frozen formula: (ruff + pytest + ast)/3
    # = (1.0 + 0.0 + 1.0)/3 ≈ 0.667 — still ABOVE bug_fix_composite.
    assert axes_repro_failed["composite"] == pytest.approx(2 / 3)
    # bug_fix_composite uses ruff_fraction (1.0), pytest_fraction (0.0
    # because pytest_ok=False with no counts), repro (0.0), regression
    # (1.0) → mean = 0.5. This is the bias-free signal M5 will gate on.
    assert axes_repro_failed["bug_fix_composite"] == pytest.approx(0.5)
    assert (
        axes_repro_failed["bug_fix_composite"]
        < axes_repro_failed["composite"]
    ), "bug_fix_composite must drop below legacy composite when repro fails"


def test_recorder_persists_extra_metadata_into_raw_outcome():
    """v0.9 M5-A: `extra_metadata` round-trips into `raw_outcome` so
    M5's bug-fix dogfood can persist spec.bug_category + repo_key +
    commit_sha alongside the grading axes. Per-category lift analysis
    (a v0.9 design doc deliverable) reads these fields back."""
    engine = _seeded_engine_with_graph("g-extra")

    record_outcome_for_graph(
        "g-extra",
        _good_grader_result(),
        task_class="real_repo_bug_fix",
        engine=engine,
        extra_metadata={
            "bug_category": "off_by_one",
            "repo_key": "psf/requests",
            "commit_sha": "a" * 40,
        },
    )

    with engine.connect() as conn:
        row = conn.execute(
            sa.select(org_graphs).where(org_graphs.c.id == "g-extra")
        ).one()
    outcome = row.raw_outcome
    # Extra fields surface verbatim.
    assert outcome["bug_category"] == "off_by_one"
    assert outcome["repo_key"] == "psf/requests"
    assert outcome["commit_sha"] == "a" * 40
    # Base fields untouched.
    assert outcome["task_class"] == "real_repo_bug_fix"
    assert "axes" in outcome
    assert "grader_version" in outcome


def test_recorder_extra_metadata_cannot_override_base_keys():
    """v0.9 M5-A safety: extra_metadata MUST NOT shadow the
    recorder's source-of-truth keys (task_class, axes, graded_at,
    change_applied, grader_version, gate_thresholds). A caller
    passing `{"task_class": "fake"}` would silently corrupt the
    per-class normalization — defense-in-depth refuses the override.
    """
    engine = _seeded_engine_with_graph("g-override-attempt")

    record_outcome_for_graph(
        "g-override-attempt",
        _good_grader_result(),
        task_class="code_refactor",
        engine=engine,
        extra_metadata={
            # Adversarial: try to override the authoritative class.
            "task_class": "real_repo_bug_fix",
            # And the axes — would corrupt the matcher's prior pool.
            "axes": {"composite": 999.0},
            # And the grader version — provenance gone.
            "grader_version": "FAKE",
            # A new key — this one MUST surface (only collisions are
            # dropped, not the whole dict).
            "innocuous_extra": "this should appear",
        },
    )

    with engine.connect() as conn:
        row = conn.execute(
            sa.select(org_graphs).where(
                org_graphs.c.id == "g-override-attempt"
            )
        ).one()
    outcome = row.raw_outcome
    # Authoritative fields preserved.
    assert outcome["task_class"] == "code_refactor"
    assert outcome["axes"]["composite"] == 1.0  # from grader, not 999
    assert outcome["grader_version"] != "FAKE"
    # Non-colliding key surfaces normally.
    assert outcome["innocuous_extra"] == "this should appear"


def test_recorder_surfaces_judge_verdict_with_prompt_version():
    """v0.8.1: when GraderResult.judge_verdict is populated, the recorder
    must round-trip it (including the `prompt_version` provenance stamp)
    into `raw_outcome.judge_verdict`. This is what makes a verdict
    forever attributable to a specific frozen prompt body."""
    engine = _seeded_engine_with_graph("g-judge-1")
    gr = _good_grader_result()
    gr.judge_verdict = {
        "decision": True,
        "confidence": 0.95,
        "reason": "helper called, does the work",
        "prompt_version": "v2",
    }

    record_outcome_for_graph(
        "g-judge-1",
        gr,
        task_class="self_mod",
        engine=engine,
    )

    with engine.connect() as conn:
        row = conn.execute(
            sa.select(org_graphs).where(org_graphs.c.id == "g-judge-1")
        ).one()
    persisted = row.raw_outcome["judge_verdict"]
    assert persisted["decision"] is True
    assert persisted["confidence"] == pytest.approx(0.95)
    assert persisted["reason"].startswith("helper called")
    # The provenance stamp is the load-bearing part for v0.8.1.
    assert persisted["prompt_version"] == "v2"


def test_first_outcome_writes_raw_and_zeroed_normalized():
    """No priors -> z_score returns 0.0 for every axis (n<3 rule)."""
    engine = _seeded_engine_with_graph("g-1")

    normalized = record_outcome_for_graph(
        "g-1",
        _good_grader_result(),
        task_class="code_refactor",
        engine=engine,
    )

    assert set(normalized.keys()) == set(AXES)
    assert all(v == 0.0 for v in normalized.values())  # first run, no priors

    with engine.connect() as conn:
        row = conn.execute(
            sa.select(org_graphs).where(org_graphs.c.id == "g-1")
        ).one()
    assert row.raw_outcome["task_class"] == "code_refactor"
    assert row.raw_outcome["axes"]["composite"] == 1.0
    assert row.outcome_metrics_normalized == normalized


def test_normalized_z_scores_appear_after_three_priors():
    """With 3 varied prior runs, the 4th gets a real z-score."""
    engine = _seeded_engine_with_graph("g-4")
    # Pre-populate three graphs with VARIED composites so stddev > 0.
    # (Identical priors produce stddev=0 → z_score is 0.0 by design;
    # that's tested separately below.)
    prior_composites = [0.0, 0.333, 0.667]
    prior_rufs = [0.0, 0.5, 1.0]  # full spread so 'ruff' axis also has stddev > 0
    for i, (comp, ruff) in enumerate(zip(prior_composites, prior_rufs, strict=False)):
        _insert_graph(engine, f"g-prior-{i}", talent_ids=["t-code-reader"])
        with engine.begin() as conn:
            conn.execute(
                sa.update(org_graphs)
                .where(org_graphs.c.id == f"g-prior-{i}")
                .values(
                    raw_outcome={
                        "task_class": "code_refactor",
                        "axes": {
                            "ruff": ruff,
                            "pytest": 0.0,
                            "ast": 1.0,
                            "composite": comp,
                        },
                        "graded_at": "2026-05-01",
                    },
                )
            )

    # New run scores composite=1.0 (above all priors).
    normalized = record_outcome_for_graph(
        "g-4",
        _good_grader_result(),
        task_class="code_refactor",
        engine=engine,
    )

    # composite z should be strongly positive (we beat priors).
    assert normalized["composite"] > 0
    # Priors had ruff ∈ {0, 0.5, 1.0}; current run has ruff=1.0 (above mean).
    assert normalized["ruff"] > 0


def test_identical_priors_produce_none_z_score():
    """v0.8.1 + v1.5 COMPOUNDING-2: if every prior in the class has the
    same value (stddev collapsed), the in-class pool is degenerate.

    Pre-v0.8.1: every axis collapsed to 0.0 — silently conflated
    "I'm exactly average" with "we don't know yet." Reviewer-flagged.

    v0.8.1: every axis returned None — explicit 'priors are degenerate,
    no separation signal' marker so matcher / Pareto / Thompson could
    tell the no-information state apart from "exactly average."

    v1.5 R2: the COMPOUNDING-2 monoculture window is SCOPED to
    task_class == "self_mod". For a NON-self_mod task_class like
    code_refactor, `_fetch_prior_axes` does NOT take the cross-class
    fallback once the bootstrap window has passed — it behaves EXACTLY
    as main: the degenerate in-class pool flows straight to
    normalize.z_score, which hits MIN_STDDEV_FOR_SIGNAL and returns
    None (the v0.8.1 "degenerate priors, no separation signal" marker).
    So a degenerate code_refactor corpus records None here, NOT 0.0
    and NOT a cross-class-derived number. (For the self_mod
    monoculture-window behavior, see
    test_monoculture_window_falls_back_to_cross_class and
    test_late_regression_is_visible_after_monoculture.)
    """
    engine = _seeded_engine_with_graph("g-flat")
    for i in range(3):
        _insert_graph(engine, f"g-flat-prior-{i}", talent_ids=["t-code-reader"])
        with engine.begin() as conn:
            conn.execute(
                sa.update(org_graphs)
                .where(org_graphs.c.id == f"g-flat-prior-{i}")
                .values(
                    raw_outcome={
                        "task_class": "code_refactor",
                        "axes": {
                            "ruff": 0.0,
                            "pytest": 0.0,
                            "ast": 1.0,
                            "composite": 0.333,
                        },
                        "graded_at": "2026-05-01",
                    },
                )
            )
    normalized = record_outcome_for_graph(
        "g-flat", _good_grader_result(), task_class="code_refactor", engine=engine
    )
    # v1.5 R2: monoculture window is self_mod-only → code_refactor keeps
    # the strict in-class (main) contract → degenerate priors → None.
    for axis in ("ruff", "pytest", "ast", "composite"):
        assert normalized[axis] is None, (
            f"{axis}: degenerate-prior axis must return None for a "
            f"non-self_mod task_class (main contract); "
            f"got {normalized[axis]!r}"
        )
    # The axis KEY is still present — back-compat for callers that read
    # `normalized["composite"]` and need to see a key (the value handling
    # is the caller's responsibility per the v0.8.1 contract change).
    assert set(normalized.keys()) == set(AXES)


def test_cross_class_priors_used_during_cold_start_bootstrap_window():
    """v0.9 M3.3 (Adv M3 #3 finding #5): when the in-class prior pool
    has fewer than MIN_PRIOR_N composite rows, the matcher falls back
    to CROSS-CLASS priors. Without this, the first 3 trials of every
    new task_class get z=0 across the board (no in-class basis to
    normalize against) and run blind during the bootstrap window.

    Pre-M3.3: this test was named test_priors_filtered_by_task_class
    and asserted the inverse — strict within-class isolation even
    during cold-start. The M3.3 design changes the cold-start
    behavior intentionally; once MIN_PRIOR_N in-class rows exist,
    strict isolation resumes (see the companion test
    test_within_class_isolation_resumes_after_bootstrap_window).
    """
    engine = _seeded_engine_with_graph("g-target")
    # Add 3 priors in a DIFFERENT task class — pre-M3.3 these were
    # ignored; M3.3 surfaces them as fallback priors when the target
    # class has zero in-class rows. Make them spread so the stddev
    # isn't degenerate (the v0.8.1 stddev<0.05 guard would otherwise
    # collapse the z-scores to None and obscure the cold-start fix).
    for i, composite in enumerate([0.2, 0.5, 0.8]):
        _insert_graph(engine, f"g-other-{i}", talent_ids=["t-code-reader"])
        with engine.begin() as conn:
            conn.execute(
                sa.update(org_graphs)
                .where(org_graphs.c.id == f"g-other-{i}")
                .values(
                    raw_outcome={
                        "task_class": "different_class",
                        "axes": {
                            "ruff": composite,
                            "pytest": composite,
                            "ast": composite,
                            "composite": composite,
                        },
                        "graded_at": "2026-05-01",
                    },
                )
            )

    # `_good_grader_result` produces composite=1.0; the cross-class
    # priors are [0.2, 0.5, 0.8] (mean 0.5). 1.0 lies above the mean,
    # so the z-score is positive (and well-defined because stddev > 0).
    normalized = record_outcome_for_graph(
        "g-target",
        _good_grader_result(),
        task_class="code_refactor",
        engine=engine,
    )
    # M3.3 contract: cold-start cross-class fallback produces a NON-zero
    # composite z-score (above mean of cross-class priors).
    assert normalized["composite"] is not None
    assert normalized["composite"] > 0, (
        f"Expected positive cross-class z-score during cold-start; "
        f"got composite={normalized['composite']!r}. The M3.3 fallback "
        f"is the load-bearing fix here — if this regresses to 0, the "
        f"first 3 trials of every new task_class will run blind."
    )


def test_cold_start_fallback_skips_vacuous_axes():
    """v0.9 M4.1 (Adv M4 #3 finding B): cross-class fallback for
    bug-fix-specific axes (repro_red_to_green, regression_subset_green,
    bug_fix_composite) would land on priors that are all 1.0 vacuous
    in non-bug-fix grader paths → stddev=0 → MIN_STDDEV_FOR_SIGNAL
    returns None → matcher / Pareto / Thompson see no signal on the
    load-bearing axes during the first 3 bug-fix trials.

    The per-axis fix: detect vacuous cross-class pools and drop to
    empty (n<3 → z=0.0 via z_score) instead of using them. 0.0 is
    semantically "no data," which the matcher tolerates; None would
    be "data but degenerate," which silences the axis.

    Setup: 3 priors in `different_class` where composite has spread
    (passes the stddev gate) but bug_fix_composite is constantly 1.0
    (the vacuous case the M3.1 _bug_fix_composite produces for
    non-bug-fix rows). Target task_class has zero in-class rows —
    cold-start applies. Expectations:
      - composite z is non-zero (cross-class fallback used)
      - bug_fix_composite z is 0.0 (vacuous → empty → n<3 → 0.0)
        NOT None (which would mean the axis was poisoned).
    """
    engine = _seeded_engine_with_graph("g-target")
    # Cross-class priors with composite spread but vacuous
    # bug_fix_composite (constant 1.0 — the M3.1 non-bugfix default).
    for i, composite in enumerate([0.25, 0.5, 0.75]):
        _insert_graph(engine, f"g-other-{i}", talent_ids=["t-code-reader"])
        with engine.begin() as conn:
            conn.execute(
                sa.update(org_graphs)
                .where(org_graphs.c.id == f"g-other-{i}")
                .values(
                    raw_outcome={
                        "task_class": "code_refactor",
                        "axes": {
                            "ruff": composite, "pytest": composite,
                            "ast": composite, "composite": composite,
                            # vacuous-1.0 for non-bugfix rows (the M3.1
                            # _bug_fix_composite default).
                            "bug_fix_composite": 1.0,
                            "repro_red_to_green": 1.0,
                            "regression_subset_green": 1.0,
                        },
                        "graded_at": "2026-05-01",
                    },
                )
            )

    # Grade a bug-fix-shaped result against task_class="real_repo_bug_fix"
    # (no in-class priors → cold-start → per-axis fallback decision).
    bugfix_result = GraderResult(
        ruff_ok=True,
        pytest_ok=True,
        ast_validation={},
        raw={},
        repro_red_to_green=1.0,
        regression_subset_green=1.0,
    )
    normalized = record_outcome_for_graph(
        "g-target",
        bugfix_result,
        task_class="real_repo_bug_fix",
        engine=engine,
    )

    # M3.3 contract: composite has cross-class spread, so the z-score
    # is non-zero (the M3.3 cold-start fallback works for composite).
    assert normalized["composite"] is not None
    assert normalized["composite"] != 0.0

    # M4.1 contract: bug_fix_composite is vacuous in cross-class →
    # cold-start drops it to empty → z_score's n<3 path returns 0.0.
    # NOT None (which would silence the axis the M5 auto-merge gate
    # depends on).
    assert normalized["bug_fix_composite"] == 0.0, (
        f"Expected vacuous-cross-class axis to fall back to 0.0 (n<3 "
        f"semantics); got {normalized['bug_fix_composite']!r}. "
        f"None here means the M4.1 per-axis fallback regressed and "
        f"the matcher will see no signal on bug-fix axes for the "
        f"first 3 trials."
    )
    assert normalized["repro_red_to_green"] == 0.0
    assert normalized["regression_subset_green"] == 0.0


def test_within_class_isolation_resumes_after_bootstrap_window():
    """v0.9 M3.3 companion test: once the in-class pool has ≥
    MIN_PRIOR_N (=3) composite rows, the cross-class fallback turns
    off and strict within-class normalization resumes. This is the
    "step function on row count" the docstring promises — keeps the
    semantics easy to reason about (no smooth blend; cross-class
    contributes for the first 3 trials, NEVER after that).

    Setup: 3 in-class rows AT a known composite + 3 cross-class rows
    at a DIFFERENT composite. The z-score must be computed against
    the in-class distribution only — if cross-class leaked in, the
    mean would shift visibly."""
    engine = _seeded_engine_with_graph("g-target")
    # 3 in-class priors at composite [0.25, 0.5, 0.75] → mean=0.5,
    # sample stddev=0.25, so a new composite=1.0 has z=(1-0.5)/0.25=2.0
    # (within the Z_CLIP=3.0 cap, so we can read the actual z value).
    for i, composite in enumerate([0.25, 0.5, 0.75]):
        _insert_graph(engine, f"g-in-{i}", talent_ids=["t-code-reader"])
        with engine.begin() as conn:
            conn.execute(
                sa.update(org_graphs)
                .where(org_graphs.c.id == f"g-in-{i}")
                .values(
                    raw_outcome={
                        "task_class": "code_refactor",  # same as target
                        "axes": {
                            "ruff": composite, "pytest": composite,
                            "ast": composite, "composite": composite,
                        },
                        "graded_at": "2026-05-01",
                    },
                )
            )
    # 3 cross-class priors at composite=0.0 — would dramatically shift
    # the distribution if they leaked into the pool (mean would drop
    # from 0.5 to 0.25, stddev would increase to ~0.32, and the
    # observed z would change from 2.0 to ~2.37).
    for i in range(3):
        _insert_graph(engine, f"g-out-{i}", talent_ids=["t-code-reader"])
        with engine.begin() as conn:
            conn.execute(
                sa.update(org_graphs)
                .where(org_graphs.c.id == f"g-out-{i}")
                .values(
                    raw_outcome={
                        "task_class": "different_class",
                        "axes": {
                            "ruff": 0.0, "pytest": 0.0,
                            "ast": 0.0, "composite": 0.0,
                        },
                        "graded_at": "2026-05-01",
                    },
                )
            )

    normalized = record_outcome_for_graph(
        "g-target",
        _good_grader_result(),  # composite=1.0
        task_class="code_refactor",
        engine=engine,
    )
    # Strict within-class window: z=2.0 (within [-3,3] cap).
    # Leak window: z≈2.37 (also within cap but observably different).
    # A tight band around 2.0 is the discriminator.
    assert normalized["composite"] is not None
    assert 1.9 < normalized["composite"] < 2.1, (
        f"Expected strict within-class z≈2.0; got "
        f"{normalized['composite']:.3f}. If you see ≈2.37 here, the "
        f"M3.3 cross-class fallback is leaking past the bootstrap "
        f"window — check the MIN_PRIOR_N gate in _fetch_prior_axes."
    )


def test_appends_one_history_entry_per_member():
    engine = _seeded_engine_with_graph("g-h")
    record_outcome_for_graph(
        "g-h",
        _good_grader_result(),
        task_class="code_refactor",
        engine=engine,
    )

    with engine.connect() as conn:
        for tid in [
            "t-code-reader",
            "t-refactor-proposer",
            "t-test-runner",
            "t-lint-auditor",
        ]:
            history = conn.execute(
                sa.select(talents.c.performance_history).where(talents.c.id == tid)
            ).scalar_one()
            assert len(history) == 1
            entry = history[0]
            assert entry["graph_id"] == "g-h"
            assert entry["task_class"] == "code_refactor"
            assert "node_label" in entry
            assert "composite_z" in entry
            assert "graded_at" in entry

        # Talents NOT in this graph (planner, summarizer, regression) get nothing.
        history = conn.execute(
            sa.select(talents.c.performance_history).where(talents.c.id == "t-planner")
        ).scalar_one()
        assert history == []


def test_idempotency_overwrites_outcomes_but_appends_history():
    engine = _seeded_engine_with_graph("g-r")
    record_outcome_for_graph(
        "g-r", _good_grader_result(), task_class="code_refactor", engine=engine
    )
    record_outcome_for_graph(
        "g-r", _bad_grader_result(), task_class="code_refactor", engine=engine
    )

    # Latest outcome wins on org_graphs (bad refactor's axes).
    with engine.connect() as conn:
        row = conn.execute(
            sa.select(org_graphs).where(org_graphs.c.id == "g-r")
        ).one()
        history = conn.execute(
            sa.select(talents.c.performance_history).where(
                talents.c.id == "t-code-reader"
            )
        ).scalar_one()

    assert row.raw_outcome["axes"]["composite"] == 0.0  # bad result took over
    # But history has both events (append-only).
    assert len(history) == 2


def test_unknown_graph_id_raises():
    engine = _seeded_engine_with_graph("g-1")
    try:
        record_outcome_for_graph(
            "g-nonexistent",
            _good_grader_result(),
            task_class="code_refactor",
            engine=engine,
        )
    except ValueError as e:
        assert "g-nonexistent" in str(e)
    else:
        raise AssertionError("expected ValueError")


def test_change_applied_false_zeros_all_axes():
    """A 'good' grader result paired with change_applied=False must produce
    composite=0 — the grader was looking at the unchanged baseline."""
    engine = _seeded_engine_with_graph("g-noop")
    record_outcome_for_graph(
        "g-noop",
        _good_grader_result(),  # would otherwise score 1.0 across the board
        task_class="code_refactor",
        engine=engine,
        change_applied=False,
        no_op_reason="proposer emitted no detectable diff",
    )
    with engine.connect() as conn:
        row = conn.execute(
            sa.select(org_graphs).where(org_graphs.c.id == "g-noop")
        ).one()
    # All axes (v0.1 + v0.7 additive) must zero out under no-op.
    for axis in AXES:
        assert row.raw_outcome["axes"][axis] == 0.0, axis
    assert row.raw_outcome["change_applied"] is False
    assert row.raw_outcome["no_op_reason"] == "proposer emitted no detectable diff"


def test_change_applied_default_true_preserves_grader():
    """Sanity: existing callers (no change_applied param) work as before."""
    engine = _seeded_engine_with_graph("g-keep")
    record_outcome_for_graph(
        "g-keep",
        _good_grader_result(),
        task_class="code_refactor",
        engine=engine,
    )
    with engine.connect() as conn:
        row = conn.execute(
            sa.select(org_graphs).where(org_graphs.c.id == "g-keep")
        ).one()
    assert row.raw_outcome["axes"]["composite"] == 1.0
    assert row.raw_outcome["change_applied"] is True


# ---------------------------------------------------------------------------
# v0.6-B Revise step: supersession tests
# ---------------------------------------------------------------------------


def _partial_pass_grader_result() -> GraderResult:
    """Composite = 2/3 ≈ 0.67 (ruff fails, pytest+AST pass).

    Canonical 'partial-pass parent' shape that drove the v0.4 csv-quote
    regression and motivated v0.5's quality gate + v0.6-B's Revise step.
    """
    return GraderResult(
        ruff_ok=False,
        pytest_ok=True,
        ast_validation={
            "auth.py": {
                "login": {
                    "function_preserved": True,
                    "signature_match": True,
                    "node_count_delta": 0,
                },
            },
        },
        raw={"ruff": "", "pytest": ""},
    )


def _insert_parent_with_outcome(
    engine,
    graph_id: str,
    *,
    composite: float,
    parent_graph_id: str | None = None,
):
    """Insert a single-talent graph with a pre-set `raw_outcome` so the
    Revise step has something to compare against."""
    with engine.begin() as conn:
        conn.execute(
            org_graphs.insert().values(
                id=graph_id,
                task_signature_v2={
                    "embedding": "",
                    "tool_requirements": [],
                    "decision_depth": "multi-step",
                    "output_modality": "code-patch",
                },
                runtime_config={"runtime": "langgraph", "topology": "linear"},
                parent_graph_id=parent_graph_id,
                raw_outcome={
                    "task_class": "code_refactor",
                    "axes": {
                        "ruff": composite,
                        "pytest": composite,
                        "ast": composite,
                        "composite": composite,
                    },
                    "change_applied": composite > 0,
                    "graded_at": "2026-05-14",
                },
                outcome_metrics_normalized={"composite": composite},
            )
        )
        conn.execute(
            org_nodes.insert().values(
                graph_id=graph_id,
                talent_id="t-code-reader",
                node_label="reader",
                ordinal=0,
            )
        )


def test_recorder_marks_parent_superseded_when_child_outperforms():
    """v0.6-B: child composite 1.0 beats parent composite 0.67. After
    record, parent.superseded_by must point at the child and revise_reason
    must be non-empty."""
    engine = _seeded_engine_with_graph("g-child")
    _insert_parent_with_outcome(engine, "g-parent", composite=0.67)
    with engine.begin() as conn:
        conn.execute(
            sa.update(org_graphs)
            .where(org_graphs.c.id == "g-child")
            .values(parent_graph_id="g-parent")
        )

    record_outcome_for_graph(
        "g-child",
        _good_grader_result(),
        task_class="code_refactor",
        engine=engine,
    )

    with engine.connect() as conn:
        parent = conn.execute(
            sa.select(
                org_graphs.c.superseded_by, org_graphs.c.revise_reason
            ).where(org_graphs.c.id == "g-parent")
        ).one()
    assert parent.superseded_by == "g-child"
    assert parent.revise_reason and "g-child" in parent.revise_reason


def test_recorder_does_not_supersede_when_child_underperforms():
    """v0.6-B: child composite 0.67 is worse than parent's 1.0 — parent
    stays unsuperseded."""
    engine = _seeded_engine_with_graph("g-child")
    _insert_parent_with_outcome(engine, "g-parent", composite=1.0)
    with engine.begin() as conn:
        conn.execute(
            sa.update(org_graphs)
            .where(org_graphs.c.id == "g-child")
            .values(parent_graph_id="g-parent")
        )

    record_outcome_for_graph(
        "g-child",
        _partial_pass_grader_result(),
        task_class="code_refactor",
        engine=engine,
    )

    with engine.connect() as conn:
        parent = conn.execute(
            sa.select(
                org_graphs.c.superseded_by, org_graphs.c.revise_reason
            ).where(org_graphs.c.id == "g-parent")
        ).one()
    assert parent.superseded_by is None
    assert parent.revise_reason is None


def test_recorder_chains_supersession_when_grandchild_outperforms():
    """v0.6-B: lineage parent (0.5) → A (force composite 0.8) → B (1.0).
    parent.superseded_by becomes A, then A.superseded_by becomes B. The
    chain walks forward; we never demote a superseder."""
    engine = _seeded_engine_with_graph("g-A")
    _insert_parent_with_outcome(engine, "g-parent", composite=0.5)
    _insert_parent_with_outcome(engine, "g-B-stub", composite=0.0)
    with engine.begin() as conn:
        conn.execute(
            sa.update(org_graphs)
            .where(org_graphs.c.id == "g-A")
            .values(parent_graph_id="g-parent")
        )

    record_outcome_for_graph(
        "g-A",
        _good_grader_result(),
        task_class="code_refactor",
        engine=engine,
    )
    # Force A's raw composite to 0.8 for the next assertion to be clean.
    with engine.begin() as conn:
        a_outcome = conn.execute(
            sa.select(org_graphs.c.raw_outcome).where(org_graphs.c.id == "g-A")
        ).scalar_one()
        a_outcome = dict(a_outcome)
        a_outcome["axes"] = dict(a_outcome["axes"])
        a_outcome["axes"]["composite"] = 0.8
        conn.execute(
            sa.update(org_graphs)
            .where(org_graphs.c.id == "g-A")
            .values(raw_outcome=a_outcome)
        )

    with engine.connect() as conn:
        parent_after_A = conn.execute(
            sa.select(org_graphs.c.superseded_by).where(
                org_graphs.c.id == "g-parent"
            )
        ).scalar_one()
    assert parent_after_A == "g-A"

    with engine.begin() as conn:
        conn.execute(
            sa.update(org_graphs)
            .where(org_graphs.c.id == "g-B-stub")
            .values(
                parent_graph_id="g-A",
                raw_outcome=None,
                outcome_metrics_normalized=None,
            )
        )
    record_outcome_for_graph(
        "g-B-stub",
        _good_grader_result(),
        task_class="code_refactor",
        engine=engine,
    )

    with engine.connect() as conn:
        a_row = conn.execute(
            sa.select(
                org_graphs.c.superseded_by, org_graphs.c.revise_reason
            ).where(org_graphs.c.id == "g-A")
        ).one()
    assert a_row.superseded_by == "g-B-stub"
    assert a_row.revise_reason and "g-B-stub" in a_row.revise_reason

    with engine.connect() as conn:
        parent_final = conn.execute(
            sa.select(org_graphs.c.superseded_by).where(
                org_graphs.c.id == "g-parent"
            )
        ).scalar_one()
    assert parent_final == "g-A"


def test_revise_reason_text_includes_both_composites():
    """v0.6-B: `revise_reason` must include the child's and incumbent's raw
    composite numbers — the load-bearing 'why' for future debugging."""
    engine = _seeded_engine_with_graph("g-child")
    _insert_parent_with_outcome(engine, "g-parent", composite=0.67)
    with engine.begin() as conn:
        conn.execute(
            sa.update(org_graphs)
            .where(org_graphs.c.id == "g-child")
            .values(parent_graph_id="g-parent")
        )

    record_outcome_for_graph(
        "g-child",
        _good_grader_result(),
        task_class="code_refactor",
        engine=engine,
    )

    with engine.connect() as conn:
        reason = conn.execute(
            sa.select(org_graphs.c.revise_reason).where(
                org_graphs.c.id == "g-parent"
            )
        ).scalar_one()
    assert "1.00" in reason
    assert "0.67" in reason
    assert "g-child" in reason


def test_recorder_no_parent_leaves_state_untouched():
    """v0.6-B: a root graph (no parent_graph_id) should not touch any
    supersession state, even if unrelated graphs exist in the DB."""
    engine = _seeded_engine_with_graph("g-root")
    _insert_parent_with_outcome(engine, "g-unrelated", composite=0.5)

    record_outcome_for_graph(
        "g-root",
        _good_grader_result(),
        task_class="code_refactor",
        engine=engine,
    )

    with engine.connect() as conn:
        unrelated = conn.execute(
            sa.select(
                org_graphs.c.superseded_by, org_graphs.c.revise_reason
            ).where(org_graphs.c.id == "g-unrelated")
        ).one()
    assert unrelated.superseded_by is None
    assert unrelated.revise_reason is None


# ---------------------------------------------------------------------------
# v0.6-C Thompson sampling: counter updates on the parent
# ---------------------------------------------------------------------------


def _insert_graph_with_parent(
    engine,
    *,
    parent_id: str,
    parent_composite: float,
    child_id: str,
) -> None:
    """Insert a graded parent + an ungraded child pointing at it.
    A subsequent `record_outcome_for_graph(child_id, ...)` will fire the
    v0.6-C alpha/beta update on the parent."""
    with engine.begin() as conn:
        conn.execute(
            org_graphs.insert().values(
                id=parent_id,
                task_signature_v2={
                    "embedding": "",
                    "tool_requirements": [],
                    "decision_depth": "multi-step",
                    "output_modality": "code-patch",
                },
                runtime_config={"runtime": "langgraph", "topology": "linear"},
                raw_outcome={
                    "task_class": "code_refactor",
                    "axes": {
                        "ruff": parent_composite,
                        "pytest": parent_composite,
                        "ast": parent_composite,
                        "composite": parent_composite,
                    },
                    "change_applied": True,
                    "graded_at": "2026-05-14",
                },
            )
        )
        conn.execute(
            org_nodes.insert().values(
                graph_id=parent_id,
                talent_id="t-code-reader",
                node_label="reader",
                ordinal=0,
            )
        )
        conn.execute(
            org_graphs.insert().values(
                id=child_id,
                task_signature_v2={
                    "embedding": "",
                    "tool_requirements": [],
                    "decision_depth": "multi-step",
                    "output_modality": "code-patch",
                },
                runtime_config={"runtime": "langgraph", "topology": "linear"},
                parent_graph_id=parent_id,
            )
        )
        conn.execute(
            org_nodes.insert().values(
                graph_id=child_id,
                talent_id="t-code-reader",
                node_label="reader",
                ordinal=0,
            )
        )


def _parent_counters(engine, parent_id: str) -> tuple[int, int]:
    with engine.connect() as conn:
        row = conn.execute(
            sa.select(org_graphs.c.alpha, org_graphs.c.beta).where(
                org_graphs.c.id == parent_id
            )
        ).one()
    return row.alpha, row.beta


def test_recorder_increments_alpha_on_child_success():
    """v0.6-C: child raw composite strictly beats parent's → alpha++."""
    engine = make_engine("sqlite:///:memory:")
    create_all(engine)
    seed_talents_into(engine)
    _insert_graph_with_parent(
        engine, parent_id="g-parent", parent_composite=0.5, child_id="g-child"
    )

    assert _parent_counters(engine, "g-parent") == (1, 1)

    record_outcome_for_graph(
        "g-child",
        _good_grader_result(),
        task_class="code_refactor",
        engine=engine,
    )

    alpha, beta = _parent_counters(engine, "g-parent")
    assert (alpha, beta) == (2, 1)


def test_recorder_increments_beta_on_child_failure():
    """v0.6-C: child raw composite strictly worse than parent's → beta++."""
    engine = make_engine("sqlite:///:memory:")
    create_all(engine)
    seed_talents_into(engine)
    _insert_graph_with_parent(
        engine, parent_id="g-parent", parent_composite=1.0, child_id="g-child"
    )

    record_outcome_for_graph(
        "g-child",
        _bad_grader_result(),
        task_class="code_refactor",
        engine=engine,
    )

    alpha, beta = _parent_counters(engine, "g-parent")
    assert (alpha, beta) == (1, 2)


def test_recorder_increments_alpha_on_tie():
    """v0.6-C: tie counts as success (didn't regress) → alpha++."""
    engine = make_engine("sqlite:///:memory:")
    create_all(engine)
    seed_talents_into(engine)
    _insert_graph_with_parent(
        engine, parent_id="g-parent", parent_composite=1.0, child_id="g-child"
    )

    record_outcome_for_graph(
        "g-child",
        _good_grader_result(),
        task_class="code_refactor",
        engine=engine,
    )

    alpha, beta = _parent_counters(engine, "g-parent")
    assert (alpha, beta) == (2, 1)


def test_recorder_skips_thompson_update_when_no_parent():
    """v0.6-C: a root child (no parent_graph_id) leaves all counters at
    their (1,1) defaults and doesn't crash."""
    engine = _seeded_engine_with_graph("g-orphan")

    record_outcome_for_graph(
        "g-orphan",
        _good_grader_result(),
        task_class="code_refactor",
        engine=engine,
    )

    alpha, beta = _parent_counters(engine, "g-orphan")
    assert (alpha, beta) == (1, 1)


# ---------------------------------------------------------------------------
# v0.7-grader-continuous: additive continuous axes
# ---------------------------------------------------------------------------


def _partial_pytest_grader_result(
    *, passed: int, failed: int, errors: int = 0
) -> GraderResult:
    """GraderResult shaped like a real partial-pass: 2-of-3 tests passing,
    ruff clean, AST clean. The canonical 'finer signal than 1/3' shape."""
    return GraderResult(
        ruff_ok=True,
        pytest_ok=failed == 0 and errors == 0,
        ast_validation={
            "auth.py": {
                "login": {
                    "function_preserved": True,
                    "signature_match": True,
                    "node_count_delta": 0,
                },
            },
        },
        raw={"ruff": "", "pytest": ""},
        pytest_passed=passed,
        pytest_failed=failed,
        pytest_errors=errors,
        ruff_violations=0,
    )


def test_ruff_fraction_decay_1_over_one_plus_n():
    """1 / (1 + violations): 0→1.0, 1→0.5, 3→0.25, etc."""
    clean = GraderResult(
        ruff_ok=True, pytest_ok=True, raw={}, ruff_violations=0
    )
    one = GraderResult(
        ruff_ok=False, pytest_ok=True, raw={}, ruff_violations=1
    )
    three = GraderResult(
        ruff_ok=False, pytest_ok=True, raw={}, ruff_violations=3
    )
    assert _ruff_fraction(clean) == 1.0
    assert _ruff_fraction(one) == 0.5
    assert _ruff_fraction(three) == 0.25


def test_ruff_fraction_falls_back_to_binary_when_count_missing():
    """Pre-v0.7 callers (ruff_violations=None) → mirror the binary flag."""
    legacy_ok = GraderResult(ruff_ok=True, pytest_ok=True, raw={})
    legacy_bad = GraderResult(ruff_ok=False, pytest_ok=True, raw={})
    assert _ruff_fraction(legacy_ok) == 1.0
    assert _ruff_fraction(legacy_bad) == 0.0


def test_pytest_fraction_passed_over_total():
    """2 passed + 1 failed → 2/3 ≈ 0.667 (the headline motivation)."""
    r = _partial_pytest_grader_result(passed=2, failed=1)
    assert _pytest_fraction(r) == pytest.approx(2 / 3)


def test_pytest_fraction_collection_error_counts_against():
    """1 passed + 0 failed + 2 errors → 1/3 ≈ 0.333."""
    r = _partial_pytest_grader_result(passed=1, failed=0, errors=2)
    assert _pytest_fraction(r) == pytest.approx(1 / 3)


def test_pytest_fraction_skipped_excluded_from_denominator():
    """Skipped tests are neither evidence-for nor evidence-against — they
    do not count toward the denominator (otherwise a saboteur could
    depress the score with @pytest.mark.skip)."""
    r = GraderResult(
        ruff_ok=True,
        pytest_ok=True,
        raw={},
        pytest_passed=1,
        pytest_failed=0,
        pytest_skipped=99,
    )
    # 1 / (1 + 0 + 0) = 1.0; 99 skipped do nothing.
    assert _pytest_fraction(r) == 1.0


def test_pytest_fraction_empty_suite_falls_back_to_binary():
    """No tests at all in the suite (pytest exits 0 with 'no tests ran')
    → defer to the binary pytest_ok rather than divide by zero."""
    empty_ok = GraderResult(
        ruff_ok=True, pytest_ok=True, raw={}, pytest_passed=0
    )
    empty_fail = GraderResult(
        ruff_ok=True, pytest_ok=False, raw={}, pytest_passed=0
    )
    assert _pytest_fraction(empty_ok) == 1.0
    assert _pytest_fraction(empty_fail) == 0.0


def test_grader_axes_v01_unchanged_with_partial_pytest():
    """v0.1 axes MUST match the pre-registered formula even when v0.7
    counts add finer detail. Same `pytest_ok=False` → same `pytest=0.0`."""
    r = _partial_pytest_grader_result(passed=2, failed=1)
    axes = grader_result_to_axes(r)
    # v0.1: pytest_ok=False → pytest=0; composite = (1 + 0 + 1)/3
    assert axes["pytest"] == 0.0
    assert axes["composite"] == pytest.approx(2 / 3)
    # v0.7: pytest_fraction = 2/3; composite_fg = (1 + 2/3 + 1)/3
    assert axes["pytest_fraction"] == pytest.approx(2 / 3)
    assert axes["composite_fine_grained"] == pytest.approx((1 + 2 / 3 + 1) / 3)
    # v0.7 ruff_fraction == 1.0 (clean) — mirrors v0.1 ruff.
    assert axes["ruff_fraction"] == 1.0


def test_grader_axes_keys_match_AXES_tuple():
    """Recorder's AXES tuple is the single source of truth for what gets
    z-scored and written. The dict from grader_result_to_axes must list
    exactly those keys."""
    axes = grader_result_to_axes(_good_grader_result())
    assert set(axes.keys()) == set(AXES)


def test_composite_fine_grained_persisted_in_raw_outcome():
    """End-to-end: the new axes round-trip through the recorder."""
    engine = _seeded_engine_with_graph("g-fg")
    record_outcome_for_graph(
        "g-fg",
        _partial_pytest_grader_result(passed=2, failed=1),
        task_class="code_refactor",
        engine=engine,
    )
    with engine.connect() as conn:
        row = conn.execute(
            sa.select(org_graphs).where(org_graphs.c.id == "g-fg")
        ).one()
    axes = row.raw_outcome["axes"]
    # v0.1 frozen — discrete 1/3 buckets stays put.
    assert axes["composite"] == pytest.approx(2 / 3)
    # v0.7 additive — finer than 1/3 because pytest_fraction = 2/3.
    assert axes["composite_fine_grained"] == pytest.approx((1 + 2 / 3 + 1) / 3)
    assert axes["pytest_fraction"] == pytest.approx(2 / 3)
    assert axes["ruff_fraction"] == 1.0


def test_v07_axes_are_zeroed_on_no_op():
    """When change_applied=False, ALL axes (v0.1 + v0.7 + v0.8) must zero
    out — the continuous and diagnostic axes need the same no-op
    safeguard as the binary ones, or a clean baseline would look like a
    partial-pass refactor and the matcher would reward do-nothing orgs.

    v0.8 extension: the new `diff_lines` / `files_touched` axes also
    must zero out under no-op. A do-nothing proposer might otherwise
    register `diff_lines=0` (parsed as "no diff" → 0.0) which is
    technically already zero — but if any future helper computes diff
    stats from disk (not from the proposer's emitted blob) we'd see a
    non-zero "noop with N files touched" row. AXES iteration here is
    the single load-bearing invariant: every axis MUST zero on no-op.
    """
    engine = _seeded_engine_with_graph("g-noop-v7")
    # Build a partial-pytest result that ALSO carries diff shape stats,
    # so we're truly exercising the v0.8 axes (not just the v0.1/v0.7
    # ones that the v0.7 test already covered).
    grader = _partial_pytest_grader_result(passed=2, failed=1)
    grader.diff_added_lines = 5
    grader.diff_removed_lines = 3
    grader.diff_files_touched = 2
    record_outcome_for_graph(
        "g-noop-v7",
        grader,
        task_class="code_refactor",
        engine=engine,
        change_applied=False,
        no_op_reason="proposer emitted no detectable diff",
    )
    with engine.connect() as conn:
        row = conn.execute(
            sa.select(org_graphs).where(org_graphs.c.id == "g-noop-v7")
        ).one()
    for axis in AXES:
        assert row.raw_outcome["axes"][axis] == 0.0, axis


# ---------------------------------------------------------------------------
# v0.8-diagnostic-dims: per-axis behavior of the new diagnostic dimensions
# ---------------------------------------------------------------------------


def test_v08_diff_lines_axis_is_added_plus_removed():
    """`diff_lines = max(added + removed, 1)`. 7 + 3 = 10."""
    grader = _good_grader_result()
    grader.diff_added_lines = 7
    grader.diff_removed_lines = 3
    grader.diff_files_touched = 1
    axes = grader_result_to_axes(grader)
    assert axes["diff_lines"] == 10.0
    assert axes["files_touched"] == 1.0


def test_v08_diff_lines_floor_of_one_when_diff_supplied_but_empty():
    """An edge case: caller supplied a diff that parsed to 0 added +
    0 removed (e.g. a file-mode-only flip). diff_lines floors at 1.0
    so /0-sensitive downstream consumers don't NaN."""
    grader = _good_grader_result()
    grader.diff_added_lines = 0
    grader.diff_removed_lines = 0
    grader.diff_files_touched = 1
    axes = grader_result_to_axes(grader)
    assert axes["diff_lines"] == 1.0


def test_v08_diff_lines_zero_when_no_diff_supplied():
    """No diff at all (all three shape fields are None) → 0.0, NOT 1.0.
    The 'no information' signal is distinct from 'diff parsed to zero'."""
    grader = _good_grader_result()
    # Defaults already leave shape fields as None — assert that explicitly.
    assert grader.diff_added_lines is None
    axes = grader_result_to_axes(grader)
    assert axes["diff_lines"] == 0.0
    assert axes["files_touched"] == 0.0


def test_v08_axes_appear_in_AXES_tuple():
    """The recorder uses AXES as the single source of truth for
    z-scoring and storage. The new axes must be present."""
    assert "diff_lines" in AXES
    assert "files_touched" in AXES


def test_v08_composite_unchanged_when_diff_shape_present():
    """The v0.1 composite and v0.7 fine-grained composite are FROZEN.
    Adding diff_lines / files_touched values must not perturb either.
    This is the load-bearing 'no Goodhart' invariant — if these axes
    were folded into composite, the system would learn to keep patches
    small instead of correct."""
    grader_a = _good_grader_result()
    grader_b = _good_grader_result()
    grader_b.diff_added_lines = 100
    grader_b.diff_removed_lines = 100
    grader_b.diff_files_touched = 10
    axes_a = grader_result_to_axes(grader_a)
    axes_b = grader_result_to_axes(grader_b)
    assert axes_a["composite"] == axes_b["composite"]
    assert axes_a["composite_fine_grained"] == axes_b["composite_fine_grained"]
    # And the diagnostic axes ARE different (sanity).
    assert axes_a["diff_lines"] != axes_b["diff_lines"]


def test_v08_axes_persisted_in_raw_outcome():
    """End-to-end: v0.8 axes round-trip through the recorder into the
    persisted raw_outcome blob, ready for backfill analysis."""
    engine = _seeded_engine_with_graph("g-v08-rt")
    grader = _good_grader_result()
    grader.diff_added_lines = 12
    grader.diff_removed_lines = 4
    grader.diff_files_touched = 2
    record_outcome_for_graph(
        "g-v08-rt", grader, task_class="code_refactor", engine=engine,
    )
    with engine.connect() as conn:
        row = conn.execute(
            sa.select(org_graphs).where(org_graphs.c.id == "g-v08-rt")
        ).one()
    axes = row.raw_outcome["axes"]
    assert axes["diff_lines"] == 16.0
    assert axes["files_touched"] == 2.0
    # And the v0.1 composite is byte-identical to a no-diff-shape grader.
    assert axes["composite"] == 1.0


# ---------------------------------------------------------------------------
# v0.7-fts-patch-content: recorder writes patch_diff into the FTS5 index
# ---------------------------------------------------------------------------


def test_recorder_writes_patch_diff_into_fts_index(tmp_path):
    """v0.7: `record_outcome_for_graph` reads the canonical patch.diff
    off disk and pushes it into `org_graphs_fts.patch_diff`. This is the
    write-side wiring for the new BM25 ranking surface.

    The conftest fixture redirects the artifacts root to a per-test
    tmp_path; we lay down a patch.diff there before calling the recorder,
    then assert the FTS5 row picked it up.
    """
    from liquid_org.store.artifacts import (
        default_artifacts_root,
        write_patch_artifact,
    )
    from liquid_org.store.fts_index import FTS_TABLE_NAME, index_graph_signature

    engine = _seeded_engine_with_graph("g-fts")
    # Pre-stage the FTS row at compose time (mirrors `_persist_new_graph`).
    index_graph_signature(engine, "g-fts", embedding="task prose")
    # Lay the patch on disk — must use the redirected artifacts root.
    write_patch_artifact(
        "g-fts",
        diff="diff --git a/m.py b/m.py\n+ def UniqueShapeToken(): pass",
        apply_ok=True,
        apply_message="ok",
        root=default_artifacts_root(),
    )

    record_outcome_for_graph(
        "g-fts",
        _good_grader_result(),
        task_class="code_refactor",
        engine=engine,
    )

    with engine.connect() as conn:
        row = conn.exec_driver_sql(
            f"SELECT embedding, patch_diff FROM {FTS_TABLE_NAME} "
            f"WHERE graph_id = ?",
            ("g-fts",),
        ).fetchone()
    assert row is not None
    assert row[0] == "task prose"
    assert "UniqueShapeToken" in row[1]


# ---------------------------------------------------------------------------
# v0.8.1 stddev-collapse guard: end-to-end through the recorder
# ---------------------------------------------------------------------------


def test_v081_collapsed_priors_normalize_composite_to_none():
    """v0.8.1 stddev-collapse guard on `z_score` + v1.5 COMPOUNDING-2
    monoculture-window fallback in `_fetch_prior_axes`.

    Setup: 5 graphs in `code_refactor` with composite=1.0 (the
    self-mod monoculture shape — 7/7 graphs at exactly 1.0 with stddev
    collapse). The 6th graph is recorded.

    Pre-v0.8.1: composite collapsed to 0.0 (silent "exactly average").
    v0.8.1: composite became None (degenerate-prior signal).
    v1.5 R2: the COMPOUNDING-2 monoculture window is SCOPED to
    task_class == "self_mod". This row is `code_refactor`, so the
    monoculture window does NOT fire — the function keeps the strict
    pre-COMPOUNDING-2 (main) contract: the degenerate in-class pool
    flows straight to normalize.z_score → None. A degenerate
    non-self_mod corpus must record None, NOT 0.0 and NOT a
    cross-class-derived number (byte-identity with main).
    """
    engine = _seeded_engine_with_graph("g-target")
    # 5 identical priors in the same task_class — well above MIN_PRIOR_N
    # (3) and far enough that the n<3 path can't accidentally explain
    # away the test if MIN_PRIOR_N ever gets bumped.
    for i in range(5):
        _insert_graph(engine, f"g-flat-{i}", talent_ids=["t-code-reader"])
        with engine.begin() as conn:
            conn.execute(
                sa.update(org_graphs)
                .where(org_graphs.c.id == f"g-flat-{i}")
                .values(
                    raw_outcome={
                        "task_class": "code_refactor",
                        "axes": {
                            # Every axis identical across all 5 priors →
                            # every z-score is degenerate. (We deliberately
                            # use composite=1.0 here, NOT 0.333, to match
                            # the self-mod monoculture shape from the
                            # reviewer's complaint.)
                            "ruff": 1.0,
                            "pytest": 1.0,
                            "ast": 1.0,
                            "composite": 1.0,
                        },
                        "graded_at": "2026-05-01",
                    },
                )
            )

    normalized = record_outcome_for_graph(
        "g-target",
        _good_grader_result(),
        task_class="code_refactor",
        engine=engine,
    )

    # v1.5 R2: monoculture window is self_mod-only → this code_refactor
    # row keeps the strict in-class (main) contract → degenerate priors
    # → None on every collapsed axis.
    for axis in ("ruff", "pytest", "ast", "composite"):
        assert normalized[axis] is None, (
            f"{axis}: degenerate priors must produce None for a "
            f"non-self_mod task_class (main contract); "
            f"got {normalized[axis]!r}"
        )
    # The dict KEY shape is unchanged — every axis in AXES is still
    # present.
    assert set(normalized.keys()) == set(AXES)

    # The persisted JSON blob mirrors the in-memory dict — None survives
    # the SQLAlchemy JSON round-trip.
    with engine.connect() as conn:
        row = conn.execute(
            sa.select(org_graphs).where(org_graphs.c.id == "g-target")
        ).one()
    assert row.outcome_metrics_normalized["composite"] is None


def test_v081_sub_floor_stddev_also_returns_none():
    """v0.8.1 boundary: priors with stddev strictly < MIN_STDDEV_FOR_SIGNAL
    (0.05) but > 0 must still collapse to None. This catches the
    floating-point-noise case where 'identical' priors round-trip
    through JSON with tiny jitter, or the case where someone records 5
    composite=1.0 graphs and one composite=0.99 (real spread but tiny).
    """
    from liquid_org.feedback.normalize import MIN_STDDEV_FOR_SIGNAL, z_score

    # Hand-picked priors with stddev ≈ 0.0408 — below the 0.05 floor.
    # Sanity: this is real, non-degenerate variance (not numeric noise).
    priors = [1.0, 1.0, 1.0, 1.0, 0.9]
    # mean = 0.98; variance (n-1) = (4 * 0.02^2 + 0.08^2) / 4 = (4*0.0004 + 0.0064)/4
    #             = 0.008/4 = 0.002 → stddev ≈ 0.04472
    import math
    n = len(priors)
    mean = sum(priors) / n
    sd = math.sqrt(sum((x - mean) ** 2 for x in priors) / (n - 1))
    assert 0 < sd < MIN_STDDEV_FOR_SIGNAL, (
        f"test setup broken: stddev {sd} not in (0, {MIN_STDDEV_FOR_SIGNAL})"
    )
    assert z_score(1.0, priors) is None
    # And a deliberately above-floor case still returns a real z.
    big_spread = [0.0, 0.5, 1.0]
    assert isinstance(z_score(0.5, big_spread), float)


def test_v081_non_collapsed_axes_still_get_numeric_z_score():
    """v0.8.1 + v1.5 R2: per-axis behavior for a NON-self_mod
    task_class.

    The COMPOUNDING-2 monoculture window is scoped to
    task_class == "self_mod", so this `code_refactor` row keeps the
    strict pre-COMPOUNDING-2 (main) per-axis contract: the collapse
    guard fires PER AXIS — axes whose priors have real spread keep
    returning numeric z-scores; composite/ruff (degenerate) return
    None. The 'self-mod monoculture' shape collapses composite/ruff/
    pytest but leaves diff_lines varied; that mixed-shape persists
    through the recorder.
    """
    engine = _seeded_engine_with_graph("g-mix")
    # 5 priors with identical composite/ruff/pytest/ast (collapse)
    # but varied diff_lines (1, 5, 10, 50, 100) (real spread).
    for i, n_lines in enumerate([1.0, 5.0, 10.0, 50.0, 100.0]):
        _insert_graph(engine, f"g-mix-prior-{i}", talent_ids=["t-code-reader"])
        with engine.begin() as conn:
            conn.execute(
                sa.update(org_graphs)
                .where(org_graphs.c.id == f"g-mix-prior-{i}")
                .values(
                    raw_outcome={
                        "task_class": "code_refactor",
                        "axes": {
                            "ruff": 1.0, "pytest": 1.0, "ast": 1.0,
                            "composite": 1.0,
                            "diff_lines": n_lines,
                            "files_touched": 1.0,
                            "coverage_changed_lines": 1.0,
                        },
                        "graded_at": "2026-05-01",
                    },
                )
            )

    grader = _good_grader_result()
    grader.diff_added_lines = 20
    grader.diff_removed_lines = 10
    grader.diff_files_touched = 1
    normalized = record_outcome_for_graph(
        "g-mix", grader, task_class="code_refactor", engine=engine,
    )
    # v1.5 R2: monoculture window is self_mod-only → this code_refactor
    # row keeps the strict main contract → degenerate composite/ruff
    # collapse to None (per-axis collapse guard), not 0.0.
    assert normalized["composite"] is None
    assert normalized["ruff"] is None
    # Spread axis → numeric. diff_lines has in-class spread.
    # mean of [1,5,10,50,100]≈33.2; current=30 → small negative z;
    # just assert it's a float.
    assert isinstance(normalized["diff_lines"], float), (
        f"diff_lines lost its numeric z when other axes collapsed; "
        f"got {normalized['diff_lines']!r}"
    )


def test_v081_first_run_with_no_priors_still_returns_zero_not_none():
    """v0.8.1 invariant: the n<3 branch is UNCHANGED. First-run graphs
    (no priors at all in the task_class) still get 0.0 — not None.
    The collapse guard only fires when MIN_PRIOR_N priors exist and
    they're degenerate. This preserves the v0.1 'first run' semantics
    that `tests/test_dogfood.py::test_clean_refactor_applies_grades`
    relies on."""
    engine = _seeded_engine_with_graph("g-fresh")
    normalized = record_outcome_for_graph(
        "g-fresh",
        _good_grader_result(),
        task_class="code_refactor",
        engine=engine,
    )
    # Every axis is 0.0 (n<3 path), not None (would require degenerate
    # but >= MIN_PRIOR_N).
    for axis in AXES:
        assert normalized[axis] == 0.0, (
            f"{axis}: first-run normalized must be 0.0 (n<3 path), "
            f"got {normalized[axis]!r}"
        )


# ---------------------------------------------------------------------------
# v1.5 COMPOUNDING-2: monoculture-window cross-class fallback
# ---------------------------------------------------------------------------


def _insert_outcome_row(engine, graph_id: str, *, task_class: str, axes: dict):
    """Test helper: insert a graph row and stamp it with a raw_outcome
    in one place so the monoculture-window tests below stay legible."""
    _insert_graph(engine, graph_id, talent_ids=["t-code-reader"])
    with engine.begin() as conn:
        conn.execute(
            sa.update(org_graphs)
            .where(org_graphs.c.id == graph_id)
            .values(
                raw_outcome={
                    "task_class": task_class,
                    "axes": axes,
                    "graded_at": "2026-05-01",
                },
            )
        )


def test_monoculture_window_falls_back_to_cross_class():
    """v1.5 COMPOUNDING-2: 7 in-class self_mod priors at composite=1.0
    (stddev=0, monoculture pool) + 5 cross-class code_refactor priors
    with composite spread. The 8th self_mod row's normalized composite
    must be a real finite float (cross-class fallback fired) rather
    than None (the silent-no-signal state that would have blinded the
    matcher / Pareto / Thompson layers under pre-COMPOUNDING-2 contract).
    """
    engine = _seeded_engine_with_graph("g-self-mod-8")
    # In-class self_mod monoculture (7 rows; well above MIN_PRIOR_N=3
    # but well below MAX_IN_CLASS_POOL=50).
    for i in range(7):
        _insert_outcome_row(
            engine,
            f"g-sm-prior-{i}",
            task_class="self_mod",
            axes={
                "ruff": 1.0, "pytest": 1.0, "ast": 1.0,
                "composite": 1.0,
            },
        )
    # Cross-class code_refactor priors with real spread on composite.
    for i, comp in enumerate([0.3, 0.45, 0.6, 0.75, 0.9]):
        _insert_outcome_row(
            engine,
            f"g-cr-prior-{i}",
            task_class="code_refactor",
            axes={
                "ruff": comp, "pytest": comp, "ast": comp,
                "composite": comp,
            },
        )

    normalized = record_outcome_for_graph(
        "g-self-mod-8",
        _good_grader_result(),  # composite=1.0
        task_class="self_mod",
        engine=engine,
    )

    # The headline assertion: monoculture window fired, cross-class
    # had real spread → composite z is a finite float (not None).
    assert normalized["composite"] is not None, (
        "monoculture-window fallback did not fire — composite is None, "
        "which would silently blind matcher / Pareto / Thompson to "
        "any future regression."
    )
    assert isinstance(normalized["composite"], float)
    # 1.0 is above the cross-class mean of 0.6 → positive z.
    assert normalized["composite"] > 0


def test_late_regression_is_visible_after_monoculture():
    """v1.5 COMPOUNDING-2 user-facing payoff: 7 in-class self_mod
    priors at composite=1.0, plus cross-class spread, then a
    regression row at composite=0.67. The regression must be visible
    as a numeric, negative z-score — proving the monoculture-window
    fix lets the matcher / Pareto / Thompson layers see a real future
    regression that pre-COMPOUNDING-2 silently dropped as None.

    Note: 7 in-class is intentional. With 100 in-class rows (which
    the sketch suggests) we'd be above MAX_IN_CLASS_POOL=50 — past
    that point the monoculture window deliberately does NOT fire
    (the structural signal is more usefully surfaced via the WARN
    + dashboards than auto-papered-over). The test below
    (test_in_class_pool_above_max_skips_monoculture_window)
    documents that boundary.
    """
    engine = _seeded_engine_with_graph("g-regression")
    # In-class self_mod monoculture (well below MAX_IN_CLASS_POOL).
    for i in range(7):
        _insert_outcome_row(
            engine,
            f"g-sm-prior-{i}",
            task_class="self_mod",
            axes={
                "ruff": 1.0, "pytest": 1.0, "ast": 1.0,
                "composite": 1.0,
            },
        )
    # Cross-class code_refactor priors with real spread.
    for i, comp in enumerate([0.3, 0.5, 0.7, 0.9, 1.0]):
        _insert_outcome_row(
            engine,
            f"g-cr-prior-{i}",
            task_class="code_refactor",
            axes={
                "ruff": comp, "pytest": comp, "ast": comp,
                "composite": comp,
            },
        )

    # The regression: composite=0.67 against a cross-class mean of
    # 0.68. Use a bad grader result to drive a low composite — the
    # actual value depends on _good vs _bad axes; instead synthesize.
    bad = GraderResult(
        ruff_ok=False,
        pytest_ok=True,
        ast_validation={
            "auth.py": {
                "login": {
                    "function_preserved": True,
                    "signature_match": True,
                    "node_count_delta": 0,
                },
            },
        },
        raw={"ruff": "", "pytest": ""},
    )
    normalized = record_outcome_for_graph(
        "g-regression",
        bad,
        task_class="self_mod",
        engine=engine,
    )
    # composite = mean(ruff=0, pytest=1, ast=1) = 0.667 vs cross-class
    # mean ≈ 0.68 → very slightly negative z (or near zero).
    # The headline assertion is "numeric, not None" — the regression
    # is visible as a real z instead of being silenced.
    assert normalized["composite"] is not None, (
        "regression after monoculture must be visible as a numeric z; "
        "got None — matcher / Pareto / Thompson would miss it."
    )
    assert isinstance(normalized["composite"], float)
    # Cross-class composite mean is 0.68; bad's composite is ~0.667.
    # The z is mildly negative; we just assert it's < 0 to document
    # that "regression looks like negative z" — the precise value is
    # cross-class-pool dependent and not load-bearing here.
    assert normalized["composite"] < 0, (
        f"expected negative z for regression below cross-class mean; "
        f"got {normalized['composite']!r}"
    )


def test_monoculture_warn_logs_axis_transition(caplog):
    """v1.5 COMPOUNDING-2: when the cross-class fallback fires for a
    monoculture in-class pool, a structured WARN names the task_class,
    pool size, and stddev. Lets operators see the auto-paper-over
    happening before they'd notice via dashboards.

    Implementation note: we WARN whenever the monoculture-window
    branch is invoked rather than tracking per-axis numeric→None
    transitions. The sketch explicitly authorized this simpler
    one-time-per-record signal density: bootstrap fires hundreds of
    times during early task_class life (noisy if WARN'd), monoculture
    is the unusual case (operator should hear about it).
    """
    import logging as _logging

    engine = _seeded_engine_with_graph("g-warn-target")
    # 5 in-class monoculture priors.
    for i in range(5):
        _insert_outcome_row(
            engine,
            f"g-sm-{i}",
            task_class="self_mod",
            axes={
                "ruff": 1.0, "pytest": 1.0, "ast": 1.0,
                "composite": 1.0,
            },
        )
    # 3 cross-class priors with composite spread — so the fallback
    # has something useful to land on.
    for i, comp in enumerate([0.2, 0.5, 0.9]):
        _insert_outcome_row(
            engine,
            f"g-cr-{i}",
            task_class="code_refactor",
            axes={
                "ruff": comp, "pytest": comp, "ast": comp,
                "composite": comp,
            },
        )

    # Mirror the GOODHART-2 caplog setup: alembic's fileConfig (run by
    # tests/test_fts_index.py and friends) silently flips
    # `disabled=True` on this named logger via
    # `disable_existing_loggers=True` — force it back so the WARN
    # actually reaches caplog when run as part of the full suite.
    persistence_logger = _logging.getLogger(
        "liquid_org.feedback.recorder.persistence"
    )
    persistence_logger.disabled = False
    persistence_logger.setLevel(_logging.WARNING)
    persistence_logger.propagate = True
    caplog.set_level(_logging.WARNING)
    caplog.set_level(
        _logging.WARNING, logger="liquid_org.feedback.recorder.persistence"
    )
    record_outcome_for_graph(
        "g-warn-target",
        _good_grader_result(),
        task_class="self_mod",
        engine=engine,
    )

    # Collect WARNs that mention compounding-2.
    monoculture_warns = [
        rec for rec in caplog.records
        if rec.levelno == _logging.WARNING and "compounding-2" in rec.getMessage()
    ]
    assert monoculture_warns, (
        "expected a compounding-2 WARN when the monoculture-window "
        "fallback fires; got nothing in caplog."
    )
    msg = monoculture_warns[0].getMessage()
    # Structured WARN must name the task_class, pool size, and stddev
    # so operators can diagnose without grepping DB state.
    assert "self_mod" in msg
    assert "size=5" in msg
    assert "stddev=" in msg
    assert "MIN_STDDEV_FOR_SIGNAL" in msg


def test_none_priors_filtered_before_stddev():
    """v1.5 COMPOUNDING-2 interaction with v1.5 GOODHART-1:
    GOODHART-1 may persist self_mod rows with composite=None when
    the AST validation is structurally empty. `_fetch_prior_axes`
    must drop those None values BEFORE computing mean/stddev or the
    arithmetic crashes / NaN-poisons the pool.

    The existing `isinstance(value, (int, float))` filter already does
    this (None fails both checks). This test pins the behavior so a
    future "tighten the type guard" refactor can't silently let None
    into the pool.
    """
    engine = _seeded_engine_with_graph("g-mixed-none")
    # Mixed priors: three real composite=1.0 floats + one None.
    # `isinstance(None, (int, float))` is False so it must be dropped.
    for i, comp in enumerate([1.0, 1.0, None, 1.0]):
        _insert_outcome_row(
            engine,
            f"g-mn-{i}",
            task_class="code_refactor",
            axes={
                "ruff": 1.0, "pytest": 1.0, "ast": 1.0,
                "composite": comp,
            },
        )

    # Should not crash (None filtered out of stddev arithmetic). The
    # surviving 3 composite=1.0 priors are degenerate. v1.5 R2: the
    # monoculture window is self_mod-only, so for this code_refactor
    # row the degenerate in-class pool flows straight to
    # normalize.z_score (no cross-class fallback) → None (main
    # contract). The point of THIS test is that the None prior is
    # dropped BEFORE the stddev math so nothing crashes / NaN-poisons.
    normalized = record_outcome_for_graph(
        "g-mixed-none",
        _good_grader_result(),
        task_class="code_refactor",
        engine=engine,
    )
    # The composite is either None (degenerate priors, main contract)
    # or a finite float — but NEVER NaN. A NaN would mean the None
    # prior survived the filter and poisoned the stddev arithmetic.
    import math as _math
    val = normalized["composite"]
    assert val is None or (isinstance(val, float) and not _math.isnan(val)), (
        f"composite must be None or finite — a NaN would mean None "
        f"survived the filter and poisoned the stddev; got {val!r}"
    )


def test_in_class_pool_above_max_skips_monoculture_window():
    """v1.5 COMPOUNDING-2 boundary: once the in-class pool size
    exceeds MAX_IN_CLASS_POOL the monoculture-window fallback
    deliberately does NOT fire even when the pool is degenerate.

    The design choice: at that scale a persistent collapse is more
    usefully surfaced as a structural problem (operator alerting via
    the WARN that fires inside the window + dashboards) than
    auto-papered-over with cross-class mixing — which by that point
    is contaminating a mature pool's statistics.
    """
    from liquid_org.eval.thresholds import MAX_IN_CLASS_POOL

    engine = _seeded_engine_with_graph("g-mature-target")
    # Insert MAX_IN_CLASS_POOL + 10 in-class priors at composite=1.0.
    # (we deliberately go above the boundary so the test is robust to
    # off-by-one bumps in the constant.)
    n = MAX_IN_CLASS_POOL + 10
    for i in range(n):
        _insert_outcome_row(
            engine,
            f"g-mature-{i}",
            task_class="self_mod",
            axes={
                "ruff": 1.0, "pytest": 1.0, "ast": 1.0,
                "composite": 1.0,
            },
        )
    # Cross-class priors with real spread — if the monoculture window
    # WERE to fire, these would shift the z-score away from None.
    for i, comp in enumerate([0.2, 0.5, 0.9]):
        _insert_outcome_row(
            engine,
            f"g-cr-mature-{i}",
            task_class="code_refactor",
            axes={
                "ruff": comp, "pytest": comp, "ast": comp,
                "composite": comp,
            },
        )

    normalized = record_outcome_for_graph(
        "g-mature-target",
        _good_grader_result(),
        task_class="self_mod",
        engine=engine,
    )
    # Past MAX_IN_CLASS_POOL the fallback does NOT fire — the in-class
    # degenerate pool flows straight into normalize.z_score, which
    # hits MIN_STDDEV_FOR_SIGNAL and returns None. This is the
    # explicit "operator-visible structural problem" signal.
    assert normalized["composite"] is None, (
        f"expected None (monoculture-window skipped for mature pool); "
        f"got {normalized['composite']!r}. If you see a numeric z "
        f"here, the MAX_IN_CLASS_POOL gate regressed — the fallback "
        f"is now firing on mature pools and contaminating them with "
        f"cross-class statistics."
    )


def test_monoculture_window_does_not_fire_for_non_self_mod():
    """v1.5 R2 (COMPOUNDING-2 scoping): the monoculture-window
    cross-class fallback must fire ONLY for task_class == "self_mod".

    Setup mirrors the self_mod monoculture tests but with a
    code_refactor target: 6 in-class code_refactor priors at
    composite=1.0 (degenerate, in the [MIN_PRIOR_N, MAX_IN_CLASS_POOL)
    window) PLUS cross-class self_mod priors with real composite
    spread. If the monoculture window were (buggily) firing for
    code_refactor, the cross-class self_mod spread would shift the
    recorded normalized composite to a finite number. It must NOT:
    a degenerate non-self_mod pool records composite == None — exactly
    as main does, with NO cross-class fallback.

    This is the byte-identity regression R2 closes: a fully-passing
    code_refactor / bug_fix corpus is degenerate by construction, and
    the unscoped COMPOUNDING-2 branch changed its recorded composite
    from None (main) to a real number / 0.0.
    """
    engine = _seeded_engine_with_graph("g-cr-target")
    # 6 in-class code_refactor priors at composite=1.0 — well above
    # MIN_PRIOR_N (3) and well below MAX_IN_CLASS_POOL (50). Degenerate
    # (stddev=0): this is the shape that WOULD trip the monoculture
    # window IF it weren't scoped to self_mod.
    for i in range(6):
        _insert_outcome_row(
            engine,
            f"g-cr-prior-{i}",
            task_class="code_refactor",
            axes={
                "ruff": 1.0, "pytest": 1.0, "ast": 1.0,
                "composite": 1.0,
            },
        )
    # Cross-class self_mod priors with REAL spread on composite. If the
    # (wrongly-unscoped) monoculture window fired for code_refactor it
    # would pull THIS spread in and hand back a finite z instead of None.
    for i, comp in enumerate([0.3, 0.45, 0.6, 0.75, 0.9]):
        _insert_outcome_row(
            engine,
            f"g-sm-cross-{i}",
            task_class="self_mod",
            axes={
                "ruff": comp, "pytest": comp, "ast": comp,
                "composite": comp,
            },
        )

    normalized = record_outcome_for_graph(
        "g-cr-target",
        _good_grader_result(),  # composite=1.0
        task_class="code_refactor",
        engine=engine,
    )

    # The headline R2 assertion: code_refactor records None (degenerate
    # in-class pool, strict main contract) — NOT 0.0 and NOT a
    # cross-class-derived finite number.
    assert normalized["composite"] is None, (
        f"R2 regression: monoculture window fired for a NON-self_mod "
        f"task_class — code_refactor composite should be None (main "
        f"contract) but got {normalized['composite']!r}. The unscoped "
        f"COMPOUNDING-2 branch is leaking cross-class self_mod priors "
        f"into code_refactor normalization."
    )
    # Every degenerate in-class axis is None for the same reason.
    for axis in ("ruff", "pytest", "ast", "composite"):
        assert normalized[axis] is None, (
            f"{axis}: non-self_mod degenerate pool must record None "
            f"(main contract); got {normalized[axis]!r}"
        )

    # And the persisted JSON blob mirrors None (round-trips through
    # SQLAlchemy JSON), matching main byte-for-byte.
    with engine.connect() as conn:
        row = conn.execute(
            sa.select(org_graphs).where(org_graphs.c.id == "g-cr-target")
        ).one()
    assert row.outcome_metrics_normalized["composite"] is None


# ---------------------------------------------------------------------------
# v1.5 GOODHART-2: gate-provenance stamp on self_mod rows
# ---------------------------------------------------------------------------


def test_self_mod_ungated_row_stamped_and_warns(caplog):
    """v1.5 GOODHART-2: a self_mod row persisted with neither a
    judge_verdict NOR a coverage_changed_lines signal came from a
    debug path that bypassed both production gates. The recorder
    stamps `raw_outcome.gated_by = "ungated"` so the orchestrator's
    matcher candidate filter can later refuse it, and emits a WARN
    naming the graph_id + task_class for operator visibility.
    """
    import logging as _logging

    engine = _seeded_engine_with_graph("g-ungated-1")
    # Default _good_grader_result() has judge_verdict=None and
    # coverage_changed_lines=None — the exact "no gate fired" shape.
    gr = _good_grader_result()
    assert gr.judge_verdict is None
    assert gr.coverage_changed_lines is None

    # Ensure the named logger's level is low enough to emit, AND that
    # records propagate to the root handler caplog hooks into. Setting
    # both the named-logger level and the root capture level avoids
    # cross-test pollution. Specifically: any prior test that ran
    # `alembic.command.upgrade` (e.g. `tests/test_fts_index.py`)
    # triggered `liquid_org/store/migrations/env.py`'s
    # `fileConfig(config.config_file_name)`. Python's `fileConfig`
    # silently flips `disabled=True` on every pre-existing logger
    # not listed in `alembic.ini[loggers]` (default
    # `disable_existing_loggers=True`) — which includes ours. Force
    # the disabled flag back to False here so the WARN can fire.
    persistence_logger = _logging.getLogger(
        "liquid_org.feedback.recorder.persistence"
    )
    persistence_logger.disabled = False
    persistence_logger.setLevel(_logging.WARNING)
    persistence_logger.propagate = True
    caplog.set_level(_logging.WARNING)
    caplog.set_level(
        _logging.WARNING, logger="liquid_org.feedback.recorder.persistence"
    )
    record_outcome_for_graph(
        "g-ungated-1",
        gr,
        task_class="self_mod",
        engine=engine,
    )

    with engine.connect() as conn:
        row = conn.execute(
            sa.select(org_graphs).where(org_graphs.c.id == "g-ungated-1")
        ).one()
    assert row.raw_outcome["gated_by"] == "ungated", (
        "self_mod row with no judge_verdict + no coverage_changed_lines "
        "must be stamped gated_by='ungated'; got "
        f"{row.raw_outcome.get('gated_by')!r}"
    )
    # WARN must name the graph_id so the operator can investigate the
    # specific row.
    matched = [
        rec for rec in caplog.records
        if rec.levelno == _logging.WARNING
        and "goodhart-2" in rec.getMessage()
        and "g-ungated-1" in rec.getMessage()
    ]
    assert matched, (
        "expected a WARN naming the ungated self_mod graph_id; "
        f"got records: {[r.getMessage() for r in caplog.records]}"
    )


def test_self_mod_gated_row_persists_without_ungated_stamp():
    """v1.5 GOODHART-2 positive case: when at least one production
    gate fired (judge_verdict OR coverage_changed_lines non-None),
    the row gets `gated_by="full"` — NOT `"ungated"`. The matcher
    keeps these rows in the candidate pool.
    """
    engine = _seeded_engine_with_graph("g-gated-1")
    gr = _good_grader_result()
    # Production gate fired — judge ran post-tests.
    gr.judge_verdict = {
        "decision": True,
        "confidence": 0.9,
        "reason": "ok",
        "prompt_version": "v2",
    }

    record_outcome_for_graph(
        "g-gated-1",
        gr,
        task_class="self_mod",
        engine=engine,
    )

    with engine.connect() as conn:
        row = conn.execute(
            sa.select(org_graphs).where(org_graphs.c.id == "g-gated-1")
        ).one()
    # The row must NOT carry the "ungated" stamp — that's the value
    # the orchestrator filter keys on. Either "full" or absent is fine
    # for back-compat; this assertion locks the negative.
    assert row.raw_outcome.get("gated_by") != "ungated"
    assert row.raw_outcome.get("gated_by") == "full"
    # And the judge_verdict still round-trips (no regression of the
    # v0.8.1 contract).
    assert row.raw_outcome["judge_verdict"]["decision"] is True


def test_self_mod_gated_row_via_coverage_signal_only():
    """v1.5 GOODHART-2: coverage_changed_lines is the OTHER production
    gate (read by `self_mod.py` to distinguish None vs 0.0). When ONLY
    coverage fired (no judge), the row is still "full" gated — pinning
    the OR semantics in the gate check.
    """
    engine = _seeded_engine_with_graph("g-gated-cov")
    gr = _good_grader_result()
    gr.coverage_changed_lines = 0.8  # coverage gate produced a signal

    record_outcome_for_graph(
        "g-gated-cov",
        gr,
        task_class="self_mod",
        engine=engine,
    )

    with engine.connect() as conn:
        row = conn.execute(
            sa.select(org_graphs).where(org_graphs.c.id == "g-gated-cov")
        ).one()
    assert row.raw_outcome.get("gated_by") != "ungated"
    assert row.raw_outcome.get("gated_by") == "full"


def test_non_self_mod_task_class_skips_gate_check():
    """v1.5 GOODHART-2 back-compat: the gate-provenance check is
    scoped to task_class == "self_mod". `code_refactor`, `bug_fix`,
    and `real_repo_bug_fix` rows must NOT receive a `gated_by` stamp
    regardless of judge_verdict / coverage_changed_lines emptiness.
    Pre-existing tests stub these task classes with empty grader
    fields; the new stamp must not perturb their raw_outcome shape.
    """
    for tc in ("code_refactor", "bug_fix", "real_repo_bug_fix"):
        engine = _seeded_engine_with_graph(f"g-nonself-{tc}")
        gr = _good_grader_result()
        assert gr.judge_verdict is None
        assert gr.coverage_changed_lines is None

        record_outcome_for_graph(
            f"g-nonself-{tc}",
            gr,
            task_class=tc,
            engine=engine,
        )

        with engine.connect() as conn:
            row = conn.execute(
                sa.select(org_graphs).where(
                    org_graphs.c.id == f"g-nonself-{tc}"
                )
            ).one()
        # No gated_by key at all — byte-stable for non-self_mod paths.
        assert "gated_by" not in row.raw_outcome, (
            f"task_class={tc!r} grew an unexpected gated_by stamp: "
            f"{row.raw_outcome.get('gated_by')!r}"
        )


def test_self_mod_refuse_to_persist_env_flag(monkeypatch):
    """v1.5 GOODHART-2 strict mode: when
    LIQUID_REFUSE_UNGATED_SELF_MOD=1, the recorder REFUSES to
    persist an ungated self_mod row instead of merely warning. This
    is the future strict-mode toggle; default OFF keeps the live
    loop functioning.
    """
    monkeypatch.setenv("LIQUID_REFUSE_UNGATED_SELF_MOD", "1")
    engine = _seeded_engine_with_graph("g-strict-refuse")
    gr = _good_grader_result()

    with pytest.raises(ValueError, match="refuse-to-persist"):
        record_outcome_for_graph(
            "g-strict-refuse",
            gr,
            task_class="self_mod",
            engine=engine,
        )


# ---------------------------------------------------------------------------
# v1.5 GOODHART-1: _ast_score task_class-aware vacuous collapse
# ---------------------------------------------------------------------------


def test_ast_score_task_class_aware():
    """v1.5 GOODHART-1: an empty ast_validation dict collapses to the
    vacuous 1.0 for legacy / non-self_mod task_classes (byte-stable
    back-compat with code_refactor + bug_fix + real_repo_bug_fix) but
    returns None for `task_class="self_mod"` — propagating "no AST
    signal" through `grader_result_to_axes` so the composite is no
    longer structurally pinned to (ruff + pytest + 1.0) / 3.0 for
    every passing self-mod.

    The carve-out is invariant across BOTH the legacy positional
    call (`_ast_score(validation)`) and the task_class=None kwarg
    (legacy callers) — both stay at 1.0. Only the explicit
    self_mod kwarg flips to None.
    """
    # Legacy positional call — no task_class kwarg at all.
    assert _ast_score({}) == 1.0
    # Explicit task_class=None — legacy callers must keep working.
    assert _ast_score({}, task_class=None) == 1.0
    # Byte-stable back-compat for every non-self_mod task_class.
    assert _ast_score({}, task_class="code_refactor") == 1.0
    assert _ast_score({}, task_class="bug_fix") == 1.0
    assert _ast_score({}, task_class="real_repo_bug_fix") == 1.0
    # v1.5 GOODHART-1: self_mod with empty ast_validation → None.
    assert _ast_score({}, task_class="self_mod") is None
    # Non-empty validation: task_class is irrelevant — the score is
    # the measured fraction either way.
    validation = {
        "f.py": {
            "a": {
                "function_preserved": True,
                "signature_match": True,
                "node_count_delta": 0,
            },
            "b": {
                "function_preserved": True,
                "signature_match": False,
                "node_count_delta": 5,
            },
        }
    }
    assert _ast_score(validation, task_class="self_mod") == 0.5
    assert _ast_score(validation, task_class="code_refactor") == 0.5


def test_grader_result_to_axes_self_mod_composite_is_none():
    """v1.5 GOODHART-1: when `task_class="self_mod"` is threaded into
    `grader_result_to_axes` AND the GraderResult carries an empty
    ast_validation (the self-mod cycle's structural shape), BOTH the
    `ast` axis and the `composite` axes propagate None. The previous
    behavior (ast=1.0 → composite=(ruff+pytest+1.0)/3.0) is the very
    bias goodhart-1 closes — every pytest-passing self-mod scored
    composite=1.0 even when ruff failed.
    """
    # A self_mod-shaped GraderResult: ast_validation={} on purpose
    # (the recorder doesn't build refactor snapshots for self-mods).
    sm_result = GraderResult(
        ruff_ok=True,
        pytest_ok=True,
        ast_validation={},
        raw={"ruff": "", "pytest": ""},
    )

    sm_axes = grader_result_to_axes(sm_result, task_class="self_mod")
    assert sm_axes["ast"] is None, (
        "self_mod with empty ast_validation must propagate ast=None, "
        f"got {sm_axes['ast']!r}"
    )
    assert sm_axes["composite"] is None, (
        "self_mod with empty ast_validation must propagate "
        f"composite=None, got {sm_axes['composite']!r}"
    )
    assert sm_axes["composite_fine_grained"] is None, (
        "fine-grained composite must also be None when ast is None"
    )
    # Frozen v0.1 ruff/pytest axes still numeric (the carve-out only
    # touches ast + composite, not the other v0.1 fields).
    assert sm_axes["ruff"] == 1.0
    assert sm_axes["pytest"] == 1.0

    # Same GraderResult under `task_class="code_refactor"` keeps the
    # legacy vacuous 1.0 collapse: byte-stable back-compat.
    cr_axes = grader_result_to_axes(sm_result, task_class="code_refactor")
    assert cr_axes["ast"] == 1.0
    assert cr_axes["composite"] == 1.0
    assert cr_axes["composite_fine_grained"] == 1.0

    # And task_class=None (legacy unstamped callers) also keeps 1.0.
    legacy_axes = grader_result_to_axes(sm_result)
    assert legacy_axes["ast"] == 1.0
    assert legacy_axes["composite"] == 1.0


def test_record_outcome_for_graph_threads_task_class_into_axes():
    """v1.5 GOODHART-1: `record_outcome_for_graph` threads
    `task_class` through `grader_result_to_axes`, so the persisted
    `raw_outcome.axes.composite` is None for the self_mod path
    instead of the structurally-pinned 1.0. The previous bug:
    persistence called `grader_result_to_axes(gr)` without the
    kwarg, so even after axes.py was fixed the recorder would
    silently lose the carve-out.
    """
    engine = _seeded_engine_with_graph("g-goodhart-1")
    gr = _good_grader_result()
    # Strip the AST validation so it matches the self-mod shape
    # (the helper otherwise populates a sample ast_validation dict).
    gr.ast_validation = {}

    record_outcome_for_graph(
        "g-goodhart-1",
        gr,
        task_class="self_mod",
        engine=engine,
    )

    with engine.connect() as conn:
        row = conn.execute(
            sa.select(org_graphs).where(org_graphs.c.id == "g-goodhart-1")
        ).one()
    axes = row.raw_outcome["axes"]
    assert axes["ast"] is None, (
        f"persisted axes.ast must be None for self_mod, got {axes['ast']!r}"
    )
    assert axes["composite"] is None, (
        "persisted axes.composite must be None for self_mod, got "
        f"{axes['composite']!r}"
    )
