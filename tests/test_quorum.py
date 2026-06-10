"""v1.5 ANTI-OVERFIT-2 — tests for `liquid_org.feedback.quorum`.

Pin two contracts:

  1. `check_self_mod_shape_diversity` refuses monoculture and accepts
     diverse history. The monoculture detector is what the
     `self_mod_attempt` pre-flight reads to decide whether to refuse a
     new cycle without `--bootstrap`.

  2. `check_external_dogfood_recency` (extracted from
     `scripts.self_evolve_loop`) preserves its prior contract. The
     extraction must not regress the AND-shape quorum the existing
     test_self_evolve_loop suite relies on; this test is a smoke check
     on the helper as exposed from `liquid_org.feedback.quorum`.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

from liquid_org.composition.signature import SIGNATURE_PROMPT_VERSION
from liquid_org.feedback.quorum import (
    DEFAULT_LAST_K,
    DIVERSITY_THRESHOLD,
    check_external_dogfood_recency,
    check_self_mod_shape_diversity,
)
from liquid_org.orgs.schema import org_graphs
from liquid_org.store.db import create_all, make_engine


def _engine():
    eng = make_engine("sqlite:///:memory:")
    create_all(eng)
    return eng


def _insert_self_mod_row(
    engine,
    graph_id: str,
    *,
    embedding: str,
    gated_by: str | None = "full",
    created_at: datetime | None = None,
):
    raw = {
        "task_class": "self_mod",
        "axes": {"composite": 1.0, "ruff": 1.0, "pytest": 1.0, "ast": 1.0},
        "change_applied": True,
        "graded_at": "2026-05-14",
    }
    if gated_by is not None:
        raw["gated_by"] = gated_by
    values = {
        "id": graph_id,
        "task_signature_v2": {
            "embedding": embedding,
            "tool_requirements": [],
            "decision_depth": "one-shot",
            "output_modality": "code-patch",
        },
        "runtime_config": {"runtime": "langgraph", "topology": "linear"},
        "raw_outcome": raw,
        "outcome_metrics_normalized": {"composite": 1.0},
        "alpha": 1,
        "beta": 1,
        "signature_prompt_version": SIGNATURE_PROMPT_VERSION,
    }
    if created_at is not None:
        values["created_at"] = created_at
    with engine.begin() as conn:
        conn.execute(org_graphs.insert().values(**values))


# ---------------------------------------------------------------------------
# check_self_mod_shape_diversity
# ---------------------------------------------------------------------------


def test_check_self_mod_shape_diversity_refuses_monoculture():
    """3 self_mod rows with near-identical embeddings (same shape
    tag) MUST return (False, reason mentioning monoculture)."""
    engine = _engine()
    now = datetime.now(timezone.utc)
    # All three rows describe the SAME CLI-flag template — only the
    # flag name varies. Median pairwise cosine sits above the 0.92
    # floor because the shared "add an optional CLI flag for
    # reproducible Thompson sampling pinning the orchestrator RNG to
    # the script ..." tokens dominate the short ≤25-word embedding
    # the EXTRACTION_PROMPT enforces.
    shared = (
        "Add an optional CLI flag for reproducible Thompson sampling "
        "pinning the orchestrator RNG to the script"
    )
    _insert_self_mod_row(
        engine, "g-1",
        embedding=f"{shared} run_multi_trial.py via --foo",
        created_at=now - timedelta(minutes=10),
    )
    _insert_self_mod_row(
        engine, "g-2",
        embedding=f"{shared} run_multi_trial.py via --bar",
        created_at=now - timedelta(minutes=20),
    )
    _insert_self_mod_row(
        engine, "g-3",
        embedding=f"{shared} run_multi_trial.py via --baz",
        created_at=now - timedelta(minutes=30),
    )

    ok, reason = check_self_mod_shape_diversity(engine)
    assert ok is False, f"expected refusal, got ok={ok!r} reason={reason!r}"
    assert "monoculture" in reason.lower()
    assert "--bootstrap" in reason


def test_check_self_mod_shape_diversity_accepts_diverse_history():
    """3 rows with distinct embeddings (low pairwise cosine) MUST
    return (True, _) so the cycle can proceed."""
    engine = _engine()
    now = datetime.now(timezone.utc)
    _insert_self_mod_row(
        engine, "g-cli",
        embedding="Add an optional --foo CLI flag to scripts/tools/X.py",
        created_at=now - timedelta(minutes=10),
    )
    _insert_self_mod_row(
        engine, "g-test",
        embedding="Improve coverage of inventor recursion provenance.",
        created_at=now - timedelta(minutes=20),
    )
    _insert_self_mod_row(
        engine, "g-doc",
        embedding="Tighten judge prompt for vacuous AST collapses.",
        created_at=now - timedelta(minutes=30),
    )

    ok, reason = check_self_mod_shape_diversity(engine)
    assert ok is True, f"expected pass, got ok={ok!r} reason={reason!r}"
    assert "diverse" in reason.lower() or "ok" in reason.lower()


def test_check_self_mod_shape_diversity_drops_ungated_rows():
    """v1.5 GOODHART-2 composition: rows the recorder affirmatively
    flagged `gated_by="ungated"` must NOT count toward the diversity
    sample. Otherwise an operator could dodge the floor by emitting
    ungated test debris under varied shapes.
    """
    engine = _engine()
    now = datetime.now(timezone.utc)
    # Two ungated rows (excluded) + one gated row → only 1 sample left,
    # diversity check returns the "too few to judge" pass path.
    _insert_self_mod_row(
        engine, "g-ung-1",
        embedding="totally unrelated wording one alpha",
        gated_by="ungated",
        created_at=now - timedelta(minutes=10),
    )
    _insert_self_mod_row(
        engine, "g-ung-2",
        embedding="totally different wording two beta",
        gated_by="ungated",
        created_at=now - timedelta(minutes=20),
    )
    _insert_self_mod_row(
        engine, "g-only",
        embedding="lone gated row",
        gated_by="full",
        created_at=now - timedelta(minutes=30),
    )

    ok, reason = check_self_mod_shape_diversity(engine, last_k=3)
    assert ok is True
    assert "too few" in reason.lower() or "proceeding" in reason.lower()


def test_check_self_mod_shape_diversity_threshold_is_consistent():
    """Sanity: the module-level constants are wired into the function.
    Forces the test suite to fail loudly if a future change drifts
    `DIVERSITY_THRESHOLD` or `DEFAULT_LAST_K` away from
    documented values without updating the prototype guard too."""
    assert DEFAULT_LAST_K == 3
    assert DIVERSITY_THRESHOLD == 0.92


# ---------------------------------------------------------------------------
# check_external_dogfood_recency — smoke test the extracted helper
# ---------------------------------------------------------------------------


def test_check_external_dogfood_recency_still_works():
    """v1.5 ANTI-OVERFIT-2 regression-pin: the extraction must not
    regress the AND-shape quorum the existing self_evolve_loop test
    suite pins. Smoke-test the helper as exposed by quorum.py with a
    minimal happy-path setup + a stale-class setup.
    """
    # Pin REGISTRY to non-empty so real_repo_bug_fix joins the active
    # quorum set (the v0.9 M4.1 contract).
    import liquid_org.real_repo.registry as registry_mod
    from liquid_org.real_repo.spec import RepoSpec
    fake_spec = RepoSpec(
        key="fake",
        clone_url="file:///nonexistent",
        commit_sha="a" * 40,
        bug_repro_tests=("t::t",),
        allowlist=("x.py",),
        regression_subset=("t::t",),
        bug_category="off_by_one",
    )
    original = registry_mod.REGISTRY
    registry_mod.REGISTRY = (fake_spec,)
    try:
        # Happy path: fresh rows for both classes.
        engine = _engine()
        now = datetime.now(timezone.utc)
        with engine.begin() as conn:
            for cls, hours in (("code_refactor", 1.0), ("real_repo_bug_fix", 2.0)):
                conn.execute(
                    org_graphs.insert().values(
                        id=f"g-{cls}",
                        task_signature_v2={},
                        runtime_config={
                            "runtime": "langgraph",
                            "topology": "linear",
                        },
                        raw_outcome={
                            "task_class": cls,
                            "axes": {"composite": 1.0},
                        },
                        created_at=now - timedelta(hours=hours),
                    )
                )
        ok, msg = check_external_dogfood_recency(engine)
        assert ok is True, f"happy path should pass; got: {msg}"
        assert "ok" in msg

        # Stale path: real_repo_bug_fix far outside its 72h budget.
        engine2 = _engine()
        with engine2.begin() as conn:
            for cls, hours in (
                ("code_refactor", 1.0),
                ("real_repo_bug_fix", 200.0),
            ):
                conn.execute(
                    org_graphs.insert().values(
                        id=f"g2-{cls}",
                        task_signature_v2={},
                        runtime_config={
                            "runtime": "langgraph",
                            "topology": "linear",
                        },
                        raw_outcome={
                            "task_class": cls,
                            "axes": {"composite": 1.0},
                        },
                        created_at=now - timedelta(hours=hours),
                    )
                )
        ok, msg = check_external_dogfood_recency(engine2)
        assert ok is False, f"stale path should halt; got: {msg}"
        assert "real_repo_bug_fix" in msg
    finally:
        registry_mod.REGISTRY = original
