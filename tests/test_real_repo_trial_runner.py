"""v0.9 M5-B — real-repo bug-fix dogfood per-trial tests.

End-to-end smoke tests that exercise the full bootstrap → compose →
grade → record pipeline against a local file:// fixture (no network,
no real LLM). The proposer's diff is canned; the grader runs real
pytest in a git worktree (M3.2 path).

Coverage:
  - clean fix flips repro_red_to_green to 1.0 + persists bug_category
  - proposer emits no diff → no-op outcome + change_applied=False
  - diff fails to apply → axes recorded as 0.0
  - bug_category metadata reaches raw_outcome via M5-A extra_metadata
"""

from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from textwrap import dedent

import sqlalchemy as sa

from liquid_org.orgs.schema import org_graphs
from liquid_org.real_repo import RepoSpec
from liquid_org.real_repo.bootstrap import BootstrapError
from liquid_org.real_repo.trial_runner import (
    classify_real_repo_infra_error,
    prior_per_category_pass_rate,
    run_one_real_repo_trial,
)
from liquid_org.eval.grader import BugFixGraderError
from liquid_org.store.db import create_all, make_engine
from liquid_org.talents.seeds import seed_talents_into


@dataclass
class CannedLLM:
    canned: str
    prompts: list[str] = field(default_factory=list)

    def __call__(self, prompt: str, *, max_tokens: int = 2048, **kwargs) -> str:
        self.prompts.append(prompt)
        return self.canned


def _canned_factory(per_role: dict[str, str]):
    registry: dict[str, CannedLLM] = {}

    def factory(talent):
        role = talent["id"].removeprefix("t-")
        rec = CannedLLM(canned=per_role.get(role, f"output:{role}"))
        registry[talent["id"]] = rec
        return rec

    return factory, registry


def _signature_response() -> str:
    return json.dumps({
        "embedding": "Fix off-by-one in pad_left padding length math.",
        "tool_requirements": ["pytest"],
        "decision_depth": "one-shot",
        "output_modality": "code-patch",
    })


def _git(repo: Path, *args: str) -> str:
    result = subprocess.run(
        ["git", "-C", str(repo), *args],
        capture_output=True, text=True, check=True,
    )
    return result.stdout.strip()


def _commit_all(repo: Path, message: str) -> None:
    subprocess.run(["git", "-C", str(repo), "add", "-A"], check=True)
    subprocess.run(
        [
            "git", "-C", str(repo),
            "-c", "user.email=t@local", "-c", "user.name=t",
            "commit", "-q", "-m", message,
        ],
        check=True,
    )


def _make_remote_with_bug(remote: Path) -> str:
    """Same off-by-one fixture used by test_grader.py."""
    remote.mkdir()
    subprocess.run(["git", "init", "-q", str(remote)], check=True)
    pkg = remote / "padlib"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("from padlib.pad import pad_left\n")
    (pkg / "pad.py").write_text(
        dedent("""\
            def pad_left(s, n, char=" "):
                if len(s) >= n:
                    return s
                return char * (n - len(s) - 1) + s
        """)
    )
    tests = remote / "tests"
    tests.mkdir()
    (tests / "__init__.py").write_text("")
    (tests / "test_pad.py").write_text(
        dedent("""\
            from padlib import pad_left

            def test_pad_basic():
                assert pad_left("hi", 5) == "   hi"

            def test_pad_already_long():
                assert pad_left("abcdef", 4) == "abcdef"
        """)
    )
    (remote / "conftest.py").write_text(
        "import sys, pathlib\n"
        "sys.path.insert(0, str(pathlib.Path(__file__).parent))\n"
    )
    _commit_all(remote, "buggy padlib")
    return _git(remote, "rev-parse", "HEAD")


def _make_spec(tmp_path: Path, *, bug_category: str = "off_by_one") -> RepoSpec:
    remote = tmp_path / "remote"
    sha = _make_remote_with_bug(remote)
    return RepoSpec(
        key="padlib-trial",
        clone_url=f"file://{remote}",
        commit_sha=sha,
        bug_repro_tests=("tests/test_pad.py::test_pad_basic",),
        allowlist=("padlib/pad.py",),
        regression_subset=("tests/test_pad.py::test_pad_already_long",),
        bug_category=bug_category,
        bug_category_evidence="off-by-one in `n - len(s) - 1`; the `-1` "
        "subtracts one extra padding char so 'hi' padded to 5 returns "
        "'  hi' (4 chars) instead of '   hi' (5 chars).",
    )


def _seeded_engine():
    engine = make_engine("sqlite:///:memory:")
    create_all(engine)
    seed_talents_into(engine)
    return engine


_REAL_FIX_DIFF = dedent("""\
    ```diff
    --- a/padlib/pad.py
    +++ b/padlib/pad.py
    @@ -1,4 +1,4 @@
     def pad_left(s, n, char=" "):
         if len(s) >= n:
             return s
    -    return char * (n - len(s) - 1) + s
    +    return char * (n - len(s)) + s
    ```
""")


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_real_fix_flips_repro_and_persists_bug_category(tmp_path: Path):
    """v0.9 M5-B happy-path end-to-end:
      - bootstrap clones the fixture
      - the canned proposer emits the correct off-by-one fix
      - grade_bug_fix flips repro_red_to_green to 1.0
      - record_outcome_for_graph persists bug_category="off_by_one"
        + repo_key + commit_sha via M5-A extra_metadata
    """
    spec = _make_spec(tmp_path)
    factory, _ = _canned_factory({"refactor-proposer": _REAL_FIX_DIFF})

    engine = _seeded_engine()
    result = run_one_real_repo_trial(
        spec,
        engine=engine,
        cache_dir=tmp_path / "cache",
        llm_factory=factory,
        signature_client=CannedLLM(_signature_response()),
    )

    # Trial-level signals.
    assert result.proposer_emitted_diff is True
    assert result.apply_ok is True, (
        f"apply failed: {result.apply_message!r}"
    )
    assert result.repro_red_to_green == 1.0
    assert result.regression_subset_green == 1.0
    assert result.pytest_ok is True
    assert result.bug_category == "off_by_one"
    assert result.spec_key == "padlib-trial"

    # M5-A extra_metadata round-trip into raw_outcome.
    with engine.connect() as conn:
        row = conn.execute(
            sa.select(org_graphs).where(org_graphs.c.id == result.graph_id)
        ).one()
    outcome = row.raw_outcome
    assert outcome["task_class"] == "real_repo_bug_fix"
    assert outcome["bug_category"] == "off_by_one"
    assert outcome["repo_key"] == "padlib-trial"
    assert outcome["commit_sha"] == spec.commit_sha
    # The M3.1 bug-fix axes landed on raw_outcome.axes (M3.1 Tier A
    # check — without that fix, these would be silently dropped).
    assert outcome["axes"]["repro_red_to_green"] == 1.0
    assert outcome["axes"]["regression_subset_green"] == 1.0
    # bug_fix_composite is mean(ruff_frac, pytest_frac, repro, regression).
    # The fixture's padlib has no project ruff config, so default
    # ruff rules may or may not pass — we don't pin the composite
    # to 1.0 because that conflates fixture cleanliness with the
    # load-bearing axes. We pin the bug-fix-specific axes (which DO
    # depend on the fix's correctness) and require the composite to
    # at least exceed the "repro failed" lower bound of 0.75.
    assert outcome["axes"]["bug_fix_composite"] >= 0.75


def test_proposer_emits_no_diff_records_no_op(tmp_path: Path):
    """When the proposer emits nothing parseable as a diff, the
    trial must record change_applied=False — no false reward for
    'baseline tests still pass.' Same semantic as the toy dogfood's
    no-op path."""
    spec = _make_spec(tmp_path)
    factory, _ = _canned_factory({
        "refactor-proposer": "I think we should refactor, but here's prose instead.",
    })

    engine = _seeded_engine()
    result = run_one_real_repo_trial(
        spec,
        engine=engine,
        cache_dir=tmp_path / "cache",
        llm_factory=factory,
        signature_client=CannedLLM(_signature_response()),
    )

    assert result.proposer_emitted_diff is False
    assert result.apply_ok is False
    assert result.repro_red_to_green == 0.0
    assert result.regression_subset_green == 0.0
    assert result.pytest_ok is False
    # change_applied=False forces all normalized axes to 0 (verified
    # via the persisted blob, since `normalized` is the zeroed dict).
    assert all(v == 0.0 for v in result.normalized.values() if v is not None)


# ---------------------------------------------------------------------------
# v0.9 M5.2 — drift-detection helper (Adv M5 #4 finding #2)
# ---------------------------------------------------------------------------


def _insert_real_repo_row(
    engine,
    *,
    graph_id: str,
    bug_category: str,
    pass_axis: float,
    created_at=None,
):
    """Helper: write a real_repo_bug_fix row directly to org_graphs
    so the prior-pass-rate query has data to read. `created_at` can
    be set explicitly so tests can pin recency-ordering semantics
    (the default `server_default=sa.func.now()` is per-statement, so
    bulk inserts within the same transaction all get the same
    timestamp)."""
    import uuid

    from liquid_org.orgs.schema import org_graphs, org_nodes
    values = {
        "id": graph_id,
        "task_signature_v2": {
            "embedding": "test", "tool_requirements": [],
            "decision_depth": "one-shot", "output_modality": "code-patch",
        },
        "runtime_config": {"runtime": "langgraph", "topology": "linear"},
        "raw_outcome": {
            "task_class": "real_repo_bug_fix",
            "bug_category": bug_category,
            "axes": {"pytest": pass_axis, "composite": pass_axis},
        },
    }
    if created_at is not None:
        values["created_at"] = created_at
    with engine.begin() as conn:
        conn.execute(org_graphs.insert().values(**values))
        conn.execute(
            org_nodes.insert().values(
                graph_id=graph_id,
                talent_id="t-refactor-proposer",
                node_label=f"slot-{uuid.uuid4().hex[:6]}",
                ordinal=0,
            )
        )


def test_prior_per_category_pass_rate_empty_on_fresh_db():
    """v0.9 M5.2: a fresh DB with no real_repo_bug_fix rows yields
    an empty mapping — the CLI's drift column reads this and falls
    back to '(no prior baseline)' display."""
    engine = _seeded_engine()
    assert prior_per_category_pass_rate(engine) == {}


def test_prior_per_category_pass_rate_groups_and_counts():
    """v0.9 M5.2: the helper groups rows by bug_category and counts
    pass_axis>=1.0 as a pass. M5-C's _print_summary compares this
    to the current run to surface drift."""
    engine = _seeded_engine()
    # 3 off_by_one rows: 2 pass + 1 fail
    _insert_real_repo_row(engine, graph_id="g-obo-1", bug_category="off_by_one", pass_axis=1.0)
    _insert_real_repo_row(engine, graph_id="g-obo-2", bug_category="off_by_one", pass_axis=1.0)
    _insert_real_repo_row(engine, graph_id="g-obo-3", bug_category="off_by_one", pass_axis=0.0)
    # 2 type_error rows: 0 pass + 2 fail
    _insert_real_repo_row(engine, graph_id="g-te-1", bug_category="type_error", pass_axis=0.0)
    _insert_real_repo_row(engine, graph_id="g-te-2", bug_category="type_error", pass_axis=0.0)

    priors = prior_per_category_pass_rate(engine)
    assert priors == {
        "off_by_one": (2, 3),    # 2 of 3 pass
        "type_error": (0, 2),    # 0 of 2 pass
    }


# ---------------------------------------------------------------------------
# v0.9 M6 — real-repo infra-error classification
# ---------------------------------------------------------------------------


def test_classify_recognises_bootstrap_error():
    """v0.9 M6: BootstrapError (clone fail, SHA mismatch, dep install)
    is infra; the CLI's circuit-breaker should compound consecutive
    bootstrap failures."""
    assert (
        classify_real_repo_infra_error(BootstrapError("clone failed"))
        == "bootstrap"
    )


def test_classify_recognises_bug_fix_grader_error():
    """v0.9 M6: BugFixGraderError (worktree fail, pytest crash,
    timeout_total exceeded) is infra. The aggregate-budget case is
    notably infra-not-model: a too-slow spec is the spec author's
    problem, not the proposer's."""
    assert (
        classify_real_repo_infra_error(BugFixGraderError("worktree failed"))
        == "grader-infra"
    )


def test_classify_returns_none_for_non_infra_exceptions():
    """Non-infra exceptions (ValueError, KeyError, etc.) must NOT
    trip the circuit-breaker. They're real failures but not the
    "systematic outage" the breaker is built to catch.

    NOTE: M6.1 extended the classifier to upgrade `OperationalError`
    + `JSONDecodeError` to infra — those are tested separately.
    This test pins the REMAINING non-infra cases."""
    assert classify_real_repo_infra_error(ValueError("bad input")) is None
    assert classify_real_repo_infra_error(KeyError("missing")) is None
    assert classify_real_repo_infra_error(RuntimeError("generic")) is None
    assert classify_real_repo_infra_error(UnboundLocalError("bug")) is None


def test_classify_upgrades_db_lock_to_infra():
    """v0.9 M6.1 (Adv M6 #1 + #2 finding — DOUBLE-CITED): sqlalchemy
    OperationalError (typically SQLite write-lock contention from
    concurrent dogfoods or schema migration in flight) is systematic
    infrastructure failure — should compound the breaker counter,
    not silently reset it as 'one-off model failure.'

    Pre-M6.1 baseline: this returned None → counter reset → the
    breaker never fired even on a 50-trial DB-lock streak. The
    "silent infinite burn" failure mode the breaker was meant
    to PREVENT."""
    import sqlalchemy.exc as sa_exc
    err = sa_exc.OperationalError(
        statement="SELECT 1", params={}, orig=Exception("database is locked")
    )
    assert classify_real_repo_infra_error(err) == "db-lock"


def test_classify_upgrades_json_decode_to_infra():
    """v0.9 M6.1 (Adv M6 #1 + #2 finding): JSONDecodeError raised
    from parsing an LLM response body is the canonical
    "200-with-malformed-JSON" outage class — anthropic served a
    truncated response, OR a prompt-injection attack on the
    proposer corrupted every reply. Either way SYSTEMATIC. Pre-M6.1
    this slipped past as None and reset the counter."""
    import json
    try:
        json.loads("{not valid")
    except json.JSONDecodeError as err:
        assert classify_real_repo_infra_error(err) == "model-output"
    else:
        raise AssertionError("expected JSONDecodeError to fire")


def test_prior_per_category_excludes_aborted_runs():
    """v0.9 M6.2 (Adv M6 #3 #1): partial-abort runs over-represent
    early-REGISTRY specs and would poison the drift baseline. The
    helper's `completed_runs_only=True` default filters them out.
    Pre-M6.2 the helper read ALL rows regardless of run status.

    Setup: 3 rows from a completed run (all pass) + 3 rows from an
    aborted run (all fail). With completed_runs_only=True (default),
    only the completed-run rows count. With =False (legacy), all
    rows count and the per-cat rate is 3/6 instead of 3/3."""
    from liquid_org.feedback.runs import abort_run, complete_run, start_run

    engine = _seeded_engine()
    good_run = start_run(engine, source_script="real_repo_dogfood")
    bad_run = start_run(engine, source_script="real_repo_dogfood")

    # 3 PASSing rows from good_run.
    for i in range(3):
        from liquid_org.orgs.schema import org_graphs, org_nodes
        import uuid
        with engine.begin() as conn:
            conn.execute(
                org_graphs.insert().values(
                    id=f"g-good-{i}",
                    task_signature_v2={},
                    runtime_config={"runtime": "langgraph", "topology": "linear"},
                    raw_outcome={
                        "task_class": "real_repo_bug_fix",
                        "bug_category": "off_by_one",
                        "run_id": good_run,
                        "axes": {"pytest": 1.0, "composite": 1.0},
                    },
                )
            )
            conn.execute(
                org_nodes.insert().values(
                    graph_id=f"g-good-{i}",
                    talent_id="t-refactor-proposer",
                    node_label=f"slot-{uuid.uuid4().hex[:6]}",
                    ordinal=0,
                )
            )
    complete_run(engine, good_run, trials_attempted=3, trials_succeeded=3)

    # 3 FAILing rows from bad_run (which will be aborted).
    for i in range(3):
        from liquid_org.orgs.schema import org_graphs, org_nodes
        import uuid
        with engine.begin() as conn:
            conn.execute(
                org_graphs.insert().values(
                    id=f"g-bad-{i}",
                    task_signature_v2={},
                    runtime_config={"runtime": "langgraph", "topology": "linear"},
                    raw_outcome={
                        "task_class": "real_repo_bug_fix",
                        "bug_category": "off_by_one",
                        "run_id": bad_run,
                        "axes": {"pytest": 0.0, "composite": 0.0},
                    },
                )
            )
            conn.execute(
                org_nodes.insert().values(
                    graph_id=f"g-bad-{i}",
                    talent_id="t-refactor-proposer",
                    node_label=f"slot-{uuid.uuid4().hex[:6]}",
                    ordinal=0,
                )
            )
    abort_run(
        engine, bad_run,
        abort_reason="breaker", abort_class="bootstrap",
        trials_attempted=3, trials_succeeded=0,
    )

    # M6.2 default: aborted-run rows excluded → 3 pass / 3 total.
    priors = prior_per_category_pass_rate(engine)
    assert priors == {"off_by_one": (3, 3)}

    # Legacy mode: include aborted-run rows → 3 pass / 6 total.
    priors_all = prior_per_category_pass_rate(
        engine, completed_runs_only=False,
    )
    assert priors_all == {"off_by_one": (3, 6)}


def test_prior_per_category_respects_lookback(tmp_path):
    """v0.9 M5.2: `lookback_n` caps how many rows we read. Useful
    for a long-running DB where ancient history would dilute the
    drift signal — operators typically want "the last 100 trials"
    not "everything since launch."""
    from datetime import datetime, timedelta, timezone

    engine = _seeded_engine()
    base = datetime(2026, 5, 1, tzinfo=timezone.utc)
    # i=0..4 inserted with EARLIER created_at (all PASS); i=5..9 with
    # LATER created_at (all FAIL). The lookback=3 query orders by
    # created_at DESC, so the 3 most-recent (the fails) are returned.
    for i in range(10):
        _insert_real_repo_row(
            engine,
            graph_id=f"g-{i}",
            bug_category="off_by_one",
            pass_axis=1.0 if i < 5 else 0.0,
            created_at=base + timedelta(hours=i),
        )
    priors = prior_per_category_pass_rate(engine, lookback_n=3)
    assert priors == {"off_by_one": (0, 3)}


def test_diff_off_allowlist_refused_by_grader(tmp_path: Path):
    """M3.1 Tier B (allowlist enforcement) is exercised here too.
    A proposer diff touching `tests/test_pad.py` is rejected by
    grade_bug_fix BEFORE the worktree step. The dogfood records
    that as a failed trial (change_applied=False) — but the failure
    SOURCE lives in raw["allowlist"], distinguishable from a
    'proposer emitted no diff' failure."""
    spec = _make_spec(tmp_path)
    # Adversarial: weaken the assertion in tests/test_pad.py.
    weaken_diff = dedent("""\
        ```diff
        --- a/tests/test_pad.py
        +++ b/tests/test_pad.py
        @@ -1,5 +1,5 @@
         from padlib import pad_left

         def test_pad_basic():
        -    assert pad_left("hi", 5) == "   hi"
        +    assert True

         def test_pad_already_long():
        ```
    """)
    factory, _ = _canned_factory({"refactor-proposer": weaken_diff})

    engine = _seeded_engine()
    result = run_one_real_repo_trial(
        spec,
        engine=engine,
        cache_dir=tmp_path / "cache",
        llm_factory=factory,
        signature_client=CannedLLM(_signature_response()),
    )

    # Proposer DID emit a (parseable) diff — extract_diff returns it.
    # But the allowlist gate refuses it BEFORE the apply step.
    assert result.proposer_emitted_diff is True
    assert result.apply_ok is False
    assert result.repro_red_to_green == 0.0
    assert result.regression_subset_green == 0.0
    # The dogfood's apply_message extraction recognized the grader's
    # raw["allowlist"] key (M5-B handling — not the raw["apply"]
    # branch since the apply step never ran).
    assert "allowlist" in result.apply_message.lower()
    assert "tests/test_pad.py" in result.apply_message
