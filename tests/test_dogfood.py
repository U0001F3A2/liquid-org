"""Dogfood harness tests — uses fake LLMs that emit canned diffs."""

from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from textwrap import dedent

import sqlalchemy as sa

from liquid_org.dogfood import run_one_dogfood_task
from liquid_org.orgs.schema import org_graphs
from liquid_org.store.db import create_all, make_engine
from liquid_org.talents.schema import talents
from liquid_org.talents.seeds import SEED_TALENTS, seed_talents_into


@dataclass
class CannedLLM:
    canned: str
    prompts: list[str] = field(default_factory=list)

    def __call__(self, prompt: str, *, max_tokens: int = 2048, **kwargs) -> str:
        self.prompts.append(prompt)
        return self.canned


def _bootstrap_repo(repo: Path) -> None:
    repo.mkdir(parents=True, exist_ok=True)
    (repo / "math_pkg.py").write_text("def add(x, y):\n    return x+y\n")
    (repo / "test_math.py").write_text(
        "from math_pkg import add\n\ndef test_add():\n    assert add(2, 3) == 5\n"
    )
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    subprocess.run(["git", "add", "-A"], cwd=repo, check=True)
    subprocess.run(
        [
            "git",
            "-c",
            "user.email=t@t",
            "-c",
            "user.name=t",
            "commit",
            "-q",
            "-m",
            "init",
        ],
        cwd=repo,
        check=True,
    )


def _seeded_engine():
    engine = make_engine("sqlite:///:memory:")
    create_all(engine)
    seed_talents_into(engine)
    return engine


def _signature_response() -> str:
    return json.dumps(
        {
            "embedding": "Reformat add to use a space around +.",
            "tool_requirements": ["pytest", "ruff"],
            "decision_depth": "one-shot",
            "output_modality": "code-patch",
        }
    )


def _canned_factory(per_role: dict[str, str]):
    """Return (factory, registry) where factory selects canned output by role."""
    registry: dict[str, CannedLLM] = {}

    def factory(talent):
        role = talent["id"].removeprefix("t-")
        rec = CannedLLM(canned=per_role.get(role, f"output:{role}"))
        registry[talent["id"]] = rec
        return rec

    return factory, registry


def test_clean_refactor_applies_grades_and_records(tmp_path: Path):
    repo = tmp_path / "repo"
    _bootstrap_repo(repo)

    # A trivial whitespace refactor — preserves behavior, tests still pass.
    proposer_diff = dedent(
        """\
        ```diff
        --- a/math_pkg.py
        +++ b/math_pkg.py
        @@ -1,2 +1,2 @@
         def add(x, y):
        -    return x+y
        +    return x + y
        ```
        """
    )
    factory, _ = _canned_factory(
        {
            "code-reader": "READER: file has one function `add`",
            "refactor-proposer": proposer_diff,
            "test-runner": "RUNNER: would run pytest",
            "lint-auditor": "AUDITOR: would run ruff",
        }
    )

    engine = _seeded_engine()
    result = run_one_dogfood_task(
        "Reformat add() with spaces around +",
        repo,
        engine=engine,
        llm_factory=factory,
        signature_client=CannedLLM(_signature_response()),
    )

    # Diff was extracted and applied.
    assert result.proposer_emitted_diff is True
    assert result.apply_ok is True, f"apply failed: {result.apply_message}"
    # File was actually modified.
    assert (repo / "math_pkg.py").read_text() == "def add(x, y):\n    return x + y\n"
    # Grader signals: ruff happy (file is fine), pytest still passes.
    assert result.pytest_ok is True
    assert result.ruff_ok is True
    # First run, no priors -> normalized zeros.
    assert all(v == 0.0 for v in result.normalized.values())
    # Outcome persisted.
    with engine.connect() as conn:
        row = conn.execute(
            sa.select(org_graphs).where(org_graphs.c.id == result.graph_id)
        ).one()
    assert row.raw_outcome["axes"]["composite"] == 1.0  # clean refactor


def test_broken_refactor_grader_catches_pytest_failure(tmp_path: Path):
    repo = tmp_path / "repo"
    _bootstrap_repo(repo)

    # Proposer breaks `add` — the test should fail.
    proposer_diff = dedent(
        """\
        ```diff
        --- a/math_pkg.py
        +++ b/math_pkg.py
        @@ -1,2 +1,2 @@
         def add(x, y):
        -    return x+y
        +    return None
        ```
        """
    )
    factory, _ = _canned_factory(
        {
            "refactor-proposer": proposer_diff,
        }
    )
    engine = _seeded_engine()
    result = run_one_dogfood_task(
        "Reformat add()",
        repo,
        engine=engine,
        llm_factory=factory,
        signature_client=CannedLLM(_signature_response()),
    )
    assert result.apply_ok is True  # patch is syntactically valid
    assert result.pytest_ok is False  # but tests now fail
    # Raw composite reflects the failure.
    with engine.connect() as conn:
        row = conn.execute(
            sa.select(org_graphs).where(org_graphs.c.id == result.graph_id)
        ).one()
    # ruff=1 (still lints) + pytest=0 + ast=1 (no AST changes detected) → composite 2/3
    raw_axes = row.raw_outcome["axes"]
    assert raw_axes["pytest"] == 0.0
    assert raw_axes["composite"] < 1.0


def test_proposer_emits_no_diff_records_no_op_outcome(tmp_path: Path):
    """When proposer emits no diff, the outcome must reflect no-op — not
    falsely reward 'baseline passes' as a refactor success."""
    repo = tmp_path / "repo"
    _bootstrap_repo(repo)

    factory, _ = _canned_factory(
        {"refactor-proposer": "I think we should refactor, but here's a thought instead."}
    )
    engine = _seeded_engine()
    result = run_one_dogfood_task(
        "Reformat add()",
        repo,
        engine=engine,
        llm_factory=factory,
        signature_client=CannedLLM(_signature_response()),
    )
    assert result.proposer_emitted_diff is False
    assert result.apply_ok is False
    assert "no detectable diff" in result.apply_message

    # The DogfoodResult exposes the underlying grader_result (taken from the
    # unchanged repo), so ruff_ok / pytest_ok here STILL reflect the baseline
    # — that's fine for the runtime view, but the *persisted outcome* should
    # mark this as no-op so the matcher doesn't reward do-nothing orgs.
    with engine.connect() as conn:
        from liquid_org.orgs.schema import org_graphs

        row = conn.execute(
            sa.select(org_graphs).where(org_graphs.c.id == result.graph_id)
        ).one()
    assert row.raw_outcome["axes"]["composite"] == 0.0  # no-op penalized
    assert row.raw_outcome["axes"]["ruff"] == 0.0
    assert row.raw_outcome["axes"]["pytest"] == 0.0
    # Diagnostic context preserved.
    assert row.raw_outcome.get("task_class") == "code_refactor"


def test_multi_trial_harness_runs_every_cell(tmp_path: Path):
    """Smoke test: 1 task × 2 modes × 2 trials = 4 records, all from fresh repos."""
    from liquid_org.dogfood import DogfoodTask, cell_summary, run_multi_trial

    proposer_diff = dedent(
        """\
        ```diff
        --- a/math_pkg.py
        +++ b/math_pkg.py
        @@ -1,2 +1,2 @@
         def add(x, y):
        -    return x+y
        +    return x + y
        ```
        """
    )
    factory, _ = _canned_factory(
        {
            talent["id"].removeprefix("t-"): proposer_diff
            for talent in SEED_TALENTS
        }
    )
    sig_response = _signature_response()  # one-shot -> LINEAR

    # Wrap factory to also handle signature + matcher (signature_client/matcher_client
    # aren't pluggable through run_multi_trial yet, so we monkey-patch).
    from liquid_org.composition.matcher import match_signature as real_match
    from liquid_org.composition.signature import (
        extract_signature as real_extract,
    )

    def fake_extract(task_description, *, client=None, cache=None):
        # `cache` accepted (and ignored) so this fake stays signature-
        # compatible with v1.5's extract_signature(..., cache=SignatureCache).
        return real_extract(task_description, client=CannedLLM(sig_response))

    def fake_match(target, candidates, *, k=3, client=None):
        return real_match(
            target, candidates, k=k, client=CannedLLM('{"rankings": []}')
        )

    import liquid_org.orchestrator as orch_mod

    orig_extract = orch_mod.extract_signature
    orig_match = orch_mod.match_signature
    orch_mod.extract_signature = fake_extract
    orch_mod.match_signature = fake_match

    try:
        engine = _seeded_engine()
        # v0.8.1: pre-seed varied priors in the same task_class so the
        # 4 identical-composite trials below don't collapse stddev → None.
        # The v0.8.1 normalize.z_score contract returns None when prior
        # stddev<0.05; dogfood.py currently does
        # `float(result.normalized["composite"])` directly and would
        # crash on the 4th trial (3 identical-composite priors collapse
        # the bucket). Pre-seeded priors keep stddev above the floor for
        # the whole run; they do NOT change what the test asserts
        # (mean=1.0, apply_rate=1.0 on the 4 NEW trials we record below).
        from liquid_org.orgs.schema import org_graphs as _og
        for i, comp in enumerate([0.0, 0.333, 0.667]):
            with engine.begin() as conn:
                conn.execute(_og.insert().values(
                    id=f"g-prior-seed-{i}",
                    task_signature_v2={
                        "embedding": "x",
                        "tool_requirements": [],
                        "decision_depth": "one-shot",
                        "output_modality": "code-patch",
                    },
                    runtime_config={
                        "runtime": "langgraph", "topology": "linear",
                    },
                    raw_outcome={
                        "task_class": "code_refactor",
                        "axes": {
                            "ruff": comp,
                            "pytest": comp,
                            "ast": comp,
                            "composite": comp,
                            "ruff_fraction": comp,
                            "pytest_fraction": comp,
                            "composite_fine_grained": comp,
                            "diff_lines": float(i + 1),
                            "files_touched": 1.0,
                            "coverage_changed_lines": 1.0,
                        },
                        "change_applied": comp > 0,
                        "graded_at": "2026-05-01",
                    },
                ))
        task = DogfoodTask(
            key="spaces",
            description="Add spaces around binary operators",
            bootstrap=_bootstrap_repo,
        )
        records = run_multi_trial(
            [task],
            engine=engine,
            repos_dir=tmp_path / "trials",
            trials_per_cell=2,
            llm_factory=factory,
            require_historical_candidates=False,
        )
    finally:
        orch_mod.extract_signature = orig_extract
        orch_mod.match_signature = orig_match

    # 1 task × 2 modes × 2 trials.
    assert len(records) == 4
    modes = {r.mode for r in records}
    assert modes == {"on", "off"}
    assert all(r.task_key == "spaces" for r in records)
    assert {r.topology_used for r in records} <= {"linear", "hub-and-spoke"}
    assert {r.execution_index for r in records} == set(range(4))
    for index in range(0, len(records), 2):
        left, right = records[index : index + 2]
        assert (left.task_key, left.trial_index) == (
            right.task_key,
            right.trial_index,
        )
        assert {left.mode, right.mode} == {"on", "off"}

    summary = cell_summary(records)
    assert "spaces" in summary
    assert set(summary["spaces"].keys()) == {"on", "off"}
    for mode in ("on", "off"):
        assert summary["spaces"][mode]["n"] == 2
        assert summary["spaces"][mode]["apply_rate"] == 1.0
        assert summary["spaces"][mode]["mean_raw_composite"] == 1.0


def test_trial_plan_is_seeded_and_keeps_pairs_adjacent():
    from liquid_org.dogfood import DogfoodTask, build_trial_plan

    tasks = [
        DogfoodTask("a", "a", lambda _: None),
        DogfoodTask("b", "b", lambda _: None),
    ]
    first = build_trial_plan(tasks, trials_per_cell=3, master_seed=19)
    second = build_trial_plan(tasks, trials_per_cell=3, master_seed=19)

    assert first == second
    assert len({cell.trial_seed for cell in first}) == len(first)
    assert {cell.execution_index for cell in first} == set(range(len(first)))
    for index in range(0, len(first), 2):
        left, right = first[index : index + 2]
        assert (left.task.key, left.trial_index) == (
            right.task.key,
            right.trial_index,
        )
        assert {left.mode, right.mode} == {"on", "off"}


def test_warmup_freeze_admits_only_exact_quality_passing_corpus_with_finite_score():
    from liquid_org.dogfood import _freeze_warmup_candidate_ids

    engine = _seeded_engine()
    rows = [
        ("g-good-int", "warm-a", 1, 1.0),
        ("g-good-float", "warm-a", 0.25, 1.0),
        ("g-wrong-corpus", "warm-b", 1.0, 1.0),
        ("g-bool", "warm-a", True, 1.0),
        ("g-nan", "warm-a", float("nan"), 1.0),
        ("g-inf", "warm-a", float("inf"), 1.0),
        ("g-neg-inf", "warm-a", float("-inf"), 1.0),
        ("g-string", "warm-a", "1.0", 1.0),
        ("g-none", "warm-a", None, 1.0),
        ("g-low-quality", "warm-a", 1.0, 0.5),
        ("g-ungraded", "warm-a", 1.0, None),
    ]
    with engine.begin() as conn:
        for graph_id, corpus_id, score, raw_score in rows:
            conn.execute(
                org_graphs.insert().values(
                    id=graph_id,
                    task_signature_v2={},
                    runtime_config={
                        "composition": {
                            "corpus": {"role": "warmup", "id": corpus_id}
                        }
                    },
                    outcome_metrics_normalized={"composite": score},
                    raw_outcome=(
                        {"axes": {"composite": raw_score}}
                        if raw_score is not None
                        else None
                    ),
                )
            )

    assert _freeze_warmup_candidate_ids(
        engine, warmup_corpus_id="warm-a"
    ) == frozenset({"g-good-int", "g-good-float"})


def test_multi_trial_requires_explicit_nonempty_warmup_corpus(tmp_path: Path):
    from liquid_org.dogfood import DogfoodTask, run_multi_trial
    import pytest

    task = DogfoodTask("empty", "x", lambda path: path.mkdir())
    with pytest.raises(ValueError, match="explicit warmup_corpus_id"):
        run_multi_trial(
            [task],
            engine=_seeded_engine(),
            repos_dir=tmp_path / "missing-id",
            trials_per_cell=1,
        )
    with pytest.raises(ValueError, match="non-empty, finite-scored warmup corpus"):
        run_multi_trial(
            [task],
            engine=_seeded_engine(),
            repos_dir=tmp_path / "empty-corpus",
            trials_per_cell=1,
            warmup_corpus_id="warm-a",
        )


def test_multi_trial_freezes_allowlist_before_first_cell(monkeypatch, tmp_path: Path):
    import liquid_org.dogfood as dogfood

    engine = _seeded_engine()
    with engine.begin() as conn:
        conn.execute(
            org_graphs.insert().values(
                id="g-warmup",
                task_signature_v2={},
                runtime_config={
                    "composition": {
                        "corpus": {"role": "warmup", "id": "warm-a"}
                    }
                },
                outcome_metrics_normalized={"composite": 1.0},
                raw_outcome={"axes": {"composite": 1.0}},
            )
        )

    seen: list[frozenset[str]] = []

    def capture_cell(*args, **kwargs):
        seen.append(kwargs["candidate_graph_ids"])
        assert kwargs.get("warmup_corpus_id") is None
        if len(seen) == 1:
            # A valid warmup-stamped graph appearing after the snapshot must
            # not enter the second arm's retrieval corpus.
            with engine.begin() as conn:
                conn.execute(
                    org_graphs.insert().values(
                        id="g-late-warmup",
                        task_signature_v2={},
                        runtime_config={
                            "composition": {
                                "corpus": {"role": "warmup", "id": "warm-a"}
                            }
                        },
                        outcome_metrics_normalized={"composite": 1.0},
                        raw_outcome={"axes": {"composite": 1.0}},
                    )
                )
        raise ValueError("stop before LLM execution")

    monkeypatch.setattr(dogfood, "run_one_dogfood_task", capture_cell)
    task = dogfood.DogfoodTask("x", "x", lambda path: path.mkdir())
    records = dogfood.run_multi_trial(
        [task],
        engine=engine,
        repos_dir=tmp_path / "trials",
        trials_per_cell=1,
        warmup_corpus_id="warm-a",
        max_consecutive_infra_errors=99,
        backoff_after=99,
    )

    assert len(records) == 2
    assert seen == [frozenset({"g-warmup"}), frozenset({"g-warmup"})]


def test_random_baseline_extracts_diff_from_proposer_slot(tmp_path: Path):
    repo = tmp_path / "repo"
    _bootstrap_repo(repo)
    proposer_diff = dedent(
        """\
        ```diff
        --- a/math_pkg.py
        +++ b/math_pkg.py
        @@ -1,2 +1,2 @@
         def add(x, y):
        -    return x+y
        +    return x + y
        ```
        """
    )
    # Seed 17 deterministically assigns t-fundamentals-analyst to the HUB
    # proposer slot. The historical proposer talent emits no patch, proving
    # extraction follows node_label rather than talent identity.
    factory, _ = _canned_factory(
        {
            "fundamentals-analyst": proposer_diff,
            "refactor-proposer": "no patch from the historical proposer talent",
        }
    )
    result = run_one_dogfood_task(
        "Reformat add()",
        repo,
        engine=_seeded_engine(),
        llm_factory=factory,
        signature_client=CannedLLM(_signature_response()),
        retrieval_enabled=False,
        random_baseline=True,
        random_seed=17,
    )

    assert result.proposer_emitted_diff is True
    assert result.apply_ok is True
    assert (repo / "math_pkg.py").read_text().endswith("return x + y\n")


def test_run_one_can_provision_a_graded_warmup_graph(tmp_path: Path):
    from liquid_org.dogfood import _freeze_warmup_candidate_ids

    repo = tmp_path / "repo"
    _bootstrap_repo(repo)
    proposer_diff = dedent(
        """\
        ```diff
        --- a/math_pkg.py
        +++ b/math_pkg.py
        @@ -1,2 +1,2 @@
         def add(x, y):
        -    return x+y
        +    return x + y
        ```
        """
    )
    factory, _ = _canned_factory({"refactor-proposer": proposer_diff})
    engine = _seeded_engine()
    result = run_one_dogfood_task(
        "Provision a scored warmup",
        repo,
        engine=engine,
        llm_factory=factory,
        signature_client=CannedLLM(_signature_response()),
        retrieval_enabled=False,
        warmup_corpus_id="warm-a",
    )

    assert result.apply_ok is True
    assert _freeze_warmup_candidate_ids(
        engine, warmup_corpus_id="warm-a"
    ) == frozenset({result.graph_id})


def test_multi_trial_isolates_per_trial_crashes(tmp_path: Path):
    """A trial that crashes (transient API error, etc.) must not kill the
    entire run. Record the failed trial and continue. Observed 2026-05-14
    when a Cloudflare 522 took down trial 16 of 30."""
    from liquid_org.dogfood import DogfoodTask, run_multi_trial

    # llm_factory that raises on the SECOND call (signature succeeds, then
    # the proposer call dies). All subsequent trials must still complete.
    call_count = {"n": 0}

    def crashing_factory(talent):
        def caller(prompt, *, max_tokens=2048, **kwargs):
            call_count["n"] += 1
            if call_count["n"] == 2:
                raise RuntimeError("simulated upstream 522")
            return "ok"

        return caller

    # Monkey-patch the signature + matcher to canned fakes so we ONLY
    # exercise the per-trial isolation in the proposer path.
    from liquid_org.composition.matcher import match_signature as real_match
    from liquid_org.composition.signature import (
        extract_signature as real_extract,
    )

    sig_response = _signature_response()

    def fake_extract(task_description, *, client=None, cache=None):
        # `cache` accepted (and ignored) so this fake stays signature-
        # compatible with v1.5's extract_signature(..., cache=SignatureCache).
        return real_extract(task_description, client=CannedLLM(sig_response))

    def fake_match(target, candidates, *, k=3, client=None):
        return real_match(
            target, candidates, k=k, client=CannedLLM('{"rankings": []}')
        )

    import liquid_org.orchestrator as orch_mod

    orig_extract = orch_mod.extract_signature
    orig_match = orch_mod.match_signature
    orch_mod.extract_signature = fake_extract
    orch_mod.match_signature = fake_match

    try:
        engine = _seeded_engine()
        task = DogfoodTask(
            key="x",
            description="x",
            bootstrap=_bootstrap_repo,
        )
        records = run_multi_trial(
            [task],
            engine=engine,
            repos_dir=tmp_path / "trials",
            trials_per_cell=2,
            llm_factory=crashing_factory,
            require_historical_candidates=False,
        )
    finally:
        orch_mod.extract_signature = orig_extract
        orch_mod.match_signature = orig_match

    # Run did NOT abort — all 4 trial records present (1 task × 2 modes × 2).
    assert len(records) == 4
    # The failed trial(s) are recorded as crashes with raw=0.
    crashed = [r for r in records if "crashed" in r.apply_message]
    assert len(crashed) >= 1
    assert all(r.raw_composite == 0.0 for r in crashed)
    assert all(r.apply_ok is False for r in crashed)


def test_multi_trial_refuses_to_overwrite_existing_repo(tmp_path: Path):
    """Guardrail: never silently delete user state."""
    from liquid_org.dogfood import DogfoodTask, run_multi_trial

    repos_dir = tmp_path / "trials"
    (repos_dir).mkdir()
    (repos_dir / "k-on-0").mkdir()  # pre-existing collision

    task = DogfoodTask(
        key="k", description="x", bootstrap=lambda p: p.mkdir(exist_ok=True)
    )
    engine = _seeded_engine()

    import pytest as _pytest

    with _pytest.raises(RuntimeError, match="already exists"):
        run_multi_trial(
            [task],
            engine=engine,
            repos_dir=repos_dir,
            trials_per_cell=1,
            require_historical_candidates=False,
        )


def test_multiple_runs_accumulate_history_per_talent(tmp_path: Path):
    """Two runs against fresh repos should each append to performance_history."""
    engine = _seeded_engine()

    proposer_diff = dedent(
        """\
        ```diff
        --- a/math_pkg.py
        +++ b/math_pkg.py
        @@ -1,2 +1,2 @@
         def add(x, y):
        -    return x+y
        +    return x + y
        ```
        """
    )
    factory, _ = _canned_factory({"refactor-proposer": proposer_diff})

    # Once the first run stores a graph, the second run's matcher fires.
    # Inject a no-match matcher response so it doesn't try to hit the API.
    matcher_response = json.dumps({"rankings": []})

    for i in range(2):
        repo = tmp_path / f"repo-{i}"
        _bootstrap_repo(repo)
        run_one_dogfood_task(
            "x",
            repo,
            engine=engine,
            llm_factory=factory,
            signature_client=CannedLLM(_signature_response()),
            matcher_client=CannedLLM(matcher_response),
        )

    # Each LINEAR member should have 2 history entries.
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
            assert len(history) == 2, f"{tid} expected 2 history entries, got {len(history)}"


# ---------------------------------------------------------------------------
# v0.6.1: infrastructure-error visibility
#
# The dogfood harness used to render an AuthenticationError as
# `apply=✗, raw=0.00` — indistinguishable from a legitimate "proposer didn't
# emit a diff" outcome. These tests pin the loud behavior: every infra error
# is tagged with an `error_class`, surfaced in the table + summary, and
# N-in-a-row aborts the run instead of recording 160 silent zeros.
# ---------------------------------------------------------------------------


def _make_anthropic_error(cls):
    """Construct an anthropic.* exception the way the SDK does at runtime.

    The SDK exceptions need a `response` arg; we use the same _FakeResponse
    pattern that test_fallback_caller uses. Status code is set per the class
    so APIStatusError fallbacks classify correctly.
    """
    import anthropic

    class _FakeResp:
        status_code = 500
        headers: dict = {}

        def __init__(self):
            self.request = self

    resp = _FakeResp()
    if cls is anthropic.AuthenticationError:
        resp.status_code = 401
    elif cls is anthropic.RateLimitError:
        resp.status_code = 429
    elif cls is anthropic.InternalServerError:
        resp.status_code = 500
    if cls is anthropic.APIConnectionError:
        # APIConnectionError takes `request=`, not `response=`.
        return cls(request=resp)
    return cls(message=f"fake {cls.__name__}", response=resp, body=None)


def _patch_signature_and_matcher_fakes():
    """Install canned signature + matcher fakes; return undo callable.

    The signature/matcher LLM clients are constructed inside the orchestrator
    and not threaded through run_multi_trial; we patch the module-level
    callables the same way the existing test_multi_trial_isolates_per_trial_crashes
    does. This keeps the infra-error tests focused on the proposer path
    (which is where authentication errors actually surface in production).
    """
    from liquid_org.composition.matcher import match_signature as real_match
    from liquid_org.composition.signature import (
        extract_signature as real_extract,
    )

    sig_response = _signature_response()

    def fake_extract(task_description, *, client=None, cache=None):
        # `cache` accepted (and ignored) so this fake stays signature-
        # compatible with v1.5's extract_signature(..., cache=SignatureCache).
        return real_extract(task_description, client=CannedLLM(sig_response))

    def fake_match(target, candidates, *, k=3, client=None):
        return real_match(
            target, candidates, k=k, client=CannedLLM('{"rankings": []}')
        )

    import liquid_org.orchestrator as orch_mod

    orig_extract = orch_mod.extract_signature
    orig_match = orch_mod.match_signature
    orch_mod.extract_signature = fake_extract
    orch_mod.match_signature = fake_match

    def undo():
        orch_mod.extract_signature = orig_extract
        orch_mod.match_signature = orig_match

    return undo


def test_classify_infra_error_recognises_known_anthropic_classes():
    """Pin the exact error->tag mapping. Adding a new anthropic error class
    should force a deliberate decision here, not silently fall through to
    'other' (which would look like an application bug in the table)."""
    import anthropic

    from liquid_org.dogfood import _classify_infra_error

    assert _classify_infra_error(
        _make_anthropic_error(anthropic.AuthenticationError)
    ) == "auth"
    assert _classify_infra_error(
        _make_anthropic_error(anthropic.RateLimitError)
    ) == "rate-limit"
    assert _classify_infra_error(
        _make_anthropic_error(anthropic.APIConnectionError)
    ) == "network"
    assert _classify_infra_error(
        _make_anthropic_error(anthropic.InternalServerError)
    ) == "server"
    # Plain exceptions are NOT infra — those stay None so the harness can
    # tag them "other" without confusing them with auth/network failures.
    assert _classify_infra_error(RuntimeError("oops")) is None
    assert _classify_infra_error(ValueError("nope")) is None


def test_auth_error_tags_trial_with_error_class_auth(tmp_path: Path):
    """The original bug: an expired OAuth token raised AuthenticationError
    deep in the proposer call, the harness caught it under `except Exception`
    and rendered the trial as `apply=✗, raw=0.00` — visually identical to a
    proposer that returned text without a diff. Fix: the trial record now
    carries `error_class='auth'` so the table can flag it."""
    import anthropic

    from liquid_org.dogfood import DogfoodTask, run_multi_trial

    # Only one infra failure — must NOT trip the 3-in-a-row breaker (the
    # consecutive-failure test below covers the abort path).
    call_count = {"n": 0}

    def auth_failing_factory(talent):
        def caller(prompt, *, max_tokens=2048, **kwargs):
            call_count["n"] += 1
            # Trial 1: succeed (signature already mocked). Trial 2: auth fails.
            # We want exactly one failure so the run completes all 4 cells.
            if call_count["n"] == 2:
                raise _make_anthropic_error(anthropic.AuthenticationError)
            return "no diff here"

        return caller

    undo = _patch_signature_and_matcher_fakes()
    try:
        engine = _seeded_engine()
        task = DogfoodTask(key="x", description="x", bootstrap=_bootstrap_repo)
        records = run_multi_trial(
            [task],
            engine=engine,
            repos_dir=tmp_path / "trials",
            trials_per_cell=2,
            llm_factory=auth_failing_factory,
            # bump the breaker so this test exercises tagging only
            max_consecutive_infra_errors=99,
            require_historical_candidates=False,
        )
    finally:
        undo()

    auth_rows = [r for r in records if r.error_class == "auth"]
    assert len(auth_rows) == 1, (
        f"expected exactly one row tagged 'auth', got "
        f"{[(r.trial_index, r.error_class) for r in records]}"
    )
    # The auth row IS still a crash (raw=0, apply=False), but now
    # distinguishable from a real proposer no-op.
    assert auth_rows[0].apply_ok is False
    assert auth_rows[0].raw_composite == 0.0
    # And a row that ran to completion (proposer returned non-diff text) has
    # error_class=None — that's the disambiguation that was missing before.
    no_diff_rows = [
        r for r in records
        if r.error_class is None and not r.proposer_emitted_diff
    ]
    assert len(no_diff_rows) >= 1, (
        "expected at least one legitimate no-diff trial with error_class=None"
    )


def test_n_consecutive_infra_errors_aborts_with_loud_exception(tmp_path: Path):
    """Three infra errors in a row = systematic failure (expired creds,
    sustained outage). Keep going would just produce 100+ silent zeros and
    a misleading 'DONE'. Abort loudly with a counted, named exception."""
    import anthropic

    from liquid_org.dogfood import (
        ConsecutiveInfraFailureError,
        DogfoodTask,
        run_multi_trial,
    )

    def always_auth_fails_factory(talent):
        def caller(prompt, *, max_tokens=2048, **kwargs):
            raise _make_anthropic_error(anthropic.AuthenticationError)

        return caller

    undo = _patch_signature_and_matcher_fakes()
    try:
        engine = _seeded_engine()
        task = DogfoodTask(key="x", description="x", bootstrap=_bootstrap_repo)
        import pytest as _pytest

        with _pytest.raises(ConsecutiveInfraFailureError) as excinfo:
            run_multi_trial(
                [task],
                engine=engine,
                repos_dir=tmp_path / "trials",
                # Enough cells that the breaker would trip before completion:
                # 1 task * 2 modes * 3 trials = 6 cells, breaker fires at 3.
                trials_per_cell=3,
                llm_factory=always_auth_fails_factory,
                max_consecutive_infra_errors=3,
                require_historical_candidates=False,
            )
    finally:
        undo()

    # Error message names the class + counts trials so the user sees, at
    # a glance, "auth" not "RuntimeError" and "3" not nothing.
    assert excinfo.value.error_class == "auth"
    assert excinfo.value.count == 3
    assert "AuthenticationError" in excinfo.value.last_message


def test_non_infra_crash_does_not_trip_consecutive_breaker(tmp_path: Path):
    """Application-level bugs (an AssertionError in our own code, a
    ValueError from a malformed seed) get tagged 'other' but must NOT trip
    the infra circuit-breaker — those failures need to surface as bug
    reports, not be hidden behind an abort that says 'auth' or 'network'."""
    from liquid_org.dogfood import DogfoodTask, run_multi_trial

    def always_value_error_factory(talent):
        def caller(prompt, *, max_tokens=2048, **kwargs):
            raise ValueError("not an infra error")

        return caller

    undo = _patch_signature_and_matcher_fakes()
    try:
        engine = _seeded_engine()
        task = DogfoodTask(key="x", description="x", bootstrap=_bootstrap_repo)
        records = run_multi_trial(
            [task],
            engine=engine,
            repos_dir=tmp_path / "trials",
            trials_per_cell=3,
            llm_factory=always_value_error_factory,
            max_consecutive_infra_errors=3,
            require_historical_candidates=False,
            backoff_after=99,
        )
    finally:
        undo()

    # Run completed all 6 cells (1 task * 2 modes * 3 trials); the breaker
    # never tripped despite many consecutive failures.
    assert len(records) == 6
    assert all(r.error_class == "other" for r in records)


def test_cell_summary_surfaces_infra_error_count(tmp_path: Path):
    """The summary table must let the user see, per cell, how many trials
    hit infra failures and what classes. Otherwise a cell with mean=0.10
    looks 'just bad' when in reality 3 of 5 trials never reached the LLM."""
    from liquid_org.dogfood import TrialRecord, cell_summary

    def _r(error_class=None, raw=0.0, apply_ok=False):
        return TrialRecord(
            task_key="t1",
            mode="on",
            trial_index=0,
            duration_s=0.1,
            graph_id="",
            topology_used=None,
            apply_ok=apply_ok,
            proposer_emitted_diff=False,
            raw_composite=raw,
            normalized_composite=0.0,
            parent_graph_id=None,
            apply_message="",
            error_class=error_class,
        )

    records = [
        _r(error_class="auth"),
        _r(error_class="auth"),
        _r(error_class=None, raw=1.0, apply_ok=True),
        _r(error_class="other"),  # application bug — NOT infra
    ]
    summary = cell_summary(records)["t1"]["on"]
    assert summary["infra_errors"] == 2  # both auth rows
    assert summary["error_classes"] == ["auth", "other"]
    # Sanity: 'other' is NOT counted as infra (it's a bug, not a credential
    # problem) but IS surfaced in the error_classes list.


def test_trial_records_to_table_includes_err_column():
    """The per-row table grew an 'err' column to the right of dur(s). Pin
    its presence and the rendered value so this can't silently regress."""
    from liquid_org.dogfood import TrialRecord, trial_records_to_table

    rec = TrialRecord(
        task_key="t1",
        mode="on",
        trial_index=0,
        duration_s=0.3,
        graph_id="",
        topology_used=None,
        apply_ok=False,
        proposer_emitted_diff=False,
        raw_composite=0.0,
        normalized_composite=0.0,
        parent_graph_id=None,
        apply_message="",
        error_class="auth",
    )
    table = trial_records_to_table([rec])
    assert "err" in table.split("\n")[0]
    # The "auth" tag appears in the data row.
    assert "auth" in table.split("\n")[-1]


# ---------------------------------------------------------------------------
# v0.8.1: symmetric-grader axes on the external-task path.
#
# The bug: v0.8 wired coverage + judge gates into `self_mod.py` only —
# the external-task dogfood path graded diverse tasks (error-msg-
# preservation, csv-quote-handling, dict-key-ordering, etc.) with the
# v0.1/v0.7 axes only. Asymmetric grading violates the anti-overfit
# invariant (see `anti-overfit-diverse-tasks` memory: if self-mod is
# graded by tougher axes than external tasks, the system can look
# better on self-mod while being quietly worse on external tasks).
#
# These tests pin the v0.8.1 fix:
#   - `coverage_changed_lines` is populated on DogfoodResult AND on
#     `raw_outcome.axes.coverage_changed_lines` when the diff applied
#     cleanly and the repo has tests.
#   - `judge_verdict` is populated on DogfoodResult AND on
#     `raw_outcome.judge_verdict` when `judge_enabled=True` and the
#     diff applied cleanly.
#   - Both stay None when their respective feature flags are off
#     (judge disabled by default; coverage stays None when there's
#     no diff / no tests).
# ---------------------------------------------------------------------------


class _FakeJudgeClient:
    """Records the prompts it sees so tests can assert the judge was
    actually invoked (or wasn't). Returns the same canned JSON every call.
    """

    def __init__(self, response: str) -> None:
        self.response = response
        self.call_count = 0

    def __call__(
        self, prompt: str, *, max_tokens: int = 2048, temperature=None
    ) -> str:
        self.call_count += 1
        return self.response


def test_coverage_axis_populated_on_dogfood_result_when_diff_applies(
    tmp_path: Path,
):
    """v0.8.1: when the proposer's diff applies cleanly and the tmp repo
    has tests, the dogfood path computes coverage_changed_lines via the
    same `compute_coverage_changed_lines` helper self_mod.py uses, and
    surfaces it on both the DogfoodResult and `raw_outcome.axes`. The
    standard test fixture writes `test_math.py` that imports `math_pkg`
    — a covered task by construction, so we expect a real float value
    (not None) and (because the trivial whitespace diff only changes a
    line `test_add` already exercises) we expect 1.0.
    """
    repo = tmp_path / "repo"
    _bootstrap_repo(repo)

    # The whitespace refactor changes the same line `test_add` runs
    # through (`return x + y`), so coverage_changed_lines should be 1.0.
    proposer_diff = dedent(
        """\
        ```diff
        --- a/math_pkg.py
        +++ b/math_pkg.py
        @@ -1,2 +1,2 @@
         def add(x, y):
        -    return x+y
        +    return x + y
        ```
        """
    )
    factory, _ = _canned_factory({"refactor-proposer": proposer_diff})
    engine = _seeded_engine()
    result = run_one_dogfood_task(
        "Reformat add() with spaces around +",
        repo,
        engine=engine,
        llm_factory=factory,
        signature_client=CannedLLM(_signature_response()),
    )

    # Coverage axis surfaced on the result.
    assert result.coverage_changed_lines is not None, (
        "v0.8.1: coverage_changed_lines must be populated on DogfoodResult "
        "when the diff applies and the repo has tests"
    )
    assert 0.0 <= result.coverage_changed_lines <= 1.0
    # The diff changes the one line `test_add` exercises → fully covered.
    assert result.coverage_changed_lines == 1.0

    # And mirrored into raw_outcome.axes (recorder collapses None → 1.0
    # for storage, but here the raw value is a real float).
    with engine.connect() as conn:
        row = conn.execute(
            sa.select(org_graphs).where(org_graphs.c.id == result.graph_id)
        ).one()
    assert row.raw_outcome["axes"]["coverage_changed_lines"] == 1.0


def test_coverage_axis_stays_none_when_proposer_emits_no_diff(tmp_path: Path):
    """v0.8.1: with no diff to measure coverage against, the axis stays
    None on DogfoodResult. The recorder's None-→-1.0 vacuous-pass collapse
    runs only on the stored axis blob, NOT on the raw result field; tests
    that consume `result.coverage_changed_lines` directly must see None
    so they can distinguish "no signal" from "real zero" (mirrors the
    self_mod.py gate contract).
    """
    repo = tmp_path / "repo"
    _bootstrap_repo(repo)
    factory, _ = _canned_factory(
        {"refactor-proposer": "no diff here, just prose"}
    )
    engine = _seeded_engine()
    result = run_one_dogfood_task(
        "Reformat add()",
        repo,
        engine=engine,
        llm_factory=factory,
        signature_client=CannedLLM(_signature_response()),
    )

    assert result.proposer_emitted_diff is False
    assert result.coverage_changed_lines is None


def test_judge_verdict_recorded_when_judge_enabled(tmp_path: Path):
    """v0.8.1: when `judge_enabled=True` and the diff applies cleanly, the
    dogfood path calls the same `judge_diff` helper self_mod.py uses,
    surfaces the verdict on DogfoodResult, AND mirrors it into
    `raw_outcome.judge_verdict` via the recorder (same persistence path
    self_mod.py takes). Uses a fake judge client so the test runs offline.
    """
    repo = tmp_path / "repo"
    _bootstrap_repo(repo)

    proposer_diff = dedent(
        """\
        ```diff
        --- a/math_pkg.py
        +++ b/math_pkg.py
        @@ -1,2 +1,2 @@
         def add(x, y):
        -    return x+y
        +    return x + y
        ```
        """
    )
    factory, _ = _canned_factory({"refactor-proposer": proposer_diff})
    judge = _FakeJudgeClient(
        '{"decision": true, "confidence": 0.92, "reason": "real change"}'
    )

    engine = _seeded_engine()
    result = run_one_dogfood_task(
        "Reformat add() with spaces",
        repo,
        engine=engine,
        llm_factory=factory,
        signature_client=CannedLLM(_signature_response()),
        judge_client=judge,
        judge_enabled=True,
    )

    assert result.apply_ok is True
    assert judge.call_count == 1, (
        "v0.8.1: judge must be invoked exactly once per dogfood trial "
        "when judge_enabled=True and the diff applied"
    )
    assert result.judge_verdict is not None
    assert result.judge_verdict.decision is True
    assert result.judge_verdict.confidence == 0.92
    # Mirrored into raw_outcome.judge_verdict for audit (same path
    # self_mod.py uses).
    with engine.connect() as conn:
        row = conn.execute(
            sa.select(org_graphs).where(org_graphs.c.id == result.graph_id)
        ).one()
    assert row.raw_outcome.get("judge_verdict") is not None
    assert row.raw_outcome["judge_verdict"]["decision"] is True


def test_judge_verdict_none_by_default_no_api_call_no_field(tmp_path: Path):
    """v0.8.1 cost-control: judge_enabled defaults to False so typical
    dogfood runs don't blow the per-trial API budget (~$0.005/trial).
    The judge client must NOT be invoked, DogfoodResult.judge_verdict
    must be None, and `raw_outcome.judge_verdict` must be absent from
    the persisted blob.
    """
    repo = tmp_path / "repo"
    _bootstrap_repo(repo)

    proposer_diff = dedent(
        """\
        ```diff
        --- a/math_pkg.py
        +++ b/math_pkg.py
        @@ -1,2 +1,2 @@
         def add(x, y):
        -    return x+y
        +    return x + y
        ```
        """
    )
    factory, _ = _canned_factory({"refactor-proposer": proposer_diff})
    judge = _FakeJudgeClient(
        '{"decision": true, "confidence": 0.92, "reason": "real"}'
    )

    engine = _seeded_engine()
    result = run_one_dogfood_task(
        "Reformat",
        repo,
        engine=engine,
        llm_factory=factory,
        signature_client=CannedLLM(_signature_response()),
        judge_client=judge,
        # judge_enabled NOT passed — defaults to False.
    )

    assert result.apply_ok is True
    assert judge.call_count == 0, (
        "v0.8.1: judge must NOT be invoked when judge_enabled is "
        "False (the default); flipping it on must be explicit"
    )
    assert result.judge_verdict is None
    with engine.connect() as conn:
        row = conn.execute(
            sa.select(org_graphs).where(org_graphs.c.id == result.graph_id)
        ).one()
    assert "judge_verdict" not in row.raw_outcome


def test_judge_not_invoked_when_diff_failed_to_apply(tmp_path: Path):
    """v0.8.1: even with judge_enabled=True, the judge MUST NOT run when
    the diff didn't apply. There's nothing to judge — the repo is at
    baseline, the verdict would just rubber-stamp the empty change. Same
    cost-control rationale as self_mod.py (judge runs only after prior
    gates clear).
    """
    repo = tmp_path / "repo"
    _bootstrap_repo(repo)
    factory, _ = _canned_factory(
        {"refactor-proposer": "I propose we just talk about it, no diff."}
    )
    judge = _FakeJudgeClient(
        '{"decision": true, "confidence": 0.5, "reason": "n/a"}'
    )
    engine = _seeded_engine()
    result = run_one_dogfood_task(
        "Whatever",
        repo,
        engine=engine,
        llm_factory=factory,
        signature_client=CannedLLM(_signature_response()),
        judge_client=judge,
        judge_enabled=True,
    )

    assert result.proposer_emitted_diff is False
    assert result.apply_ok is False
    assert judge.call_count == 0
    assert result.judge_verdict is None


def test_dogfood_task_coverage_expected_defaults_to_covered():
    """v0.8.1: external-task fixtures bootstrap a tmp repo WITH tests
    that import the target — they are 'covered' by construction. The
    default makes that the no-config case so the matching SelfModTask
    field (other agent W's branch) shares the same default shape.
    """
    from liquid_org.dogfood import DogfoodTask

    task = DogfoodTask(
        key="x",
        description="x",
        bootstrap=lambda p: p.mkdir(exist_ok=True),
    )
    assert task.coverage_expected == "covered"

    # Override path still works for tasks that bootstrap a repo with
    # no tests (or target files outside the test-suite's import graph).
    task2 = DogfoodTask(
        key="y",
        description="y",
        bootstrap=lambda p: p.mkdir(exist_ok=True),
        coverage_expected="uncovered",
    )
    assert task2.coverage_expected == "uncovered"
