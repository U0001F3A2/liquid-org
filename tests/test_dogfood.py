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
from liquid_org.talents.seeds import seed_talents_into


@dataclass
class CannedLLM:
    canned: str
    prompts: list[str] = field(default_factory=list)

    def __call__(self, prompt: str, *, max_tokens: int = 2048) -> str:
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
    # The OFF arm assigns any active talent to the proposer slot, so make every
    # fake talent emit the same valid diff. This keeps the test focused on
    # harness scheduling rather than on persona quality.
    factory, _ = _canned_factory(
        {
            "code-reader": proposer_diff,
            "refactor-proposer": proposer_diff,
            "test-runner": proposer_diff,
            "lint-auditor": proposer_diff,
            "planner": proposer_diff,
            "diff-summarizer": proposer_diff,
            "regression-checker": proposer_diff,
        }
    )
    sig_response = _signature_response()  # one-shot -> LINEAR

    # Wrap factory to also handle signature + matcher (signature_client/matcher_client
    # aren't pluggable through run_multi_trial yet, so we monkey-patch).
    from liquid_org.composition.matcher import match_signature as real_match
    from liquid_org.composition.signature import (
        extract_signature as real_extract,
    )

    def fake_extract(task_description, *, client=None):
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
    assert all(r.master_seed == 0 for r in records)
    assert len({r.trial_seed for r in records}) == 4

    summary = cell_summary(records)
    assert "spaces" in summary
    assert set(summary["spaces"].keys()) == {"on", "off"}
    for mode in ("on", "off"):
        assert summary["spaces"][mode]["n"] == 2
        assert summary["spaces"][mode]["apply_rate"] == 1.0
        assert summary["spaces"][mode]["mean_raw_composite"] == 1.0


def test_trial_plan_is_seeded_and_keeps_treatment_pairs_adjacent():
    from liquid_org.dogfood import DogfoodTask, build_trial_plan

    task_a = DogfoodTask("a", "a", lambda _: None)
    task_b = DogfoodTask("b", "b", lambda _: None)
    first = build_trial_plan([task_a, task_b], trials_per_cell=2, master_seed=19)
    second = build_trial_plan([task_a, task_b], trials_per_cell=2, master_seed=19)

    assert first == second
    assert len({cell.trial_seed for cell in first}) == len(first)
    for index in range(0, len(first), 2):
        left, right = first[index : index + 2]
        assert (left.task.key, left.trial_index) == (right.task.key, right.trial_index)
        assert {left.mode, right.mode} == {"on", "off"}


def test_multi_trial_requires_a_frozen_historical_corpus(tmp_path: Path):
    from liquid_org.dogfood import DogfoodTask, run_multi_trial
    import pytest

    task = DogfoodTask("empty", "x", lambda path: path.mkdir())
    with pytest.raises(ValueError, match="historical candidate corpus"):
        run_multi_trial(
            [task],
            engine=_seeded_engine(),
            repos_dir=tmp_path / "trials",
            trials_per_cell=1,
        )


def test_multi_trial_rejects_ungraded_graphs_as_retrieval_corpus(tmp_path: Path):
    from liquid_org.dogfood import DogfoodTask, run_multi_trial
    import pytest

    engine = _seeded_engine()
    with engine.begin() as conn:
        conn.execute(
            org_graphs.insert().values(
                id="g-ungraded",
                task_signature_v2={
                    "embedding": "warm-up",
                    "tool_requirements": [],
                    "decision_depth": "one-shot",
                    "output_modality": "code-patch",
                },
                runtime_config={"runtime": "langgraph", "topology": "linear"},
            )
        )
        conn.execute(
            org_graphs.insert().values(
                id="g-prior-experiment",
                task_signature_v2={
                    "embedding": "prior trial",
                    "tool_requirements": [],
                    "decision_depth": "one-shot",
                    "output_modality": "code-patch",
                },
                runtime_config={
                    "runtime": "langgraph",
                    "topology": "linear",
                    "composition": {"trial": {"master_seed": 7}},
                },
                outcome_metrics_normalized={"composite": 1.0},
            )
        )
        conn.execute(
            org_graphs.insert().values(
                id="g-malformed-score",
                task_signature_v2={
                    "embedding": "bad score",
                    "tool_requirements": [],
                    "decision_depth": "one-shot",
                    "output_modality": "code-patch",
                },
                runtime_config={"runtime": "langgraph", "topology": "linear"},
                outcome_metrics_normalized={},
            )
        )

    task = DogfoodTask("ungraded", "x", lambda path: path.mkdir())
    with pytest.raises(ValueError, match="historical candidate corpus"):
        run_multi_trial(
            [task],
            engine=engine,
            repos_dir=tmp_path / "trials",
            trials_per_cell=1,
        )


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
            [task], engine=engine, repos_dir=repos_dir, trials_per_cell=1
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
