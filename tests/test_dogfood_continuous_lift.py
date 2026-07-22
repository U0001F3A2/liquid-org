"""CEILING-ESCAPE: the continuous (fine-grained) retrieval-lift axis.

CONTEXT. An overnight dogfood reported retrieval lift = +0.000 on every
task. Root cause: the report only showed the BINARY v0.1 composite, which
is at the 1.00 ceiling on the easy task set — retrieval ON and OFF both
score 1.00, so per-task ON−OFF lift is +0.000 and the run can't tell
whether retrieval helps.

The fix surfaces the RAW continuous axes the grader already computes
(`composite_fine_grained`, `pytest_fraction` from
`grader_result_to_axes(..., task_class="code_refactor")`) onto the
DogfoodResult / TrialRecord, adds a `fine` table column, and adds a NEW
report section that computes ON−OFF on `composite_fine_grained`. That
metric can show sub-binary differences while the binary composite is
pinned at the ceiling.

These continuous axes are DIAGNOSTIC ONLY — they are NOT z-scored, they
NEVER feed selection/Thompson, and they NEVER alter the frozen v0.1
`composite` (the pre-registered selection metric). These tests pin:
  (a) the per-row table grew a `fine` column;
  (b) the fine-grained lift section computes ON−OFF correctly and is
      NON-ZERO when ON/OFF fine-grained means differ — WHILE the binary
      composite lift is exactly 0 (the ceiling-escape demonstration);
  (c) the frozen binary composite / selection metric is untouched;
  (d) [throughput] a crashed cell's TrialRecord carries the REAL
      exception text (not a flattened "other"), and K consecutive cell
      errors trigger a rate-aware backoff sleep with growing delays.

Offline + deterministic: fake LLMs emit canned diffs; the sleep is
injected so the backoff test is instant. No live model calls.
"""

from __future__ import annotations

import importlib
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from textwrap import dedent

from liquid_org.dogfood import (
    DogfoodResult,
    TrialRecord,
    cell_summary,
    run_multi_trial,
    run_one_dogfood_task,
    trial_records_to_table,
)
from liquid_org.store.db import create_all, make_engine
from liquid_org.talents.seeds import seed_talents_into

_TRUE_REPO_ROOT = Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------------------
# Fixtures (mirror tests/test_dogfood.py).
# ---------------------------------------------------------------------------


@dataclass
class CannedLLM:
    canned: str
    prompts: list[str] = field(default_factory=list)

    def __call__(self, prompt: str, *, max_tokens: int = 2048, **kwargs) -> str:
        self.prompts.append(prompt)
        return self.canned


def _seeded_engine():
    engine = make_engine("sqlite:///:memory:")
    create_all(engine)
    seed_talents_into(engine)
    return engine


def _signature_response() -> str:
    import json

    return json.dumps(
        {
            "embedding": "Refactor a small module.",
            "tool_requirements": ["pytest", "ruff"],
            "decision_depth": "one-shot",
            "output_modality": "code-patch",
        }
    )


def _canned_factory(per_role: dict[str, str]):
    registry: dict[str, CannedLLM] = {}

    def factory(talent):
        role = talent["id"].removeprefix("t-")
        rec = CannedLLM(canned=per_role.get(role, f"output:{role}"))
        registry[talent["id"]] = rec
        return rec

    return factory, registry


def _git_init(repo: Path) -> None:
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


def _bootstrap_partial_pass_repo(repo: Path) -> None:
    """Two functions, two tests, BOTH failing at the start (RED).

    `inc` returns the wrong value; `dec` returns the wrong value. The
    proposer's canned diff below fixes ONLY `inc`, so after apply exactly
    1 of 2 tests passes → pytest_fraction == 0.5, pytest_ok == False, and
    composite_fine_grained lands strictly inside (0, 1).
    """
    repo.mkdir(parents=True, exist_ok=True)
    (repo / "ops.py").write_text(
        "def inc(x):\n"
        "    return x  # BUG: should be x + 1\n"
        "\n"
        "def dec(x):\n"
        "    return x  # BUG: should be x - 1\n"
    )
    (repo / "test_ops.py").write_text(
        "from ops import inc, dec\n"
        "\n"
        "def test_inc():\n"
        "    assert inc(1) == 2\n"
        "\n"
        "def test_dec():\n"
        "    assert dec(1) == 0\n"
    )
    _git_init(repo)


def _import_script_module(dotted: str):
    if str(_TRUE_REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(_TRUE_REPO_ROOT))
    return importlib.import_module(dotted)


def _trial(
    *,
    mode: str,
    trial_index: int,
    raw_composite: float,
    composite_fine_grained: float | None,
    task_key: str = "partial",
    error_class: str | None = None,
    error_detail: str | None = None,
) -> TrialRecord:
    return TrialRecord(
        task_key=task_key,
        mode=mode,
        trial_index=trial_index,
        duration_s=0.1,
        graph_id="g",
        topology_used="star",
        apply_ok=True,
        proposer_emitted_diff=True,
        raw_composite=raw_composite,
        normalized_composite=0.0,
        parent_graph_id=None,
        apply_message="",
        error_class=error_class,
        composite_fine_grained=composite_fine_grained,
        error_detail=error_detail,
    )


# ---------------------------------------------------------------------------
# (real code path) DogfoodResult carries the raw continuous axes.
# ---------------------------------------------------------------------------


def test_partial_pass_populates_fine_grained_axis_in_open_interval(tmp_path: Path):
    """Grounding: drive the REAL run_one_dogfood_task on a partial-pass repo
    and assert composite_fine_grained is in (0, 1) and pytest_fraction is
    the partial-credit value — both RAW (not z-scored normalized), and the
    binary composite still reflects the failure."""
    repo = tmp_path / "repo"
    _bootstrap_partial_pass_repo(repo)

    # Fix ONLY `inc`; leave `dec` broken → 1/2 tests pass. The trailing
    # blank-line context (the bare " " line) is required for git apply to
    # anchor the hunk in the middle of the file.
    proposer_diff = (
        "```diff\n"
        "--- a/ops.py\n"
        "+++ b/ops.py\n"
        "@@ -1,3 +1,3 @@\n"
        " def inc(x):\n"
        "-    return x  # BUG: should be x + 1\n"
        "+    return x + 1\n"
        " \n"
        "```\n"
    )
    factory, _ = _canned_factory({"refactor-proposer": proposer_diff})
    engine = _seeded_engine()
    result = run_one_dogfood_task(
        "Fix inc() so it increments.",
        repo,
        engine=engine,
        llm_factory=factory,
        signature_client=CannedLLM(_signature_response()),
    )

    assert result.apply_ok is True, result.apply_message
    # Binary axis: pytest still fails (dec is broken) — the frozen signal.
    assert result.pytest_ok is False
    # Continuous axes are populated and carry PARTIAL credit.
    assert result.pytest_fraction == 0.5, (
        f"1 of 2 tests pass → pytest_fraction 0.5; got {result.pytest_fraction!r}"
    )
    assert result.composite_fine_grained is not None
    assert 0.0 < result.composite_fine_grained < 1.0, (
        "fine-grained composite must sit strictly inside (0,1) on a partial "
        f"pass; got {result.composite_fine_grained!r}"
    )
    # The fine-grained composite is the RAW axis, NOT the z-scored normalized
    # dict (which is all-zeros on a first run with no priors).
    assert all(v == 0.0 for v in result.normalized.values())


def test_full_pass_fine_grained_is_one(tmp_path: Path):
    """A clean refactor (both tests pass) → composite_fine_grained == 1.0,
    pytest_fraction == 1.0. This is the ceiling cell that, paired with a
    partial-pass cell, produces the binary-0 / fine-nonzero contrast."""
    repo = tmp_path / "repo"
    _bootstrap_partial_pass_repo(repo)

    # Fix BOTH functions → 2/2 tests pass.
    proposer_diff = dedent(
        """\
        ```diff
        --- a/ops.py
        +++ b/ops.py
        @@ -1,5 +1,5 @@
         def inc(x):
        -    return x  # BUG: should be x + 1
        +    return x + 1

         def dec(x):
        -    return x  # BUG: should be x - 1
        +    return x - 1
        ```
        """
    )
    factory, _ = _canned_factory({"refactor-proposer": proposer_diff})
    engine = _seeded_engine()
    result = run_one_dogfood_task(
        "Fix inc() and dec().",
        repo,
        engine=engine,
        llm_factory=factory,
        signature_client=CannedLLM(_signature_response()),
    )

    assert result.apply_ok is True, result.apply_message
    assert result.pytest_ok is True
    assert result.pytest_fraction == 1.0
    assert result.composite_fine_grained == 1.0


# ---------------------------------------------------------------------------
# (a) the table shows the `fine` column.
# ---------------------------------------------------------------------------


def test_table_includes_fine_column_and_value():
    """The per-row table grew a `fine` column (next to raw/norm). Pin its
    header presence and a rendered partial value."""
    rec = _trial(
        mode="on", trial_index=0, raw_composite=0.667, composite_fine_grained=0.867
    )
    table = trial_records_to_table([rec])
    header = table.split("\n")[0]
    assert "fine" in header, f"header missing 'fine' column: {header!r}"
    # The column sits between norm and parent.
    assert header.index("fine") > header.index("norm")
    assert header.index("fine") < header.index("parent")
    # The rendered partial value appears in the data row.
    assert "0.87" in table.split("\n")[-1]


def test_table_fine_column_renders_dash_when_no_signal():
    """A cell with no fine-grained signal (None) renders '-' in the fine
    column — never crashes, never prints a misleading 0.00."""
    rec = _trial(
        mode="on", trial_index=0, raw_composite=0.0, composite_fine_grained=None
    )
    table = trial_records_to_table([rec])
    assert "fine" in table.split("\n")[0]
    # Data row exists and rendered without raising.
    assert len(table.split("\n")) == 3


# ---------------------------------------------------------------------------
# (b)+(c) THE ceiling-escape: binary lift == 0 while fine-grained lift != 0,
# and the frozen binary composite / selection is untouched.
# ---------------------------------------------------------------------------


def _ceiling_records() -> list[TrialRecord]:
    """ON and OFF both pin the BINARY composite at 1.00 (ceiling) but differ
    on the continuous fine-grained axis: ON mean 0.90, OFF mean 0.70."""
    return [
        # ON: binary 1.0, fine 0.90 (mean of 0.90, 0.90)
        _trial(mode="on", trial_index=0, raw_composite=1.0, composite_fine_grained=0.90),
        _trial(mode="on", trial_index=1, raw_composite=1.0, composite_fine_grained=0.90),
        # OFF: binary 1.0, fine 0.70 (mean of 0.70, 0.70)
        _trial(mode="off", trial_index=0, raw_composite=1.0, composite_fine_grained=0.70),
        _trial(mode="off", trial_index=1, raw_composite=1.0, composite_fine_grained=0.70),
    ]


def test_cell_summary_exposes_fine_grained_mean():
    """cell_summary surfaces mean_fine_grained per (task, mode) so the
    fine-grained lift report can read it — averaged only over cells that
    carry signal."""
    summary = cell_summary(_ceiling_records())["partial"]
    assert summary["on"]["mean_fine_grained"] == 0.9
    assert summary["off"]["mean_fine_grained"] == 0.7
    # And the binary mean is at the ceiling for BOTH.
    assert summary["on"]["mean_raw_composite"] == 1.0
    assert summary["off"]["mean_raw_composite"] == 1.0


def test_binary_lift_is_zero_while_fine_grained_lift_is_nonzero():
    """THE ceiling-escape demonstration. With ON/OFF both at the binary
    1.00 ceiling, the binary retrieval lift is EXACTLY 0.000 — yet the
    fine-grained ON−OFF lift is a clean +0.200, surfacing the sub-binary
    difference that the frozen composite cannot see."""
    summary = cell_summary(_ceiling_records())["partial"]

    # Binary lift (the metric the overnight run showed) is exactly zero.
    binary_lift = (
        summary["on"]["mean_raw_composite"] - summary["off"]["mean_raw_composite"]
    )
    assert binary_lift == 0.0, f"expected binary lift 0; got {binary_lift}"

    # Fine-grained lift (the new metric) is NON-ZERO and signed correctly.
    fine_lift = (
        summary["on"]["mean_fine_grained"] - summary["off"]["mean_fine_grained"]
    )
    assert abs(fine_lift - 0.2) < 1e-9, f"expected fine lift +0.200; got {fine_lift}"
    assert fine_lift > 0.0


def test_frozen_binary_composite_untouched_by_fine_grained_fields():
    """(c) Surfacing the continuous axes must not perturb the frozen v0.1
    selection metric. The binary raw_composite on each record is unchanged
    by the presence of composite_fine_grained, and cell_summary's binary
    mean/stddev are computed purely from raw_composite."""
    recs = _ceiling_records()
    # Each record's binary composite is exactly what we set — the
    # fine-grained field is a separate column, never folded in.
    assert all(r.raw_composite == 1.0 for r in recs)
    summary = cell_summary(recs)["partial"]
    # Binary stats derive ONLY from raw_composite (all 1.0 → mean 1.0, sd 0).
    assert summary["on"]["mean_raw_composite"] == 1.0
    assert summary["on"]["stddev_raw_composite"] == 0.0
    assert summary["off"]["mean_raw_composite"] == 1.0
    # trials_raw is the binary series, untouched by fine-grained values.
    assert summary["on"]["trials_raw"] == [1.0, 1.0]


def test_report_prints_fine_grained_lift_section(monkeypatch, capsys):
    """End-to-end of the report: main() prints the NEW fine-grained lift
    section AND the binary section, with the binary lift at +0.000 and the
    fine-grained lift at +0.200 for the ceiling cell. Real cell_summary and
    real trial_records_to_table run; only run_multi_trial is faked to return
    the crafted records (no live model)."""
    module = _import_script_module("scripts.tools.run_multi_trial")

    monkeypatch.setattr(module, "make_engine", lambda *_a, **_kw: object())
    monkeypatch.setattr(module, "create_all", lambda *_a, **_kw: None)
    monkeypatch.setattr(module, "seed_talents_into", lambda *_a, **_kw: 0)
    monkeypatch.setattr(
        module, "run_multi_trial", lambda *_a, **_kw: _ceiling_records()
    )
    monkeypatch.setattr(
        sys,
        "argv",
        ["run_multi_trial", "1", "--warmup-corpus-id", "warm-test"],
    )

    module.main()
    out = capsys.readouterr().out

    assert "=== retrieval lift (ON − OFF mean composite) ===" in out
    assert (
        "=== retrieval lift (fine-grained, ON − OFF mean composite_fine_grained) ==="
        in out
    )
    # The fine-grained section reports the +0.200 lift; the binary section
    # reports +0.000 for the same task.
    assert "+0.200" in out, out
    assert "+0.000" in out, out
    # The table header carries the fine column too.
    assert "fine" in out


# ---------------------------------------------------------------------------
# (d) THROUGHPUT: honest error capture + rate-aware backoff.
# ---------------------------------------------------------------------------


def _patch_signature_and_matcher_fakes():
    """Install canned signature + matcher fakes (mirrors test_dogfood.py).
    The signature/matcher clients are built inside the orchestrator and not
    threaded through run_multi_trial; patch the module-level callables so
    these tests focus on the proposer/trial-loop path."""
    from liquid_org.composition.matcher import match_signature as real_match
    from liquid_org.composition.signature import extract_signature as real_extract

    sig_response = _signature_response()

    def fake_extract(task_description, *, client=None, cache=None):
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


def test_trial_record_carries_real_exception_text_not_other(tmp_path: Path):
    """The trial loop used to flatten every crash to error_class='other'. It
    now ALSO records the REAL exception (type + message) on
    TrialRecord.error_detail, so the table shows the actual failure (here a
    RuntimeError with a distinctive message) instead of an opaque 'other'."""

    def runtime_error_factory(talent):
        def caller(prompt, *, max_tokens=2048, **kwargs):
            raise RuntimeError("Overloaded: 429 simulated rate limit")

        return caller

    undo = _patch_signature_and_matcher_fakes()
    try:
        engine = _seeded_engine()
        from liquid_org.dogfood import DogfoodTask

        task = DogfoodTask(
            key="x", description="x", bootstrap=_bootstrap_partial_pass_repo
        )
        records = run_multi_trial(
            [task],
            engine=engine,
            repos_dir=tmp_path / "trials",
            trials_per_cell=1,
            llm_factory=runtime_error_factory,
            # Large breaker so the run completes both cells without aborting.
            max_consecutive_infra_errors=99,
            # Backoff disabled (threshold above cell count) for this test.
            backoff_after=99,
            require_historical_candidates=False,
        )
    finally:
        undo()

    assert records, "expected at least one crashed trial record"
    for r in records:
        # The bucketed tag is still the generic 'other' (RuntimeError is not
        # an anthropic infra class) ...
        assert r.error_class == "other"
        # ... but the REAL exception text is now captured, truncated, on the
        # record — no longer lost behind the bucket.
        assert r.error_detail is not None
        assert r.error_detail.startswith("RuntimeError: ")
        assert "429 simulated rate limit" in r.error_detail


def test_k_consecutive_errors_trigger_backoff_with_growing_delays(tmp_path: Path):
    """After K consecutive cell errors the loop sleeps a capped exponential
    backoff BEFORE the next cell; the sleep is injected so the test is
    instant. Assert the delays grow (5, 10, 20, ...) and never exceed the
    cap, and that no sleep fires before the threshold."""

    def always_runtime_error_factory(talent):
        def caller(prompt, *, max_tokens=2048, **kwargs):
            raise RuntimeError("persistent failure")

        return caller

    sleeps: list[float] = []

    undo = _patch_signature_and_matcher_fakes()
    try:
        engine = _seeded_engine()
        from liquid_org.dogfood import DogfoodTask

        task = DogfoodTask(
            key="x", description="x", bootstrap=_bootstrap_partial_pass_repo
        )
        # 1 task * 2 modes * 4 trials = 8 cells, all crash with RuntimeError
        # ('other' → does NOT trip the infra breaker, so the run runs to the
        # end and we observe the full backoff schedule).
        run_multi_trial(
            [task],
            engine=engine,
            repos_dir=tmp_path / "trials",
            trials_per_cell=4,
            llm_factory=always_runtime_error_factory,
            max_consecutive_infra_errors=99,
            backoff_after=3,
            backoff_base_s=5.0,
            backoff_cap_s=60.0,
            sleep=sleeps.append,
            require_historical_candidates=False,
        )
    finally:
        undo()

    # 8 consecutive errors; backoff fires on errors #3..#8 → 6 sleeps.
    assert len(sleeps) == 6, f"expected 6 backoff sleeps, got {sleeps!r}"
    # Delays: 5, 10, 20, 40, 60 (capped), 60 (capped).
    assert sleeps == [5.0, 10.0, 20.0, 40.0, 60.0, 60.0], sleeps
    # Strictly growing until the cap, then pinned at the cap (never over).
    assert all(d <= 60.0 for d in sleeps)
    assert sleeps[0] < sleeps[1] < sleeps[2]


def test_backoff_resets_on_success(tmp_path: Path):
    """The consecutive-error counter resets on the first success, so a
    single early failure does not push later cells into backoff."""

    call = {"n": 0}

    def fail_once_then_succeed_factory(talent):
        def caller(prompt, *, max_tokens=2048, **kwargs):
            # Only the test-runner / proposer path matters; fail on the very
            # first proposer call, succeed (emit no diff, no crash) after.
            call["n"] += 1
            if call["n"] <= 2:
                raise RuntimeError("transient")
            return "no diff text"

        return caller

    sleeps: list[float] = []

    undo = _patch_signature_and_matcher_fakes()
    try:
        engine = _seeded_engine()
        from liquid_org.dogfood import DogfoodTask

        task = DogfoodTask(
            key="x", description="x", bootstrap=_bootstrap_partial_pass_repo
        )
        run_multi_trial(
            [task],
            engine=engine,
            repos_dir=tmp_path / "trials",
            trials_per_cell=2,
            llm_factory=fail_once_then_succeed_factory,
            max_consecutive_infra_errors=99,
            backoff_after=3,
            sleep=sleeps.append,
            require_historical_candidates=False,
        )
    finally:
        undo()

    # At most 2 consecutive failures before a success resets the counter,
    # so the backoff (threshold 3) never fires.
    assert sleeps == [], f"backoff should not fire below threshold; got {sleeps!r}"


def test_dogfood_result_has_default_none_fine_grained_fields():
    """The new DogfoodResult fields default to None so callers constructing a
    bare result (e.g. crash paths) don't need to supply them."""
    r = DogfoodResult(
        graph_id="g",
        signature={},
        proposer_emitted_diff=False,
        apply_ok=False,
        apply_message="",
        ruff_ok=False,
        pytest_ok=False,
        ast_validation={},
        normalized={},
    )
    assert r.composite_fine_grained is None
    assert r.pytest_fraction is None
