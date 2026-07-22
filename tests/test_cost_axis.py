"""COST-AXIS (2026-06-12 improvement sweep): per-run LLM spend capture.

CONTEXT. Multi-agent systems burn ~15x chat tokens (Anthropic's own
multi-agent research-system write-up) and the SCALE result
(arXiv:2601.11147) shows that on uniform task sets, retrieval/automated
composition's real measurable win is COST at equal quality — e.g.
retrieval-ON finding the same LINEAR org without paying composition LLM
calls. liquid-org tracked spend only as a process-global budget cap
(runtime/safety.py); no per-run attribution existed, so the dogfood
harness could never show a cost win.

The fix: snapshot the global UsageTracker around compose_and_run in
run_one_dogfood_task, surface the delta on DogfoodResult/TrialRecord,
persist it into raw_outcome via the v0.9 M5-A extra_metadata seam
(NOT as a z-scored axis), aggregate per-cell means in cell_summary,
and print an ON−OFF cost block in the run_multi_trial report.

These tests pin:
  (a) UsageTracker.totals() snapshot semantics;
  (b) run_one_dogfood_task attributes ONLY in-run spend (pre-existing
      tracker totals are excluded) and both live transports' recording
      path (record_usage) is what feeds it;
  (c) the spend lands in raw_outcome["llm_usage"] metadata and NEVER
      in the z-scored axes dict — the frozen AXES tuple is untouched;
  (d) cell_summary exposes per-cell mean tokens/usd with None-safe
      aggregation;
  (e) the run_multi_trial report prints the ON−OFF cost section.

Offline + deterministic: fake LLMs emit canned diffs and explicitly
call record_usage to simulate the live transports. No live calls.
"""

from __future__ import annotations

import importlib
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

import sqlalchemy as sa

from liquid_org.dogfood import (
    TrialRecord,
    cell_summary,
    run_one_dogfood_task,
)
from liquid_org.feedback.recorder.axes import AXES
from liquid_org.orgs.schema import org_graphs
from liquid_org.runtime import safety
from liquid_org.runtime.safety import UsageTracker
from liquid_org.store.db import create_all, make_engine
from liquid_org.talents.seeds import seed_talents_into

_TRUE_REPO_ROOT = Path(__file__).resolve().parent.parent

# Haiku pricing from safety._PRICING_USD_PER_M — the test asserts the
# usd delta matches what record_usage computes for this model, NOT a
# hard-coded dollar figure (price refreshes must not break the suite).
_MODEL = "claude-haiku-4-5"


@dataclass
class CannedLLM:
    canned: str
    prompts: list[str] = field(default_factory=list)

    def __call__(self, prompt: str, *, max_tokens: int = 2048, **kwargs) -> str:
        self.prompts.append(prompt)
        return self.canned


@dataclass
class UsageRecordingLLM(CannedLLM):
    """CannedLLM that feeds the usage tracker like the live transports
    (AnthropicCaller / AgentSdkCaller both call record_usage after
    each completed call)."""

    input_tokens: int = 100
    output_tokens: int = 50

    def __call__(self, prompt: str, *, max_tokens: int = 2048, **kwargs) -> str:
        safety.record_usage(_MODEL, self.input_tokens, self.output_tokens)
        return super().__call__(prompt, max_tokens=max_tokens, **kwargs)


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


def _git_init(repo: Path) -> None:
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    subprocess.run(["git", "add", "-A"], cwd=repo, check=True)
    subprocess.run(
        ["git", "-c", "user.email=t@t", "-c", "user.name=t",
         "commit", "-q", "-m", "init"],
        cwd=repo,
        check=True,
    )


def _bootstrap_repo(repo: Path) -> None:
    repo.mkdir(parents=True, exist_ok=True)
    (repo / "ops.py").write_text(
        "def inc(x):\n    return x  # BUG: should be x + 1\n"
    )
    (repo / "test_ops.py").write_text(
        "from ops import inc\n\ndef test_inc():\n    assert inc(1) == 2\n"
    )
    _git_init(repo)


_PROPOSER_DIFF = (
    "```diff\n"
    "--- a/ops.py\n"
    "+++ b/ops.py\n"
    "@@ -1,2 +1,2 @@\n"
    " def inc(x):\n"
    "-    return x  # BUG: should be x + 1\n"
    "+    return x + 1\n"
    "```\n"
)


def _recording_factory():
    def factory(talent):
        role = talent["id"].removeprefix("t-")
        canned = _PROPOSER_DIFF if role == "refactor-proposer" else f"output:{role}"
        return UsageRecordingLLM(canned=canned)

    return factory


def _run_with_fresh_tracker(monkeypatch, tmp_path: Path):
    """Drive the REAL run_one_dogfood_task against a fresh tracker that
    already carries pre-existing spend, so the delta semantics are
    observable. Returns (result, tracker, engine)."""
    tracker = UsageTracker()
    monkeypatch.setattr(safety, "_GLOBAL_TRACKER", tracker)
    # Pre-existing spend from "earlier in the process" — a correct
    # delta must exclude every one of these tokens.
    safety.record_usage(_MODEL, 7777, 3333)

    repo = tmp_path / "repo"
    _bootstrap_repo(repo)
    engine = _seeded_engine()
    result = run_one_dogfood_task(
        "Fix inc() so it increments.",
        repo,
        engine=engine,
        llm_factory=_recording_factory(),
        signature_client=CannedLLM(_signature_response()),
    )
    return result, tracker, engine


# ---------------------------------------------------------------------------
# (a) UsageTracker.totals()
# ---------------------------------------------------------------------------


def test_usage_tracker_totals_snapshot():
    tracker = UsageTracker()
    assert tracker.totals() == (0, 0, 0.0)
    tracker.record_usage(_MODEL, 1000, 500)
    in_tok, out_tok, usd = tracker.totals()
    assert (in_tok, out_tok) == (1000, 500)
    assert usd > 0.0
    tracker.reset()
    assert tracker.totals() == (0, 0, 0.0)


# ---------------------------------------------------------------------------
# (b) real code path: in-run delta only, fed by record_usage
# ---------------------------------------------------------------------------


def test_run_one_dogfood_task_captures_in_run_usage_only(monkeypatch, tmp_path):
    result, tracker, _engine = _run_with_fresh_tracker(monkeypatch, tmp_path)

    assert result.apply_ok is True, result.apply_message
    # Every in-run call recorded 100/50; the totals are call-count
    # multiples — pre-existing 7777/3333 must be fully excluded.
    assert result.llm_input_tokens is not None
    assert result.llm_input_tokens > 0
    assert result.llm_input_tokens % 100 == 0, (
        f"delta {result.llm_input_tokens} includes pre-existing spend"
    )
    assert result.llm_output_tokens == result.llm_input_tokens // 2
    # USD delta matches what record_usage computed for the same calls:
    # total tracker dollars minus the pre-existing 7777/3333 spend.
    pre_only = UsageTracker()
    pre_only.record_usage(_MODEL, 7777, 3333)
    expected_usd = tracker.totals()[2] - pre_only.totals()[2]
    assert result.llm_usd is not None
    assert abs(result.llm_usd - expected_usd) < 1e-6


# ---------------------------------------------------------------------------
# (c) persistence: metadata, never a z-scored axis
# ---------------------------------------------------------------------------


def test_llm_usage_persisted_as_metadata_not_axis(monkeypatch, tmp_path):
    result, _tracker, engine = _run_with_fresh_tracker(monkeypatch, tmp_path)

    with engine.connect() as conn:
        row = conn.execute(
            sa.select(org_graphs.c.raw_outcome).where(
                org_graphs.c.id == result.graph_id
            )
        ).one()
    blob = row.raw_outcome or {}

    usage = blob.get("llm_usage")
    assert usage is not None, f"raw_outcome missing llm_usage: {blob.keys()}"
    assert usage["input_tokens"] == result.llm_input_tokens
    assert usage["output_tokens"] == result.llm_output_tokens
    assert usage["usd"] == result.llm_usd

    # Frozen-axes guard: spend is metadata, NEVER a z-scored axis.
    assert not any(
        "llm" in axis or "token" in axis or "usd" in axis for axis in AXES
    )
    assert not any(
        "llm" in k or "usd" in k for k in (blob.get("axes") or {})
    )
    assert not any("llm" in k or "usd" in k for k in result.normalized)


# ---------------------------------------------------------------------------
# (d) cell_summary aggregation
# ---------------------------------------------------------------------------


def _trial(
    *,
    mode: str,
    trial_index: int,
    llm_total_tokens: int | None,
    llm_usd: float | None,
) -> TrialRecord:
    return TrialRecord(
        task_key="t",
        mode=mode,
        trial_index=trial_index,
        duration_s=0.1,
        graph_id="g",
        topology_used="linear",
        apply_ok=True,
        proposer_emitted_diff=True,
        raw_composite=1.0,
        normalized_composite=0.0,
        parent_graph_id=None,
        apply_message="",
        llm_total_tokens=llm_total_tokens,
        llm_usd=llm_usd,
    )


def test_cell_summary_exposes_mean_tokens_and_usd():
    records = [
        _trial(mode="on", trial_index=0, llm_total_tokens=100, llm_usd=0.001),
        _trial(mode="on", trial_index=1, llm_total_tokens=200, llm_usd=0.003),
        # crashed-before-compose cell: None must not poison the mean
        _trial(mode="on", trial_index=2, llm_total_tokens=None, llm_usd=None),
        _trial(mode="off", trial_index=0, llm_total_tokens=None, llm_usd=None),
    ]
    summary = cell_summary(records)
    on = summary["t"]["on"]
    assert on["mean_llm_total_tokens"] == 150.0
    assert on["mean_llm_usd"] == 0.002
    # all-None cell → no signal, not 0.0
    off = summary["t"]["off"]
    assert off["mean_llm_total_tokens"] is None
    assert off["mean_llm_usd"] is None


# ---------------------------------------------------------------------------
# (e) report section
# ---------------------------------------------------------------------------


def _import_script_module(dotted: str):
    if str(_TRUE_REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(_TRUE_REPO_ROOT))
    return importlib.import_module(dotted)


def test_report_prints_cost_section(monkeypatch, capsys):
    module = _import_script_module("scripts.tools.run_multi_trial")

    def _cell(comp: float, tokens: float | None) -> dict:
        return {
            "mean_raw_composite": comp,
            "stddev_raw_composite": 0.0,
            "apply_rate": "1/1",
            "mean_fine_grained": comp,
            "mean_llm_total_tokens": tokens,
            "mean_llm_usd": None,
        }

    fake_summary = {
        # retrieval-ON cheaper at equal quality — the SCALE-shaped win
        "task-a": {"on": _cell(1.0, 800.0), "off": _cell(1.0, 1200.0)},
        "task-b": {"on": _cell(0.9, None), "off": _cell(0.8, 900.0)},
    }

    monkeypatch.setattr(module, "run_multi_trial", lambda *_a, **_kw: [])
    monkeypatch.setattr(module, "make_engine", lambda *_a, **_kw: object())
    monkeypatch.setattr(module, "create_all", lambda *_a, **_kw: None)
    monkeypatch.setattr(module, "seed_talents_into", lambda *_a, **_kw: 0)
    monkeypatch.setattr(module, "cell_summary", lambda _r: fake_summary)
    monkeypatch.setattr(module, "trial_records_to_table", lambda _r: "")

    monkeypatch.setattr(
        sys,
        "argv",
        ["run_multi_trial", "1", "--warmup-corpus-id", "warm-test"],
    )

    module.main()
    out = capsys.readouterr().out

    assert "=== cost (ON − OFF mean LLM tokens per trial) ===" in out
    assert "↓      -400 tok  (ON 800 vs OFF 1200)" in out
    # one side missing → explicit no-signal, never a fake 0 delta
    assert "task-b" in out
    assert "(no signal)" in out
