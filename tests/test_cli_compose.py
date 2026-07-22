"""Tests for the unified `liquid-org` CLI (`liquid_org.cli.compose`).

The umbrella command consolidates the three bundled compose-org scripts. These
tests pin the contract the productization must hold:

  - `liquid-org plan` makes ZERO model calls (both LLM touchpoints raise) and
    emits a valid, parseable OrgPlan JSON; it persists an UNGRADED graph.
  - `liquid-org record <id> --ruff-ok --pytest-ok` grades a seeded graph; the
    usage guard fires (exit 2) when neither the axes nor --no-op are given.
  - `liquid-org compose --transport api` with no ANTHROPIC_API_KEY errors
    cleanly (exit 1, no spend). The agent-sdk transport's CLI wiring is pinned
    in test_agent_sdk_transport.py (it now builds real seams, not a stub).
  - the thin shims still work: plan_org.py's main path == `liquid-org plan`
    (monkeypatched, no model call).
  - the pyproject entry-point string `liquid_org.cli.compose:main` resolves.
"""

from __future__ import annotations

import importlib
import json

import pytest
import sqlalchemy as sa

import liquid_org.cli.compose as cli
import liquid_org.orchestrator as orch
from liquid_org.orchestrator import compose_plan
from liquid_org.orgs.schema import org_graphs
from liquid_org.store.db import create_all, make_engine
from liquid_org.talents.seeds import SEED_TALENTS, seed_talents_into


def _no_model(monkeypatch):
    """Make either LLM touchpoint raise if reached — proves model-free paths."""

    def _boom(*args, **kwargs):  # pragma: no cover - must never be reached
        raise AssertionError("a model/LLM call was made on a model-free path")

    monkeypatch.setattr(orch, "extract_signature", _boom)
    monkeypatch.setattr(orch, "match_signature", _boom)


# ---------------------------------------------------------------------------
# plan: no model call + valid OrgPlan JSON
# ---------------------------------------------------------------------------


def test_plan_makes_no_model_call_and_emits_valid_json(monkeypatch, tmp_path, capsys):
    _no_model(monkeypatch)
    db_url = f"sqlite:///{tmp_path / 'plan.db'}"

    rc = cli.main(
        ["plan", "Refactor the auth module for clarity", "--db", db_url,
         "--decision-depth", "one-shot"]
    )
    assert rc == 0

    out = capsys.readouterr().out
    plan = json.loads(out)
    assert plan["graph_id"].startswith("g-")
    assert plan["topology"] == "linear"  # one-shot -> LINEAR
    assert plan["reused_from"] is None
    assert plan["steps"]
    assert plan["edges"]
    assert plan["signature"] == {
        "decision_depth": "one-shot",
        "output_modality": "code-patch",
    }

    # The CLI persisted the graph UNGRADED into the temp DB.
    engine = make_engine(db_url)
    with engine.connect() as conn:
        row = conn.execute(
            sa.select(org_graphs).where(org_graphs.c.id == plan["graph_id"])
        ).one()
    assert row.raw_outcome is None


# ---------------------------------------------------------------------------
# record: grades a seeded graph; usage guard fires
# ---------------------------------------------------------------------------


def _seed_and_compose_graph(db_url: str) -> str:
    """Seed a DB and compose (model-free) one UNGRADED graph; return its id."""
    engine = make_engine(db_url)
    create_all(engine)
    assert seed_talents_into(engine) == len(SEED_TALENTS)
    plan = compose_plan(
        "Refactor a module",
        engine=engine,
        decision_depth="one-shot",
        output_modality="code-patch",
    )
    return plan["graph_id"]


def test_record_grades_a_seeded_graph(tmp_path, capsys):
    db_url = f"sqlite:///{tmp_path / 'rec.db'}"
    graph_id = _seed_and_compose_graph(db_url)

    rc = cli.main(["record", graph_id, "--db", db_url, "--ruff-ok", "--pytest-ok"])
    assert rc == 0
    out = capsys.readouterr().out
    assert graph_id in out
    assert "recorded outcome" in out

    # The graph now carries a normalized score (was UNGRADED before).
    engine = make_engine(db_url)
    with engine.connect() as conn:
        row = conn.execute(
            sa.select(org_graphs).where(org_graphs.c.id == graph_id)
        ).one()
    assert row.raw_outcome is not None
    assert row.outcome_metrics_normalized is not None


def test_record_usage_guard_fires_without_axes(tmp_path):
    db_url = f"sqlite:///{tmp_path / 'rec.db'}"
    graph_id = _seed_and_compose_graph(db_url)

    # No --ruff-ok / --pytest-ok and no --no-op → parser.error → SystemExit(2).
    with pytest.raises(SystemExit) as exc:
        cli.main(["record", graph_id, "--db", db_url])
    assert exc.value.code == 2


def test_record_no_op_satisfies_the_guard(tmp_path, capsys):
    db_url = f"sqlite:///{tmp_path / 'rec.db'}"
    graph_id = _seed_and_compose_graph(db_url)

    rc = cli.main(["record", graph_id, "--db", db_url, "--no-op"])
    assert rc == 0
    assert "change_applied: False" in capsys.readouterr().out


# ---------------------------------------------------------------------------
# compose: clean errors without spend
# ---------------------------------------------------------------------------


def test_compose_transport_api_without_key_errors_cleanly(monkeypatch, tmp_path, capsys):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    # compose_and_run must NEVER be reached — no spend on the missing-key path.
    monkeypatch.setattr(
        cli, "compose_and_run",
        lambda *a, **k: (_ for _ in ()).throw(
            AssertionError("compose_and_run reached without an API key")
        ),
        raising=False,
    )
    db_url = f"sqlite:///{tmp_path / 'c.db'}"

    rc = cli.main(["compose", "do a thing", "--transport", "api", "--db", db_url])
    assert rc == 1
    assert "ANTHROPIC_API_KEY" in capsys.readouterr().err


# NOTE: the agent-sdk transport is now IMPLEMENTED (it builds real seams via
# build_agent_sdk_seams and reaches compose_and_run). Its CLI behavior — the
# implemented-and-reached path AND the optional-dep-missing install-hint path —
# is pinned in tests/test_agent_sdk_transport.py.


# ---------------------------------------------------------------------------
# no subcommand prints help (exit 2)
# ---------------------------------------------------------------------------


def test_no_subcommand_prints_help(capsys):
    rc = cli.main([])
    assert rc == 2
    out = capsys.readouterr().out
    assert "plan" in out and "compose" in out and "record" in out


# ---------------------------------------------------------------------------
# thin shim: plan_org.py main path == `liquid-org plan`
# ---------------------------------------------------------------------------


def test_plan_shim_module_main_is_umbrella_main_and_is_model_free(
    monkeypatch, tmp_path, capsys
):
    # Load the bundled shim as a module and confirm it re-exports the umbrella
    # main, then drive its mapped subcommand exactly as `__main__` would.
    import importlib.util
    import pathlib

    shim_path = (
        pathlib.Path(__file__).resolve().parents[1]
        / "skills" / "compose-org" / "scripts" / "plan_org.py"
    )
    spec = importlib.util.spec_from_file_location("plan_org_shim", shim_path)
    shim = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(shim)

    # Same source of truth.
    assert shim.main is cli.main

    _no_model(monkeypatch)
    db_url = f"sqlite:///{tmp_path / 'shim.db'}"
    # This is what `raise SystemExit(main(["plan", *sys.argv[1:]]))` evaluates.
    rc = shim.main(["plan", "shim path task", "--db", db_url, "--decision-depth", "one-shot"])
    assert rc == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["graph_id"].startswith("g-")
    assert plan["topology"] == "linear"


# ---------------------------------------------------------------------------
# pyproject entry point resolves
# ---------------------------------------------------------------------------


def test_entry_point_string_resolves():
    # `liquid-org = "liquid_org.cli.compose:main"`
    mod = importlib.import_module("liquid_org.cli.compose")
    assert callable(mod.main)


# ---------------------------------------------------------------------------
# compose: _final_output selects the deliverable by MODALITY, not by position
# (v1.6 live-smoke follow-up B). In a LINEAR code-patch org the auditor runs
# LAST, so the naive messages[-1] surfaced its lint report and buried the
# proposer's diff (the actual product).
# ---------------------------------------------------------------------------

_DIFF = (
    "Here is the refactor:\n```diff\n"
    "--- a/m.py\n+++ b/m.py\n@@ -1 +1 @@\n-def f(): return 0\n"
    "+def f():\n+    return 0\n```"
)


def _linear_code_patch_state() -> dict:
    """A LINEAR refactor org's final_state: reader -> proposer (the DIFF) ->
    runner -> auditor (a trailing lint report). The deliverable is the
    proposer's diff even though the auditor spoke last."""
    return {
        "messages": [
            {"talent_id": "t-code-reader", "node_label": "reader",
             "content": "target: m.py::f"},
            {"talent_id": "t-refactor-proposer", "node_label": "proposer",
             "content": _DIFF},
            {"talent_id": "t-test-runner", "node_label": "runner",
             "content": '{"passed": 3, "failed": 0}'},
            {"talent_id": "t-lint-auditor", "node_label": "auditor",
             "content": "RUFF REPORT: 0 violations across the whole repo"},
        ],
        "artifacts": {"t-refactor-proposer": _DIFF},
    }


def test_final_output_code_patch_surfaces_proposer_diff_not_auditor():
    out = cli._final_output(_linear_code_patch_state(), output_modality="code-patch")
    assert out == _DIFF
    assert "RUFF REPORT" not in out  # the auditor report is NOT the deliverable


def test_final_output_diff_plus_tests_modality_also_routes_to_proposer():
    # `plan` accepts a `diff+tests` modality — substring match must catch it.
    out = cli._final_output(_linear_code_patch_state(), output_modality="diff+tests")
    assert out == _DIFF


def test_final_output_report_modality_keeps_last_message():
    # report/analysis: the last node's output legitimately IS the deliverable.
    out = cli._final_output(_linear_code_patch_state(), output_modality="report")
    assert out == "RUFF REPORT: 0 violations across the whole repo"


def test_final_output_unknown_modality_keeps_last_message_no_regression():
    # No modality hint (legacy callers) → unchanged last-message contract.
    out = cli._final_output(_linear_code_patch_state())
    assert out == "RUFF REPORT: 0 violations across the whole repo"


def test_final_output_code_patch_diff_fence_fallback_without_proposer_role():
    # No proposer-role node, but a diff fence exists → surface that message.
    state = {
        "messages": [
            {"talent_id": "t-x", "node_label": "a", "content": _DIFF},
            {"talent_id": "t-y", "node_label": "b", "content": "trailing note"},
        ],
        "artifacts": {},
    }
    assert cli._final_output(state, output_modality="code-patch") == _DIFF


def test_final_output_code_patch_with_no_proposer_no_diff_falls_back_to_last():
    # Neither a proposer role nor a diff fence → never crash, never empty:
    # fall back to the last message (no regression).
    state = {
        "messages": [
            {"talent_id": "t-x", "node_label": "a", "content": "analysis A"},
            {"talent_id": "t-y", "node_label": "b", "content": "analysis B"},
        ],
        "artifacts": {},
    }
    assert cli._final_output(state, output_modality="code-patch") == "analysis B"


def test_final_output_code_patch_empty_proposer_falls_through():
    # A proposer node that emitted NOTHING (e.g. it bailed) must not surface an
    # empty deliverable: the role match skips empty content, and with no diff
    # fence anywhere we fall through to the last message (intentional).
    state = {
        "messages": [
            {"talent_id": "t-code-reader", "node_label": "reader",
             "content": "target: m.py::f"},
            {"talent_id": "t-refactor-proposer", "node_label": "proposer",
             "content": "   "},  # whitespace-only -> treated as no content
            {"talent_id": "t-lint-auditor", "node_label": "auditor",
             "content": "auditor: nothing to lint"},
        ],
        "artifacts": {},
    }
    assert cli._final_output(state, output_modality="code-patch") == "auditor: nothing to lint"


def test_final_output_falls_back_to_artifacts_then_empty():
    assert cli._final_output({"messages": [], "artifacts": {"k": "v"}}) == "[k]\nv"
    assert cli._final_output({"messages": [], "artifacts": {}}) == ""
