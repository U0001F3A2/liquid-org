"""v1.3-m6.2 — CLI tests for the inventor-pass subcommand."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest

from liquid_org.cli import promote as promote_cli


@pytest.fixture
def empty_db(tmp_path: Path) -> Path:
    db = tmp_path / "test.db"
    db.touch()
    return db


def test_missing_db_returns_1(tmp_path: Path, capsys: pytest.CaptureFixture):
    missing = tmp_path / "does_not_exist.db"
    rc = promote_cli.main(["inventor-pass", "--db", str(missing)])
    assert rc == 1
    err = capsys.readouterr().err
    assert "DB not found" in err


def test_inventor_pass_invokes_run_inventor_pass(
    empty_db: Path, capsys: pytest.CaptureFixture
):
    # Stub out the actual inventor pass (LLM cost / DB schema bring-up
    # is not what this CLI test is about — just that the subcommand
    # wiring reaches the function and prints its report).
    from liquid_org.feedback.auto_evolve import InventorPassResult

    fake_result = InventorPassResult(
        clusters_found=2,
        clusters_passed_threshold=1,
        proposals_made=1,
        proposals_buffered=1,
        skipped_no_change=0,
        skipped_buffer_error=0,
        wall_time_s=0.42,
    )
    with patch.object(
        promote_cli, "run_inventor_pass", return_value=fake_result
    ) as mock_run:
        rc = promote_cli.main([
            "inventor-pass", "--db", str(empty_db),
            "--lookback-days", "14", "--min-cluster-size", "5",
        ])
    assert rc == 0
    assert mock_run.call_count == 1
    kwargs = mock_run.call_args.kwargs
    assert kwargs["lookback_days"] == 14
    assert kwargs["min_cluster_size"] == 5
    out = capsys.readouterr().out
    assert "clusters_found" in out
    assert "proposals_buffered" in out


def test_inventor_pass_defaults_match_run_inventor_pass(
    empty_db: Path,
):
    from liquid_org.feedback.auto_evolve import InventorPassResult

    fake = InventorPassResult(
        clusters_found=0, clusters_passed_threshold=0,
        proposals_made=0, proposals_buffered=0,
        skipped_no_change=0, skipped_buffer_error=0,
        wall_time_s=0.0,
    )
    with patch.object(
        promote_cli, "run_inventor_pass", return_value=fake
    ) as mock_run, patch.object(
        promote_cli, "_load_talent_pool", return_value=[],
    ):
        rc = promote_cli.main(["inventor-pass", "--db", str(empty_db)])
    assert rc == 0
    kwargs = mock_run.call_args.kwargs
    assert kwargs["lookback_days"] == 7
    assert kwargs["min_cluster_size"] == 3
    assert kwargs["task_class"] is None


def test_inventor_pass_pins_opus_model_and_threads_talent_pool(
    empty_db: Path,
):
    # v1.3-m6.2.1: CLI must NOT use the bare AnthropicCaller default
    # (which is haiku) — the inventor and the promoter's gate would
    # then be the same checkpoint, violating judge-independence.
    from liquid_org.feedback.auto_evolve import InventorPassResult
    from liquid_org.talents.inventor import DEFAULT_INVENTOR_MODEL

    fake = InventorPassResult(
        clusters_found=0, clusters_passed_threshold=0,
        proposals_made=0, proposals_buffered=0,
        skipped_no_change=0, skipped_buffer_error=0,
        wall_time_s=0.0,
    )
    sentinel_pool = [{"id": "t-prev-invented"}]
    with patch.object(
        promote_cli, "AnthropicCaller"
    ) as mock_caller, patch.object(
        promote_cli, "_load_talent_pool", return_value=sentinel_pool,
    ), patch.object(
        promote_cli, "run_inventor_pass", return_value=fake
    ) as mock_run:
        rc = promote_cli.main(["inventor-pass", "--db", str(empty_db)])
    assert rc == 0
    assert mock_caller.call_args.kwargs["model"] == DEFAULT_INVENTOR_MODEL
    assert mock_run.call_args.kwargs["existing_talents"] is sentinel_pool


def test_inventor_pass_dry_run_skips_invocation(
    empty_db: Path, capsys: pytest.CaptureFixture,
):
    with patch.object(
        promote_cli, "cluster_recent_failures", return_value=[],
    ) as mock_cluster, patch.object(
        promote_cli, "run_inventor_pass"
    ) as mock_run:
        rc = promote_cli.main([
            "inventor-pass", "--db", str(empty_db), "--dry-run",
        ])
    assert rc == 0
    mock_run.assert_not_called()
    assert mock_cluster.call_count == 1
    out = capsys.readouterr().out
    assert "DRY-RUN" in out


def test_inventor_pass_task_class_flag_threads_through(
    empty_db: Path,
):
    from liquid_org.feedback.auto_evolve import InventorPassResult

    fake = InventorPassResult(
        clusters_found=0, clusters_passed_threshold=0,
        proposals_made=0, proposals_buffered=0,
        skipped_no_change=0, skipped_buffer_error=0,
        wall_time_s=0.0,
    )
    with patch.object(
        promote_cli, "_load_talent_pool", return_value=[],
    ), patch.object(
        promote_cli, "run_inventor_pass", return_value=fake
    ) as mock_run:
        rc = promote_cli.main([
            "inventor-pass", "--db", str(empty_db),
            "--task-class", "real_repo",
        ])
    assert rc == 0
    assert mock_run.call_args.kwargs["task_class"] == "real_repo"
