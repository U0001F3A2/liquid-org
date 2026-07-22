"""v0.9 M5-C — CLI smoke tests for scripts/real_repo_dogfood.py.

End-to-end CLI invocation as a subprocess to verify argparse paths
(--list-tasks, --task, --max-trials, empty-REGISTRY error). The
per-trial logic is exhaustively covered by test_real_repo_dogfood.py;
these tests only assert the CLI surface contract.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path


SCRIPT = Path("scripts/real_repo_dogfood.py")


def _run_cli(*args: str, expect_exit: int | None = None) -> subprocess.CompletedProcess:
    """Invoke the CLI as a subprocess. `expect_exit=None` skips
    return-code assertion; pass an int to require a specific exit."""
    proc = subprocess.run(
        [sys.executable, str(SCRIPT), *args],
        capture_output=True, text=True, encoding="utf-8", timeout=60,
    )
    if expect_exit is not None:
        assert proc.returncode == expect_exit, (
            f"expected exit {expect_exit}, got {proc.returncode}\n"
            f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
        )
    return proc


def test_list_tasks_prints_registry_keys_and_exits_zero():
    """`--list-tasks` is the cheapest sanity check the operator
    can run before dispatching trials. Empty REGISTRY → empty stdout
    + exit 0; populated REGISTRY → one key per line.
    """
    # v0.9 M4 ships with REGISTRY=(), so the live state is empty.
    proc = _run_cli("--list-tasks", expect_exit=0)
    assert proc.stdout.strip() == "", (
        f"expected empty stdout for empty REGISTRY; got: {proc.stdout!r}"
    )


def test_empty_registry_exits_with_helpful_error():
    """When REGISTRY is empty and the operator tries to dispatch
    trials (no --task, no --list-tasks), the CLI must exit non-zero
    with a message pointing to the data work-item that populates
    REGISTRY. Helpful failure > silent no-op."""
    proc = _run_cli(expect_exit=3)
    assert "REGISTRY is empty" in proc.stderr
    assert "v0.9_design.md" in proc.stderr
    assert "validate_registry" in proc.stderr


def test_empty_registry_check_fires_before_task_validation():
    """When REGISTRY is empty AND --task is given, the empty-REGISTRY
    error fires first (exit 3). Empty registry is the more
    fundamental problem; surfacing "no spec with key X" when there
    are no specs AT ALL would be misleading. Once REGISTRY is
    populated (a future data milestone), this CLI will surface
    --task validation errors as exit 2 — but that requires REGISTRY
    > 0, which the v0.9 M4 ship-the-framework-first concession
    intentionally avoids."""
    proc = _run_cli("--task", "nope", expect_exit=3)
    assert "REGISTRY is empty" in proc.stderr


def test_cli_help_text_documents_key_flags():
    """`--help` must mention every flag M5-C/M6 ships so an operator
    grepping the help output finds them. Cheap regression-pin
    against accidental flag removal."""
    proc = _run_cli("--help", expect_exit=0)
    for flag in (
        "--task", "--max-trials", "--db-path", "--judge", "--list-tasks",
        # v0.9 M6: circuit-breaker flag
        "--max-consecutive-infra-errors",
    ):
        assert flag in proc.stdout, f"--help omits {flag!r}"


def test_cli_help_explains_circuit_breaker_semantics():
    """v0.9 M6: the --max-consecutive-infra-errors flag's help text
    must explain WHAT counts as infra (vs model failure) so an
    operator setting --max-consecutive-infra-errors=10 understands
    the trade-off (more retries on transient outages vs more wasted
    wall-clock on systematic failures)."""
    proc = _run_cli("--help", expect_exit=0)
    assert "circuit-breaker" in proc.stdout
    # Must mention at least one infra example category so the
    # operator can match it against the error messages they see.
    assert any(
        kw in proc.stdout
        for kw in ("bootstrap", "anthropic", "5xx", "429", "outage")
    )
