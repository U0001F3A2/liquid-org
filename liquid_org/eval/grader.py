"""Refactor grader orchestrator.

Runs the four W1-locked axes (LOC delta is OUT per plan decision #2):
  1. ruff  — lint pass / fail
  2. pytest — test suite pass / fail
  3. ast_validation — per-function preservation report
  4. regression — placeholder for W3 (returns None for now)

Returns a flat dict the composition + feedback layers can z-score.
"""

from __future__ import annotations

import subprocess
from dataclasses import dataclass, field
from pathlib import Path

from liquid_org.eval.ast_validator import validate_refactor


@dataclass
class GraderResult:
    ruff_ok: bool
    pytest_ok: bool
    ast_validation: dict[str, dict] = field(default_factory=dict)
    regression_ok: bool | None = None  # W3
    raw: dict[str, str] = field(default_factory=dict)


def _run(cmd: list[str], cwd: Path) -> tuple[int, str]:
    proc = subprocess.run(
        cmd,
        cwd=cwd,
        capture_output=True,
        text=True,
        check=False,
    )
    return proc.returncode, (proc.stdout + proc.stderr)


def grade_refactor(
    repo_path: Path,
    before_snapshots: dict[str, str] | None = None,
    after_snapshots: dict[str, str] | None = None,
) -> GraderResult:
    """Grade a refactor applied to repo_path.

    before_snapshots / after_snapshots: optional {relative_path: source} dicts
    for AST validation. If omitted, ast_validation is empty.
    """
    ruff_code, ruff_out = _run(["ruff", "check", "."], repo_path)
    pytest_code, pytest_out = _run(["pytest", "-q"], repo_path)

    ast_report: dict[str, dict] = {}
    if before_snapshots and after_snapshots:
        for fname, before in before_snapshots.items():
            after = after_snapshots.get(fname)
            if after is None:
                continue
            ast_report[fname] = validate_refactor(before, after)

    return GraderResult(
        ruff_ok=ruff_code == 0,
        pytest_ok=pytest_code == 0,
        ast_validation=ast_report,
        regression_ok=None,
        raw={"ruff": ruff_out, "pytest": pytest_out},
    )
