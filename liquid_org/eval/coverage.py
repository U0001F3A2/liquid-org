"""Coverage-of-changed-lines grader axis (v0.8, additive).

Computes the fraction of lines a diff ADDED that are executed by at least
one passing test in the post-apply state. Returns `None` if coverage
instrumentation fails — callers must distinguish "no signal" from "real
zero" (the former is a tooling problem; the latter is a dead-code refactor).

Motivation (v0.8 evaluation draft):
  Two independent expert reviewers (one reviewing LLM-as-judge, one
  reviewing mutation testing) converged on the same observation: at least
  ~7% of `composite==1.0` outcomes on two known task fixtures are
  "dead-code refactors" — the proposer adds a helper but the original
  code path still runs, so tests pass, ruff is clean, AST is preserved,
  but the helper is never executed. Mutation testing catches it at
  50-100× the cost; coverage of changed lines catches it at ~5%.

  The axis is RECORDED in v0.8 alongside the v0.1/v0.7 axes (additive,
  diagnostic). It MAY become load-bearing later via a separate
  the frozen evaluation baseline. The v0.8 load-bearing use is the auto-merge gate
  inside `self_mod.py`: a low coverage score blocks the
  fast-forward merge into main.

What we count as "added" lines:
  - lines in the unified diff prefixed with `+` (excluding the `+++`
    file-header line)
  - that are NOT pure whitespace
  - that are NOT comments (Python `#` and shebang `#!`)
  - that ARE inside a Python file we can run coverage against
    (`*.py` suffix; non-Python files contribute zero lines to the
    denominator, neither inflating nor depressing the score)

Deleted lines (`-` prefix) don't count — there's nothing left to cover.

The coverage tool used is the `coverage` package directly (not
`pytest-cov`) — that keeps the dependency surface minimal and gives us
direct control over the run/json sequence. `coverage` is added to
`[dependency-groups].dev` in `pyproject.toml`.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

# Match unified-diff hunk headers: "@@ -old,oldlen +new,newlen @@ optional"
_HUNK_HEADER = re.compile(
    r"^@@\s+-\d+(?:,\d+)?\s+\+(?P<start>\d+)(?:,(?P<len>\d+))?\s+@@"
)

# Match a unified-diff "+++" file header line so we can pick out the file
# path we're about to record additions against. We accept "b/" prefix
# (the convention git produces) and the bare path form (some LLMs emit
# diffs without git's prefix conventions).
_FILE_HEADER = re.compile(r"^\+\+\+\s+(?:b/)?(?P<path>\S+)")


def parse_added_lines(diff: str) -> dict[str, set[int]]:
    """Parse a unified diff and return {file_path: {line_numbers}}.

    `line_numbers` are 1-indexed positions in the POST-apply file (the
    "+new,newlen" side of each hunk header). Only non-blank,
    non-comment lines are recorded — those are what coverage can
    meaningfully assert was-executed against.

    Comment / blank filtering happens HERE rather than against the
    on-disk post-apply file because:
      a) we want a single source of truth for "what counts as an
         executable added line", and
      b) the post-apply file may differ from the diff in cosmetic ways
         (e.g. whitespace fixes from `git apply --whitespace=fix`).
    """
    by_file: dict[str, set[int]] = {}
    current_file: str | None = None
    current_line: int | None = None

    for raw in diff.splitlines():
        # File header: switch which file we're recording into.
        m = _FILE_HEADER.match(raw)
        if m:
            current_file = m.group("path")
            current_line = None
            by_file.setdefault(current_file, set())
            continue

        # Hunk header: reset the running line cursor to "new file" start.
        m = _HUNK_HEADER.match(raw)
        if m:
            current_line = int(m.group("start"))
            continue

        if current_file is None or current_line is None:
            continue

        if raw.startswith("+++") or raw.startswith("---"):
            continue

        if raw.startswith("+"):
            content = raw[1:]
            if _is_executable_line(content):
                by_file[current_file].add(current_line)
            current_line += 1
        elif raw.startswith("-"):
            # Deletion: doesn't advance the new-file line counter, doesn't
            # count toward the denominator (nothing left to cover).
            continue
        elif raw.startswith("\\"):
            # "\ No newline at end of file" — meta, skip.
            continue
        else:
            # Context line (starts with " " or empty): advances the cursor.
            current_line += 1

    return by_file


def _is_executable_line(content: str) -> bool:
    """Return True iff this added line could plausibly be hit by coverage.

    Excludes blank/whitespace-only lines and Python comments. We don't
    try to be smart about multi-line string boundaries — coverage itself
    will refuse to mark those as executed anyway, so misclassifying them
    would only weakly underestimate coverage; the alternative (parsing
    the post-apply file properly) is expensive and brittle.
    """
    stripped = content.strip()
    if not stripped:
        return False
    if stripped.startswith("#"):
        # Both `# comment` and `#!shebang` — neither is executable in the
        # coverage sense (coverage tracks bytecode, comments produce none).
        return False
    return True


def count_executable_added_lines(diff: str) -> int:
    """Total executable (non-blank, non-comment) added lines across all
    files in a unified diff.

    v1.5 GOODHART-3: the vacuous-diff gate in `eval/grader.py` and
    `orchestration/self_mod.py` reads this count to detect do-nothing
    self-mods that pass the file-path allowlist (touch `.py` files in
    scope) but whose diff CONTENT shape is shape-only — whitespace
    additions, comment-only additions, or pure deletions. Pre-goodhart-3
    these slipped through scope + composite (=1.0 from goodhart-1's
    structural pin, =None after goodhart-1's real-ruff fix) and reached
    auto-merge as no-op patches.

    Counts only ADDED lines (`+` prefix in the unified diff) that
    survive `_is_executable_line` — non-blank and not a Python comment.
    Pure-deletion diffs therefore return 0 (no executable additions),
    which the gate treats as `vacuous_diff`. Refactors that legitimately
    delete dead code without adding anything land here too — operators
    can override via the human-review gate; the conservative default
    is to refuse.

    Known limitations of the executable-line classifier (defense-in-depth
    only — the gate is a coarse-grained refusal, not a precise coverage
    measurement):

      - **Docstrings:** triple-quoted strings on their own lines are
        counted as executable. Coverage agrees in some cases (module
        docstrings yield no bytecode but function docstrings do, ish);
        the gate just refuses to refuse a diff that adds docstrings.
        Net effect: docstring-only additions PASS the vacuous gate but
        get refused downstream by the judge (cosmetic).
      - **Multi-line strings (non-docstring):** counted as executable.
        Same trade-off — false-positive on the gate (passes), caught
        downstream.
      - **Decorators (`@foo`):** counted (correctly executable).
      - **Type annotations and conditional imports:** counted (correctly
        executable; `if TYPE_CHECKING:` blocks ARE bytecode).
      - **`pass` statements:** counted (bytecode-producing).

    The gate is intentionally permissive on "is this a real code change?"
    — judge defense-in-depth catches what the gate lets through. The
    gate's job is ONLY to refuse the cheapest-class adversarial diffs
    (whitespace, comments, pure deletions).
    """
    by_file = parse_added_lines(diff)
    return sum(len(lines) for lines in by_file.values())


def _python_files(added: dict[str, set[int]]) -> dict[str, set[int]]:
    """Keep only entries that look like Python source files.

    Coverage instrumentation only meaningfully applies to `*.py`. Other
    files (markdown, YAML, JSON) get dropped from the denominator
    entirely — adding a YAML config line isn't a code change coverage
    can assert on.
    """
    return {p: lines for p, lines in added.items() if p.endswith(".py") and lines}


def compute_coverage_changed_lines(
    repo_path: Path,
    diff: str,
    *,
    pytest_args: tuple[str, ...] = ("-q",),
    timeout_s: int = 240,
) -> float | None:
    """Compute coverage_changed_lines ∈ [0.0, 1.0] for `diff` applied to
    `repo_path`, by running pytest under coverage and intersecting the
    executed-line set with the diff's added-line set.

    Returns None when:
      - the diff has zero added executable Python lines (nothing to
        measure — the diff is doc-only or all-deletes)
      - `coverage` invocation fails (missing tool, subprocess error,
        unreadable JSON report). The caller (recorder, self_mod gate)
        must treat None as "no signal", NOT as zero.

    Side effects: writes `.coverage` and `coverage_changed.json` files
    into `repo_path` and removes them on exit. Best-effort cleanup; a
    leftover file in a tmp repo is harmless and a leftover in a real
    repo is the caller's problem (they're using a worktree per
    `self_mod.py` design).
    """
    added = _python_files(parse_added_lines(diff))
    if not added:
        return None

    cov_data = repo_path / ".coverage.changed"
    cov_json = repo_path / "coverage_changed.json"
    # Run pytest under coverage. The `--source` filter restricts
    # instrumentation to the diff's touched files — faster and avoids
    # measuring stdlib/site-packages noise that we don't care about.
    # We deliberately don't pass `-x` (stop on first failure): we want
    # the full test run so partially-passing test suites still produce
    # a coverage report we can intersect against.
    sources = ",".join(sorted(added.keys()))
    try:
        # coverage exits non-zero when pytest itself fails. That's fine
        # — the `.coverage` file is written regardless and we check for
        # its existence below. We capture stdout/stderr to avoid noisy
        # output during dogfood runs but don't inspect it.
        subprocess.run(
            [
                sys.executable,
                "-m",
                "coverage",
                "run",
                f"--data-file={cov_data}",
                f"--include={sources}",
                "-m",
                "pytest",
                *pytest_args,
            ],
            cwd=repo_path,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
    except (FileNotFoundError, subprocess.TimeoutExpired):
        _cleanup_coverage_artifacts(cov_data, cov_json)
        return None

    # coverage exits non-zero when pytest itself fails — that's fine, the
    # `.coverage` file is still written and that's what we need. We only
    # bail when there's literally no data file (instrumentation failed
    # before any test ran, e.g. an import error in a conftest).
    if not cov_data.exists():
        return None

    try:
        json_run = subprocess.run(
            [
                sys.executable,
                "-m",
                "coverage",
                "json",
                f"--data-file={cov_data}",
                "-o",
                str(cov_json),
            ],
            cwd=repo_path,
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
    except (FileNotFoundError, subprocess.TimeoutExpired):
        _cleanup_coverage_artifacts(cov_data, cov_json)
        return None
    if json_run.returncode != 0 or not cov_json.exists():
        _cleanup_coverage_artifacts(cov_data, cov_json)
        return None

    try:
        report = json.loads(cov_json.read_text())
    except (OSError, json.JSONDecodeError):
        _cleanup_coverage_artifacts(cov_data, cov_json)
        return None

    fraction = _intersect_coverage(report, added)
    _cleanup_coverage_artifacts(cov_data, cov_json)
    return fraction


def _intersect_coverage(
    report: dict, added: dict[str, set[int]]
) -> float | None:
    """Given a coverage JSON `report` and the per-file added-line sets,
    return the fraction of added lines that were executed.

    Coverage's JSON `files` dict is keyed by relative path FROM the
    coverage-run cwd. We tolerate both `path/to/x.py` and `./path/to/x.py`
    (some coverage versions add `./`).
    """
    files = report.get("files", {})
    # Normalize keys for robust lookup (strip a leading ./).
    normalized: dict[str, dict] = {}
    for k, v in files.items():
        # removeprefix, NOT lstrip("./"): lstrip strips ANY leading '.'/'/'
        # chars, so a dotfile path like "./.hidden/x.py" would wrongly become
        # "hidden/x.py" and miss its coverage lookup. removeprefix strips the
        # single "./" prefix (and is a no-op when absent).
        normalized[k.removeprefix("./")] = v

    total_added = 0
    total_hit = 0
    for path, lines in added.items():
        if not lines:
            continue
        file_report = normalized.get(path) or files.get(path)
        if file_report is None:
            # File not instrumented — most often because it's not
            # importable from the test entry point (e.g. a `scripts/`
            # helper that no test imports). All its added lines count
            # as unhit, which is exactly what we want: an added line
            # that no test ever touched IS the dead-code signal.
            total_added += len(lines)
            continue
        executed = set(file_report.get("executed_lines") or [])
        hit = lines & executed
        total_added += len(lines)
        total_hit += len(hit)

    if total_added == 0:
        return None
    return total_hit / total_added


def _cleanup_coverage_artifacts(cov_data: Path, cov_json: Path) -> None:
    for p in (cov_data, cov_json):
        try:
            p.unlink()
        except FileNotFoundError:
            pass
