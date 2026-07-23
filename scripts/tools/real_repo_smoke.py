"""v0.9 milestone 1 smoke test — does the orchestrator handle a non-toy repo?

The smallest possible experiment that EITHER validates the v0.9 shape-(b)
pivot OR surfaces a blocker before any of the planned v0.9 modules
(real_repo_bootstrap.py, grader.py, the registry) get built.

No grader, no recorder, no DB writes — just stdout proof that the existing
`liquid_org.orchestrator.compose_and_run` can produce a useful diff
against a multi-file package with a real-looking pytest failure.

What this exercises that the existing toy dogfood doesn't:
- Multi-file Python package (not a single-file fixture)
- Task description shaped as a BUG REPORT (failing test + traceback) —
  not a REFACTOR REQUEST
- pytest-pass-flip verification (the v0.9 grader signal that
  grader.py will eventually formalize)

What this DELIBERATELY does NOT do (deferred to milestone 2+):
- Clone from a remote URL (we use a locally-synthesized package so this
  smoke test runs offline; real_repo_bootstrap.py adds the `git clone`)
- Compute coverage / run the judge (those are v0.9 milestone 2-5 work)
- Persist anything to liquid.db (one-shot exploration only)

Usage:
    uv run python scripts/tools/real_repo_smoke.py

If it prints `SMOKE PASS`, the shape is viable. If it prints
`SMOKE FAIL: <reason>`, that reason is the first blocker to attack
before milestone 2.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import tempfile
from pathlib import Path
from textwrap import dedent

from liquid_org.dogfood import (
    PROPOSER_TALENT_ID,
    _enrich_task_with_repo_context,
)
from liquid_org.orchestrator import compose_and_run
from liquid_org.runtime.patch_apply import apply_diff, extract_diff
from liquid_org.store.db import DEFAULT_DB_URL, create_all, make_engine
from liquid_org.talents.seeds import seed_talents_into

REPO_ROOT = Path(__file__).parent.parent.parent.resolve()


# ---------------------------------------------------------------------------
# The smoke "real repo" — a small but realistic Python package with a bug
# ---------------------------------------------------------------------------
# `string_pad` is a 2-function utility package with proper tests, an
# __init__.py, and one DELIBERATELY-INTRODUCED off-by-one bug in
# `pad_left`. Three of four tests pass; one fails with a clear AssertionError
# showing expected != actual. The proposer's job is to identify the off-by-
# one and emit a minimal correcting diff.
#
# The bug is intentionally THE SAME SHAPE as real-world refactor regressions:
# a single-character change (`-` becomes `+`) deep inside a function whose
# external contract is well-tested. Realistic enough to test whether the
# orchestrator can localize the bug from the test failure, but small enough
# that Sonnet should fix it on the first attempt.

_BUGGY_PAD_PY = dedent('''\
    """Pad strings with a fill character on either side.

    Two functions:
      pad_left(s, n, char=' ')  — pad to width n with `char` on the LEFT
      pad_right(s, n, char=' ') — pad to width n with `char` on the RIGHT

    Both return the original string unchanged when it is already len >= n.
    """


    def pad_left(s: str, n: int, char: str = " ") -> str:
        if len(s) >= n:
            return s
        return char * (n - len(s) - 1) + s


    def pad_right(s: str, n: int, char: str = " ") -> str:
        if len(s) >= n:
            return s
        return s + char * (n - len(s))
''')

_TEST_PAD_PY = dedent('''\
    from string_pad import pad_left, pad_right


    def test_pad_left_basic():
        assert pad_left("hi", 5) == "   hi"


    def test_pad_left_with_char():
        assert pad_left("42", 4, char="0") == "0042"


    def test_pad_left_already_long_enough():
        assert pad_left("abcdef", 4) == "abcdef"


    def test_pad_right_basic():
        assert pad_right("hi", 5) == "hi   "
''')

_INIT_PY = dedent('''\
    """string_pad: trivial padding utilities for the v0.9 smoke test."""

    from string_pad.pad import pad_left, pad_right

    __all__ = ["pad_left", "pad_right"]
''')

# The failing test we'll surface to the proposer in the bug report.
_FAILING_TEST_NODEID = "tests/test_pad.py::test_pad_left_basic"
_FAILING_TEST_NAME = "test_pad_left_basic"


def _bootstrap_repo(repo: Path) -> None:
    """Create the buggy package + tests + git init the directory."""
    (repo / "string_pad").mkdir()
    (repo / "string_pad" / "__init__.py").write_text(_INIT_PY)
    (repo / "string_pad" / "pad.py").write_text(_BUGGY_PAD_PY)
    (repo / "tests").mkdir()
    (repo / "tests" / "__init__.py").write_text("")
    (repo / "tests" / "test_pad.py").write_text(_TEST_PAD_PY)
    # conftest.py adds the repo root to sys.path so the tests can import
    # the package without an editable install — keeps the smoke offline.
    (repo / "conftest.py").write_text(
        "import sys, pathlib\nsys.path.insert(0, str(pathlib.Path(__file__).parent))\n"
    )
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    subprocess.run(["git", "add", "-A"], cwd=repo, check=True)
    subprocess.run(
        [
            "git",
            "-c", "user.email=smoke@local",
            "-c", "user.name=smoke",
            "commit", "-q", "-m", "initial: buggy string_pad package",
        ],
        cwd=repo, check=True,
    )


def _run_pytest(repo: Path, nodeid: str | None = None) -> tuple[bool, str]:
    """Run pytest in `repo`. Returns (all_passed, last 2KB output).

    When `nodeid` is given, only that test is run — used to verify whether
    a specific failing test went green after the proposed diff applied.
    Otherwise the whole suite runs.
    """
    args = [sys.executable, "-m", "pytest", "-q", "--tb=short"]
    if nodeid is not None:
        args.append(nodeid)
    else:
        args.append("tests/")
    result = subprocess.run(
        args, cwd=repo, capture_output=True, text=True, timeout=60,
    )
    return result.returncode == 0, (result.stdout + result.stderr)[-2000:]


def _extract_assertion_line(pytest_output: str) -> str:
    """Pull the single AssertionError line out of pytest -q output.

    Pytest's full output mixes the failure assertion with code-fenced
    snippets that include `+`/`-` characters resembling diff syntax,
    plus its own status line `1 failed in 0.04s`. Both confuse the
    signature-extractor LLM (it sees the `+` lines and starts emitting
    a unified diff instead of JSON). The single assertion line is all
    the proposer needs.
    """
    for line in pytest_output.splitlines():
        s = line.strip()
        if s.startswith("E       assert") or s.startswith("E   AssertionError"):
            return s.lstrip("E").strip()
    # Fallback: short truncation if no clean assertion line.
    return pytest_output.strip().splitlines()[-1][:200]


def _build_bug_report_task(assertion_summary: str) -> str:
    """Frame the task as a bug report (the v0.9 shape), not a refactor.

    Keep the task description SHORT and prose-only — no code fences, no
    diff-shaped output, no instructions about output format. The proposer
    talent's persona handles diff emission; signature/matcher LLMs see
    the same string and will pattern-match anything diff-shaped here.
    """
    return (
        f"The pytest test {_FAILING_TEST_NODEID} in the string_pad "
        f"package is failing. The assertion that fails is: "
        f"{assertion_summary}. Find the bug and fix it. "
        f"Modify only string_pad/pad.py. The test file is correct — "
        f"the production code is wrong. Make the fix minimal."
    )


def main() -> int:
    parser = argparse.ArgumentParser(
        description="v0.9 milestone 1 smoke test — orchestrator on a non-toy repo."
    )
    parser.add_argument(
        "--db-path",
        type=str,
        help="path to sqlite database file (default: uses DEFAULT_DB_URL)",
    )
    args = parser.parse_args()

    print("=== v0.9 milestone 1 smoke ===")
    print("  fixture: synthesized string_pad package with one off-by-one")
    print(f"  failing test: {_FAILING_TEST_NODEID}")
    print()

    with tempfile.TemporaryDirectory(prefix="liquid-v09-smoke-") as tmp:
        repo = Path(tmp)
        print(f"[1/5] bootstrapping fixture at {repo}")
        _bootstrap_repo(repo)

        print("[2/5] confirming the bug reproduces in pytest")
        baseline_ok, baseline_out = _run_pytest(repo, _FAILING_TEST_NODEID)
        if baseline_ok:
            print("  SMOKE FAIL: baseline test unexpectedly passes — bug not introduced")
            return 2
        print("  test fails as designed (returncode != 0)")

        print("[3/5] composing org + running compose_and_run")
        # We DO need an engine because compose_and_run touches talents/db.
        # We use DEFAULT_DB_URL so the smoke graph gets recorded normally —
        # this is the one place we DO write to liquid.db (so the graph is
        # auditable post-hoc), but no grader runs and the recorder path
        # treats it as task_class="smoke" so it doesn't pollute the
        # dogfood task_class distribution.
        db_url = f"sqlite:///{args.db_path}" if args.db_path else DEFAULT_DB_URL
        engine = make_engine(db_url)
        create_all(engine)
        seed_talents_into(engine)

        # Read every .py file in the repo + inline it the same way the
        # existing dogfood does. This is the "non-toy" stress: the proposer
        # sees pad.py, __init__.py, conftest.py, AND the test file — a real
        # multi-file Python project's worth of context.
        snapshots: dict[str, str] = {}
        for p in repo.rglob("*.py"):
            if any(part == ".git" for part in p.parts):
                continue
            snapshots[str(p.relative_to(repo))] = p.read_text()

        assertion = _extract_assertion_line(baseline_out)
        task = _build_bug_report_task(assertion)
        enriched = _enrich_task_with_repo_context(task, snapshots)

        graph_id, state, signature = compose_and_run(
            enriched,
            engine=engine,
            retrieval_enabled=False,  # no past graphs for this task class
        )
        print(f"  graph_id={graph_id}  decision_depth={signature.get('decision_depth')}  output_modality={signature.get('output_modality')}")

        proposer_output = state.get("artifacts", {}).get(PROPOSER_TALENT_ID, "")
        diff = extract_diff(proposer_output)
        if diff is None:
            print("  SMOKE FAIL: proposer emitted no detectable diff")
            print(f"     proposer output tail:\n{proposer_output[-500:]}")
            return 1
        print(f"  proposer emitted a {len(diff)}-char diff")

        print("[4/5] applying diff to fixture")
        apply_ok, apply_msg = apply_diff(diff, repo)
        if not apply_ok:
            print(f"  SMOKE FAIL: diff did not apply cleanly — {apply_msg}")
            print(f"     diff:\n{diff[:1500]}")
            return 1
        print("  applied cleanly")

        print("[5/5] re-running pytest to check the fix")
        target_ok, target_out = _run_pytest(repo, _FAILING_TEST_NODEID)
        full_ok, full_out = _run_pytest(repo)

        print()
        print("=== SMOKE RESULT ===")
        print(f"  graph_id:           {graph_id}")
        print(f"  failing test fixed: {target_ok}")
        print(f"  full suite green:   {full_ok}")
        if target_ok and full_ok:
            print("  → SMOKE PASS. v0.9 shape (b) is viable on a non-toy package.")
            print("     Next: scope `real_repo_bootstrap.py` for the clone-from-remote path.")
            return 0
        if not target_ok:
            print("  → SMOKE FAIL: target test still red after diff applied")
            print(f"     test output:\n{target_out[-800:]}")
            return 1
        # target_ok but not full_ok — proposer fixed the bug but broke something else
        print("  → SMOKE PARTIAL: target test fixed BUT regression elsewhere")
        print(f"     full suite output:\n{full_out[-800:]}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
