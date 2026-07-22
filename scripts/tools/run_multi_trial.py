"""Multi-trial dogfood: 2 tasks × 2 modes (retrieval ON/OFF) × N trials.

This is the v0.1 primary-metric harness. It loops the dogfood pipeline over
a fixed task set, alternating retrieval modes, accumulating outcomes in the
shared store. Each trial gets a fresh tmp git repo (so the proposer is
always patching the same starting state for that task).

Defaults to N=2 trials/cell (8 runs total) for an initial validation. Bump
trials_per_cell to 5 once you trust the harness — that matches the
pre_registration.md spec for paired t-test power.

Run:
    uv run python scripts/tools/run_multi_trial.py
    uv run python scripts/tools/run_multi_trial.py 5   # full pre-registered N
"""

from __future__ import annotations

import argparse
import random
import subprocess
import sys
import tempfile
from pathlib import Path

from liquid_org.dogfood import (
    DogfoodTask,
    cell_summary,
    run_multi_trial,
    trial_records_to_table,
)
from liquid_org.feedback.significance import (
    bootstrap_ci,
    min_detectable_effect,
    paired_wilcoxon,
)
from liquid_org.store.db import DEFAULT_DB_URL, create_all, make_engine
from liquid_org.talents.seeds import seed_talents_into


def _configure_utf8_console() -> None:
    """Keep Unicode CLI help usable on legacy Windows code pages."""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is None:
            continue
        try:
            reconfigure(encoding="utf-8")
        except (OSError, ValueError):
            # Some embedding hosts expose non-reconfigurable text streams.
            # Their encoding is outside this CLI's control.
            continue


# ---------------------------------------------------------------------------
# Task definitions
# ---------------------------------------------------------------------------


def _git_init(repo: Path) -> None:
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    subprocess.run(["git", "add", "-A"], cwd=repo, check=True)
    subprocess.run(
        [
            "git",
            "-c",
            "user.email=dogfood@local",
            "-c",
            "user.name=dogfood",
            "commit",
            "-q",
            "-m",
            "initial",
        ],
        cwd=repo,
        check=True,
    )


def _bootstrap_math_repo(repo: Path) -> None:
    """Two small functions, no spacing around operators, two passing tests."""
    repo.mkdir(parents=True, exist_ok=True)
    (repo / "math_pkg.py").write_text(
        "def add(x, y):\n    return x+y\n\ndef sub(x, y):\n    return x-y\n"
    )
    (repo / "test_math.py").write_text(
        "from math_pkg import add, sub\n\n"
        "def test_add():\n    assert add(2, 3) == 5\n\n"
        "def test_sub():\n    assert sub(5, 3) == 2\n"
    )
    _git_init(repo)


def _bootstrap_validator_repo(repo: Path) -> None:
    """A small validator function with one passing test."""
    repo.mkdir(parents=True, exist_ok=True)
    (repo / "validator.py").write_text(
        "def is_positive(n):\n"
        "    if n>0:\n"
        "        return True\n"
        "    return False\n"
    )
    (repo / "test_validator.py").write_text(
        "from validator import is_positive\n\n"
        "def test_positive():\n"
        "    assert is_positive(5) is True\n\n"
        "def test_zero():\n"
        "    assert is_positive(0) is False\n"
    )
    _git_init(repo)


def _bootstrap_extract_helper_repo(repo: Path) -> None:
    """Two validator functions with duplicated logic, ripe for a helper extraction."""
    repo.mkdir(parents=True, exist_ok=True)
    (repo / "validators.py").write_text(
        'def validate_user_age(age):\n'
        '    if not isinstance(age, int):\n'
        '        return "Invalid: age must be integer"\n'
        '    if age < 0:\n'
        '        return "Invalid: age cannot be negative"\n'
        '    if age > 150:\n'
        '        return "Invalid: age exceeds max"\n'
        '    return None\n'
        '\n'
        'def validate_product_quantity(qty):\n'
        '    if not isinstance(qty, int):\n'
        '        return "Invalid: qty must be integer"\n'
        '    if qty < 0:\n'
        '        return "Invalid: qty cannot be negative"\n'
        '    if qty > 1000:\n'
        '        return "Invalid: qty exceeds max"\n'
        '    return None\n'
    )
    (repo / "test_validators.py").write_text(
        "from validators import validate_user_age, validate_product_quantity\n"
        "\n"
        "def test_age_negative():\n"
        '    assert validate_user_age(-1) == "Invalid: age cannot be negative"\n'
        "\n"
        "def test_age_too_large():\n"
        '    assert validate_user_age(200) == "Invalid: age exceeds max"\n'
        "\n"
        "def test_age_not_int():\n"
        '    assert validate_user_age("twenty") == "Invalid: age must be integer"\n'
        "\n"
        "def test_age_valid():\n"
        "    assert validate_user_age(25) is None\n"
        "\n"
        "def test_qty_negative():\n"
        '    assert validate_product_quantity(-5) == "Invalid: qty cannot be negative"\n'
        "\n"
        "def test_qty_too_large():\n"
        '    assert validate_product_quantity(5000) == "Invalid: qty exceeds max"\n'
        "\n"
        "def test_qty_valid():\n"
        "    assert validate_product_quantity(10) is None\n"
    )
    _git_init(repo)


def _bootstrap_parser_fix_repo(repo: Path) -> None:
    """parse_csv_line has a subtle [1:] bug — tests fail until proposer fixes it.

    Medium difficulty: variance comes from whether the proposer notices the bug
    while ALSO doing the requested syntactic refactor. A proposer that only
    rewrites the loop without reading the existing tests will leave the bug.
    """
    repo.mkdir(parents=True, exist_ok=True)
    (repo / "parser.py").write_text(
        'def parse_csv_line(line):\n'
        '    """Parse a CSV line into a list of fields, trimming whitespace."""\n'
        '    fields = line.split(",")\n'
        '    result = []\n'
        '    for f in fields[1:]:\n'  # BUG: skips field 0
        '        result.append(f.strip())\n'
        '    return result\n'
    )
    (repo / "test_parser.py").write_text(
        "from parser import parse_csv_line\n"
        "\n"
        "def test_three_fields():\n"
        '    assert parse_csv_line("a,b,c") == ["a", "b", "c"]\n'
        "\n"
        "def test_spaces_trimmed():\n"
        '    assert parse_csv_line(" a , b , c ") == ["a", "b", "c"]\n'
        "\n"
        "def test_single_field():\n"
        '    assert parse_csv_line("solo") == ["solo"]\n'
    )
    _git_init(repo)


def _bootstrap_missing_file_repo(repo: Path) -> None:
    """read_file raises on missing files; a test already requires graceful
    empty-string return. The proposer must add error handling.

    Medium difficulty: multiple plausible solutions (try/except, os.path.exists
    pre-check, pathlib). Variance comes from whether the proposer (a) catches
    the right exception type, and (b) preserves the original happy-path
    behavior bit-for-bit.
    """
    repo.mkdir(parents=True, exist_ok=True)
    (repo / "safe_io.py").write_text(
        'def read_file(path):\n'
        '    """Read a file\'s contents."""\n'
        "    with open(path) as f:\n"
        "        return f.read()\n"
    )
    (repo / "test_safe_io.py").write_text(
        "from safe_io import read_file\n"
        "\n"
        "def test_existing(tmp_path):\n"
        '    f = tmp_path / "x.txt"\n'
        '    f.write_text("hello")\n'
        '    assert read_file(str(f)) == "hello"\n'
        "\n"
        "def test_missing_returns_empty(tmp_path):\n"
        '    missing = tmp_path / "does_not_exist.txt"\n'
        '    assert read_file(str(missing)) == ""\n'
    )
    _git_init(repo)


def _bootstrap_aliased_rename_repo(repo: Path) -> None:
    """Rename `parse_line` → `parse_csv_line`, BUT keep a backward-compat
    alias so old callers still work.

    Medium difficulty: variance source is whether the proposer (a) does
    the rename AND (b) preserves the old name as an alias. Tests import
    BOTH names, so missing the alias fails 2/4 tests. The bootstrap tests
    fail initially because `parse_csv_line` doesn't exist yet."""
    repo.mkdir(parents=True, exist_ok=True)
    (repo / "parser.py").write_text(
        "def parse_line(line):\n"
        "    \"\"\"Split a CSV line into trimmed fields.\"\"\"\n"
        '    return [f.strip() for f in line.split(",")]\n'
    )
    (repo / "test_parser.py").write_text(
        "from parser import parse_line, parse_csv_line\n"
        "\n"
        "def test_legacy_name():\n"
        '    assert parse_line("a,b,c") == ["a", "b", "c"]\n'
        "\n"
        "def test_new_name():\n"
        '    assert parse_csv_line("a,b,c") == ["a", "b", "c"]\n'
        "\n"
        "def test_legacy_name_with_spaces():\n"
        '    assert parse_line(" a , b ") == ["a", "b"]\n'
        "\n"
        "def test_new_name_with_spaces():\n"
        '    assert parse_csv_line(" a , b ") == ["a", "b"]\n'
    )
    _git_init(repo)


def _bootstrap_search_return_type_repo(repo: Path) -> None:
    """`search` returns an int when there's a single match, a list otherwise.
    The existing tests all expect a list. The proposer must unify the
    return type to always be a list.

    Medium difficulty: variance source is whether the proposer notices the
    inconsistent return-type by reading the tests, and whether the fix
    handles all three branches (no match, single match, multiple matches)
    correctly. A naive `return matches` fix works; a wrong refactor
    (e.g. always wrapping in a list, double-listing the multi-match case)
    fails."""
    repo.mkdir(parents=True, exist_ok=True)
    (repo / "search.py").write_text(
        "def search(items, target):\n"
        '    """Return all matches of `target` in `items`."""\n'
        "    matches = [i for i in items if i == target]\n"
        "    if len(matches) == 1:\n"
        "        return matches[0]\n"
        "    return matches\n"
    )
    (repo / "test_search.py").write_text(
        "from search import search\n"
        "\n"
        "def test_single_match_returns_list():\n"
        "    assert search([1, 2, 3], 2) == [2]\n"
        "\n"
        "def test_multiple_matches():\n"
        "    assert search([1, 2, 2, 3], 2) == [2, 2]\n"
        "\n"
        "def test_no_matches():\n"
        "    assert search([1, 2, 3], 99) == []\n"
        "\n"
        "def test_empty_input():\n"
        "    assert search([], 1) == []\n"
    )
    _git_init(repo)


def _bootstrap_multi_file_rename_repo(repo: Path) -> None:
    """Three files with shared identifiers — rename must touch all of them."""
    repo.mkdir(parents=True, exist_ok=True)
    (repo / "math_utils.py").write_text(
        "def calculate_total(items):\n"
        '    return sum(item["price"] for item in items)\n'
        "\n"
        "def calculate_average(items):\n"
        "    if not items:\n"
        "        return 0\n"
        "    return calculate_total(items) / len(items)\n"
    )
    (repo / "orders.py").write_text(
        "from math_utils import calculate_total, calculate_average\n"
        "\n"
        "def order_summary(items):\n"
        "    return {\n"
        '        "total": calculate_total(items),\n'
        '        "average": calculate_average(items),\n'
        '        "count": len(items),\n'
        "    }\n"
    )
    (repo / "test_orders.py").write_text(
        "from orders import order_summary\n"
        "\n"
        "def test_summary():\n"
        '    items = [{"price": 10}, {"price": 20}]\n'
        "    s = order_summary(items)\n"
        '    assert s["total"] == 30\n'
        '    assert s["average"] == 15\n'
        '    assert s["count"] == 2\n'
        "\n"
        "def test_summary_empty():\n"
        "    s = order_summary([])\n"
        '    assert s["total"] == 0\n'
        '    assert s["average"] == 0\n'
        '    assert s["count"] == 0\n'
    )
    _git_init(repo)


TASKS: list[DogfoodTask] = [
    DogfoodTask(
        key="spaces",
        description=(
            "Add spaces around binary operators in math_pkg.py "
            "(e.g. `x+y` -> `x + y`). Preserve all public signatures."
        ),
        bootstrap=_bootstrap_math_repo,
    ),
    DogfoodTask(
        key="early-return",
        description=(
            "Refactor validator.py::is_positive to a single-line return statement "
            "(e.g. `return n > 0`). Preserve the function signature."
        ),
        bootstrap=_bootstrap_validator_repo,
    ),
    DogfoodTask(
        key="extract-helper",
        description=(
            "In validators.py, both `validate_user_age` and `validate_product_quantity` "
            "share duplicated logic. Extract a private helper function "
            "`_validate_int_in_range(value, min_value, max_value, field_name)` "
            "that both functions use. CRITICAL: preserve the EXACT error messages "
            'returned by the public functions ("Invalid: age cannot be negative", '
            '"Invalid: qty exceeds max", etc.) and the EXACT public function signatures. '
            "The tests check the exact strings."
        ),
        bootstrap=_bootstrap_extract_helper_repo,
    ),
    DogfoodTask(
        key="multi-file-rename",
        description=(
            "Rename `calculate_total` to `compute_total` and `calculate_average` "
            "to `compute_average` throughout the repository. The refactor must "
            "touch math_utils.py (the definitions), orders.py (which imports and "
            "calls them), and test_orders.py (which depends on orders.py). "
            "All tests must still pass after the rename."
        ),
        bootstrap=_bootstrap_multi_file_rename_repo,
    ),
    DogfoodTask(
        key="parser-fix",
        description=(
            "The function `parse_csv_line` in parser.py is supposed to return "
            "all comma-separated fields of the input line with whitespace "
            "trimmed. The current implementation contains a subtle bug. Look "
            "at the existing test file test_parser.py for the expected "
            "behavior — the tests fail at the moment. Fix the bug AND refactor "
            "the function to use a single list comprehension. Preserve the "
            "function name, signature, and docstring."
        ),
        bootstrap=_bootstrap_parser_fix_repo,
    ),
    DogfoodTask(
        key="missing-file",
        description=(
            "The function `read_file` in safe_io.py currently raises "
            "FileNotFoundError when the requested file does not exist. The "
            "existing test test_missing_returns_empty in test_safe_io.py "
            "asserts that the function should return an empty string in that "
            "case (the test fails today). Modify read_file so that both the "
            "existing happy-path test and the missing-file test pass. Preserve "
            "the function name and signature."
        ),
        bootstrap=_bootstrap_missing_file_repo,
    ),
    DogfoodTask(
        key="aliased-rename",
        description=(
            "Rename `parse_line` to `parse_csv_line` in parser.py, BUT preserve "
            "the old `parse_line` name as a backward-compatibility alias so "
            "existing callers keep working. The test file test_parser.py "
            "imports BOTH names — `parse_line` (legacy) and `parse_csv_line` "
            "(new) — and exercises both. A naive rename that drops the old "
            "name will fail the legacy tests. Don't change the function "
            "signature or behavior, only the name (with an alias)."
        ),
        bootstrap=_bootstrap_aliased_rename_repo,
    ),
    DogfoodTask(
        key="search-return-type",
        description=(
            "The function `search` in search.py returns a list in most cases "
            "but a single int when there's exactly one match. Read "
            "test_search.py to see the expected behavior: the tests assert "
            "the return is ALWAYS a list, even for single matches. Unify the "
            "return type to always be a list, preserving the function name "
            "and signature. The existing test test_single_match_returns_list "
            "fails until you fix the inconsistency."
        ),
        bootstrap=_bootstrap_search_return_type_repo,
    ),
]


# ---------------------------------------------------------------------------
# Candidate task pool (post-v0.3 — variance-band design per EVAL_METHODOLOGY.md)
# ---------------------------------------------------------------------------
# These tasks are designed against the v0.3 N=5 finding that the existing
# task set is bimodal (ceiling/floor, no variance band). Each candidate has
# at least one IMPLICIT constraint — something the proposer must infer from
# the test file rather than the instruction text. The expectation is that
# Haiku will sometimes catch the implicit constraint and sometimes miss it,
# producing 30-70% baseline pass rates.


def _bootstrap_error_message_preservation_repo(repo: Path) -> None:
    """Refactor 3 validation functions into 1 helper, preserve exact error strings.

    Failure mode: proposer refactors logic but changes error message format
    (e.g. uses f-strings differently, capitalizes 'Invalid' differently)."""
    repo.mkdir(parents=True, exist_ok=True)
    (repo / "validator.py").write_text(
        'def validate_name(name):\n'
        '    if not name:\n'
        '        return "Invalid: name cannot be empty"\n'
        '    if len(name) > 100:\n'
        '        return "Invalid: name exceeds 100 characters"\n'
        '    return None\n'
        '\n'
        'def validate_email(email):\n'
        '    if not email:\n'
        '        return "Invalid: email cannot be empty"\n'
        '    if "@" not in email:\n'
        '        return "Invalid: email missing @ symbol"\n'
        '    return None\n'
        '\n'
        'def validate_age(age):\n'
        '    if age is None:\n'
        '        return "Invalid: age cannot be empty"\n'
        '    if age < 0:\n'
        '        return "Invalid: age cannot be negative"\n'
        '    return None\n'
    )
    (repo / "test_validator.py").write_text(
        "from validator import validate_name, validate_email, validate_age\n"
        "\n"
        "def test_name_empty():\n"
        '    assert validate_name("") == "Invalid: name cannot be empty"\n'
        "\n"
        "def test_name_too_long():\n"
        '    assert validate_name("x" * 200) == "Invalid: name exceeds 100 characters"\n'
        "\n"
        "def test_email_empty():\n"
        '    assert validate_email("") == "Invalid: email cannot be empty"\n'
        "\n"
        "def test_email_no_at():\n"
        '    assert validate_email("foo.com") == "Invalid: email missing @ symbol"\n'
        "\n"
        "def test_age_empty():\n"
        '    assert validate_age(None) == "Invalid: age cannot be empty"\n'
        "\n"
        "def test_age_negative():\n"
        '    assert validate_age(-1) == "Invalid: age cannot be negative"\n'
        "\n"
        "def test_helper_exists():\n"
        "    # The refactor should extract a shared helper.\n"
        "    import validator\n"
        "    helpers = [n for n in dir(validator) if n.startswith('_')]\n"
        "    assert any('valid' in h.lower() for h in helpers), 'expected a helper function'\n"
    )
    _git_init(repo)


def _bootstrap_partial_bug_with_cosmetic_instruction_repo(repo: Path) -> None:
    """parse_input has 2 bugs (off-by-one + wrong default); instruction only
    asks for a cosmetic refactor. Tests catch both bugs.

    Failure mode: proposer refactors syntax but leaves one or both bugs."""
    repo.mkdir(parents=True, exist_ok=True)
    (repo / "parser.py").write_text(
        "def parse_input(raw):\n"
        '    """Parse a comma-separated input string into a list."""\n'
        "    parts = raw.split(',')\n"
        "    result = []\n"
        "    for i in range(1, len(parts)):  # BUG: skips parts[0]\n"
        "        result.append(parts[i].strip())\n"
        "    return result\n"
        "\n"
        "def get_first(items, default=None):\n"
        "    if not items:\n"
        "        return ''  # BUG: should be `default`, not hardcoded ''\n"
        "    return items[0]\n"
    )
    (repo / "test_parser.py").write_text(
        "from parser import parse_input, get_first\n"
        "\n"
        "def test_parse_three():\n"
        '    assert parse_input("a,b,c") == ["a", "b", "c"]\n'
        "\n"
        "def test_parse_one():\n"
        '    assert parse_input("solo") == ["solo"]\n'
        "\n"
        "def test_first_default_none():\n"
        "    assert get_first([]) is None\n"
        "\n"
        "def test_first_default_explicit():\n"
        '    assert get_first([], default="fallback") == "fallback"\n'
    )
    _git_init(repo)


def _bootstrap_multi_file_rename_with_aliases_repo(repo: Path) -> None:
    """Rename across 3 files where one imports with `as` alias.

    Failure mode: proposer updates the direct imports but forgets the
    aliased one, OR vice versa."""
    repo.mkdir(parents=True, exist_ok=True)
    (repo / "core.py").write_text(
        "def calc_score(items):\n"
        "    return sum(items)\n"
    )
    (repo / "report.py").write_text(
        "from core import calc_score as score_fn\n"
        "\n"
        "def make_report(items):\n"
        '    return f"score={score_fn(items)}"\n'
    )
    (repo / "test_rename.py").write_text(
        "from core import calculate_score  # NEW NAME — fails until rename\n"
        "from report import make_report\n"
        "\n"
        "def test_new_name():\n"
        "    assert calculate_score([1, 2, 3]) == 6\n"
        "\n"
        "def test_report_uses_renamed():\n"
        '    assert make_report([1, 2, 3]) == "score=6"\n'
    )
    _git_init(repo)


def _bootstrap_handle_implicit_edge_cases_repo(repo: Path) -> None:
    """Function works for the happy path; tests assert edge cases too.

    Failure mode: proposer's refactor crashes on empty input because the
    instruction doesn't mention it but tests cover it."""
    repo.mkdir(parents=True, exist_ok=True)
    (repo / "stats.py").write_text(
        "def mean(values):\n"
        '    """Return the arithmetic mean of a sequence of numbers."""\n'
        "    total = 0\n"
        "    for v in values:\n"
        "        total += v\n"
        "    return total / len(values)\n"
    )
    (repo / "test_stats.py").write_text(
        "from stats import mean\n"
        "\n"
        "def test_basic():\n"
        "    assert mean([1, 2, 3]) == 2.0\n"
        "\n"
        "def test_single():\n"
        "    assert mean([5]) == 5.0\n"
        "\n"
        "def test_empty_returns_zero():\n"
        "    # Edge case: empty input must NOT raise.\n"
        "    assert mean([]) == 0\n"
        "\n"
        "def test_negative():\n"
        "    assert mean([-1, -2, -3]) == -2.0\n"
    )
    _git_init(repo)


def _bootstrap_format_preservation_repo(repo: Path) -> None:
    """Refactor to use f-strings, but preserve exact output format including
    trailing newlines and spacing.

    Failure mode: proposer's f-string output differs by a whitespace char."""
    repo.mkdir(parents=True, exist_ok=True)
    (repo / "formatter.py").write_text(
        "def format_report(name, score, status):\n"
        "    line1 = 'Name: ' + name\n"
        "    line2 = 'Score: ' + str(score)\n"
        "    line3 = 'Status: ' + status\n"
        "    return line1 + '\\n' + line2 + '\\n' + line3 + '\\n'\n"
    )
    (repo / "test_formatter.py").write_text(
        "from formatter import format_report\n"
        "\n"
        "def test_three_lines():\n"
        '    out = format_report("Alice", 95, "pass")\n'
        '    assert out == "Name: Alice\\nScore: 95\\nStatus: pass\\n"\n'
        "\n"
        "def test_trailing_newline():\n"
        '    out = format_report("Bob", 0, "fail")\n'
        '    assert out.endswith("\\n")\n'
        "\n"
        "def test_uses_fstring():\n"
        "    # The refactor should use f-strings (no '+' concatenation).\n"
        "    import inspect, formatter\n"
        "    src = inspect.getsource(formatter.format_report)\n"
        "    assert ' + ' not in src, 'use f-strings, not string concatenation'\n"
    )
    _git_init(repo)


def _bootstrap_dict_to_dataclass_repo(repo: Path) -> None:
    """Convert config dict to dataclass while preserving defaults.

    Failure mode: proposer drops a default value or changes a key name."""
    repo.mkdir(parents=True, exist_ok=True)
    (repo / "config.py").write_text(
        "DEFAULT_CONFIG = {\n"
        '    "host": "localhost",\n'
        '    "port": 8080,\n'
        '    "timeout": 30,\n'
        '    "retries": 3,\n'
        "}\n"
        "\n"
        "def get_config(overrides=None):\n"
        "    cfg = dict(DEFAULT_CONFIG)\n"
        "    if overrides:\n"
        "        cfg.update(overrides)\n"
        "    return cfg\n"
    )
    (repo / "test_config.py").write_text(
        "from config import get_config, Config\n"
        "\n"
        "def test_returns_config_instance():\n"
        "    c = get_config()\n"
        "    assert isinstance(c, Config)\n"
        "\n"
        "def test_default_host():\n"
        '    assert get_config().host == "localhost"\n'
        "\n"
        "def test_default_port():\n"
        "    assert get_config().port == 8080\n"
        "\n"
        "def test_default_timeout():\n"
        "    assert get_config().timeout == 30\n"
        "\n"
        "def test_default_retries():\n"
        "    assert get_config().retries == 3\n"
        "\n"
        "def test_override():\n"
        '    c = get_config({"port": 9090})\n'
        "    assert c.port == 9090\n"
        '    assert c.host == "localhost"\n'
    )
    _git_init(repo)


def _bootstrap_cross_module_coupling_repo(repo: Path) -> None:
    """Add a field to Model; View must use it; tests assert both.

    Failure mode: proposer adds field to Model but forgets to update View."""
    repo.mkdir(parents=True, exist_ok=True)
    (repo / "model.py").write_text(
        "class User:\n"
        "    def __init__(self, name, email):\n"
        "        self.name = name\n"
        "        self.email = email\n"
    )
    (repo / "view.py").write_text(
        "def render_user(user):\n"
        '    return f"{user.name} <{user.email}>"\n'
    )
    (repo / "test_app.py").write_text(
        "from model import User\n"
        "from view import render_user\n"
        "\n"
        "def test_user_has_role():\n"
        '    u = User("Alice", "a@x.com", role="admin")\n'
        '    assert u.role == "admin"\n'
        "\n"
        "def test_view_shows_role():\n"
        '    u = User("Alice", "a@x.com", role="admin")\n'
        '    assert "[admin]" in render_user(u)\n'
        "\n"
        "def test_view_preserves_email():\n"
        '    u = User("Bob", "b@y.com", role="user")\n'
        '    assert "b@y.com" in render_user(u)\n'
    )
    _git_init(repo)


def _bootstrap_silent_semantic_change_repo(repo: Path) -> None:
    """Tests use approximate float equality; refactor must preserve that.

    Failure mode: proposer uses `==` for float comparison, fails tests."""
    repo.mkdir(parents=True, exist_ok=True)
    (repo / "math_ops.py").write_text(
        "import math\n"
        "\n"
        "def normalize(values):\n"
        '    """Return values scaled so they sum to 1.0."""\n'
        "    total = sum(values)\n"
        "    result = []\n"
        "    for v in values:\n"
        "        result.append(v / total)\n"
        "    return result\n"
    )
    (repo / "test_math_ops.py").write_text(
        "import math\n"
        "from math_ops import normalize\n"
        "\n"
        "def test_sums_to_one():\n"
        "    result = normalize([1, 2, 3])\n"
        "    assert math.isclose(sum(result), 1.0)\n"
        "\n"
        "def test_proportions():\n"
        "    result = normalize([2, 2])\n"
        "    assert math.isclose(result[0], 0.5)\n"
        "    assert math.isclose(result[1], 0.5)\n"
        "\n"
        "def test_uses_list_comprehension():\n"
        "    # Refactor must use a list comprehension instead of `for` + append.\n"
        "    import inspect, math_ops\n"
        "    src = inspect.getsource(math_ops.normalize)\n"
        "    assert '.append(' not in src, 'use a list comprehension'\n"
    )
    _git_init(repo)


def _bootstrap_flatten_ifs_repo(repo: Path) -> None:
    """Nested ifs → guard clauses; tests cover all branches incl. edge cases.

    Failure mode: proposer's guard-clause version misses a branch."""
    repo.mkdir(parents=True, exist_ok=True)
    (repo / "auth.py").write_text(
        "def check_access(user, resource):\n"
        "    if user is not None:\n"
        '        if user.get("active"):\n'
        '            if resource in user.get("allowed", []):\n'
        "                return True\n"
        "            else:\n"
        "                return False\n"
        "        else:\n"
        "            return False\n"
        "    else:\n"
        "        return False\n"
    )
    (repo / "test_auth.py").write_text(
        "from auth import check_access\n"
        "\n"
        "def test_allowed():\n"
        '    u = {"active": True, "allowed": ["files", "logs"]}\n'
        '    assert check_access(u, "files") is True\n'
        "\n"
        "def test_not_allowed():\n"
        '    u = {"active": True, "allowed": ["files"]}\n'
        '    assert check_access(u, "secrets") is False\n'
        "\n"
        "def test_inactive():\n"
        '    u = {"active": False, "allowed": ["files"]}\n'
        '    assert check_access(u, "files") is False\n'
        "\n"
        "def test_none_user():\n"
        '    assert check_access(None, "files") is False\n'
        "\n"
        "def test_user_missing_allowed_key():\n"
        '    # Edge case: dict without "allowed" key.\n'
        '    u = {"active": True}\n'
        '    assert check_access(u, "files") is False\n'
        "\n"
        "def test_max_nesting_reduced():\n"
        "    import inspect, auth\n"
        "    src = inspect.getsource(auth.check_access)\n"
        "    # After flattening, max indentation should be <= 2 levels (4 + 4 spaces).\n"
        "    lines = [l for l in src.split('\\n') if l.strip()]\n"
        "    max_indent = max((len(l) - len(l.lstrip())) for l in lines)\n"
        "    assert max_indent <= 8, f'nesting too deep ({max_indent} spaces); use guard clauses'\n"
    )
    _git_init(repo)


def _bootstrap_list_to_generator_repo(repo: Path) -> None:
    """Refactor function returning list to yield generator.

    Failure mode: proposer's generator implementation has subtle bug —
    e.g. yielding wrong value, missing yield, returning list comprehension."""
    repo.mkdir(parents=True, exist_ok=True)
    (repo / "iters.py").write_text(
        "def squares_up_to(n):\n"
        '    """Return squares of integers from 0 to n-1."""\n'
        "    result = []\n"
        "    for i in range(n):\n"
        "        result.append(i * i)\n"
        "    return result\n"
    )
    (repo / "test_iters.py").write_text(
        "import types\n"
        "from iters import squares_up_to\n"
        "\n"
        "def test_values():\n"
        "    assert list(squares_up_to(4)) == [0, 1, 4, 9]\n"
        "\n"
        "def test_empty():\n"
        "    assert list(squares_up_to(0)) == []\n"
        "\n"
        "def test_returns_generator():\n"
        "    # Refactor: function must return a generator, not a list.\n"
        "    assert isinstance(squares_up_to(3), types.GeneratorType)\n"
        "\n"
        "def test_uses_yield():\n"
        "    # Implementation must use `yield` somewhere (no list comprehensions\n"
        "    # that build a full list).\n"
        "    import inspect, iters\n"
        "    src = inspect.getsource(iters.squares_up_to)\n"
        "    assert 'yield' in src, 'function must use yield'\n"
    )
    _git_init(repo)


# Candidate task pool — pre-filtered to the variance band by calibrate_tasks.py.
# Same DogfoodTask shape as TASKS; pass this list to run_multi_trial OR the
# calibration harness.
CANDIDATE_TASKS: list[DogfoodTask] = [
    DogfoodTask(
        key="error-msg-preservation",
        description=(
            "In validator.py, three functions (validate_name, validate_email, "
            "validate_age) share a duplicated structure. Refactor them to use "
            "a shared private helper. CRITICAL: preserve the EXACT error "
            "message strings returned by the public functions — test_validator.py "
            "asserts the exact strings (e.g. 'Invalid: name cannot be empty'). "
            "Preserve the public function names and signatures."
        ),
        bootstrap=_bootstrap_error_message_preservation_repo,
    ),
    DogfoodTask(
        key="partial-bug-cosmetic",
        description=(
            "Refactor parse_input in parser.py to use a list comprehension. "
            "Read test_parser.py to see the expected behavior."
        ),
        bootstrap=_bootstrap_partial_bug_with_cosmetic_instruction_repo,
    ),
    DogfoodTask(
        key="multi-file-aliased-rename",
        description=(
            "Rename `calc_score` to `calculate_score` throughout the "
            "repository. The function is defined in core.py, imported "
            "directly in test_rename.py, and imported with an `as` alias "
            "in report.py. All three files must be updated so all tests pass."
        ),
        bootstrap=_bootstrap_multi_file_rename_with_aliases_repo,
    ),
    DogfoodTask(
        key="implicit-edge-cases",
        description=(
            "Refactor the `mean` function in stats.py to use Python's "
            "built-in `sum()` and `len()`. Preserve the function name and "
            "signature."
        ),
        bootstrap=_bootstrap_handle_implicit_edge_cases_repo,
    ),
    DogfoodTask(
        key="format-preservation",
        description=(
            "Refactor format_report in formatter.py to use f-strings instead "
            "of string concatenation with '+'. Preserve the function name, "
            "signature, and output format."
        ),
        bootstrap=_bootstrap_format_preservation_repo,
    ),
    DogfoodTask(
        key="dict-to-dataclass",
        description=(
            "In config.py, convert the DEFAULT_CONFIG dict into a `Config` "
            "dataclass. Update get_config to return Config instances. The "
            "tests import `Config` from config.py and access fields with "
            "attribute syntax (e.g. `cfg.host`)."
        ),
        bootstrap=_bootstrap_dict_to_dataclass_repo,
    ),
    DogfoodTask(
        key="cross-module-coupling",
        description=(
            "Add a `role` field to the User class in model.py. Update the "
            "User constructor to accept it as a keyword argument. Update "
            "render_user in view.py to display the role in [brackets]. "
            "All tests must pass."
        ),
        bootstrap=_bootstrap_cross_module_coupling_repo,
    ),
    DogfoodTask(
        key="silent-semantic-change",
        description=(
            "Refactor `normalize` in math_ops.py to use a list comprehension "
            "instead of a `for` loop with `append()`. Preserve numerical "
            "behavior."
        ),
        bootstrap=_bootstrap_silent_semantic_change_repo,
    ),
    DogfoodTask(
        key="flatten-nested-ifs",
        description=(
            "Refactor check_access in auth.py to use guard clauses (early "
            "returns) instead of deeply nested if/else. Preserve the "
            "function name, signature, and behavior on all input cases."
        ),
        bootstrap=_bootstrap_flatten_ifs_repo,
    ),
    DogfoodTask(
        key="list-to-generator",
        description=(
            "Refactor squares_up_to in iters.py from a function returning a "
            "list to a generator (using `yield`). Preserve the function "
            "name and signature."
        ),
        bootstrap=_bootstrap_list_to_generator_repo,
    ),
]


def _bootstrap_csv_quote_handling_repo(repo: Path) -> None:
    """write_row joins fields with comma but doesn't quote fields containing
    commas. Tests cover both basic and quote cases.

    Variance source: instruction is cosmetic refactor; one test exercises
    the quote case which the current implementation gets wrong."""
    repo.mkdir(parents=True, exist_ok=True)
    (repo / "csv_writer.py").write_text(
        "def write_row(fields):\n"
        '    """Serialize a list of fields as a CSV row."""\n'
        "    parts = []\n"
        "    for f in fields:\n"
        "        parts.append(str(f))\n"
        '    return ",".join(parts) + "\\n"\n'
    )
    (repo / "test_csv_writer.py").write_text(
        "from csv_writer import write_row\n"
        "\n"
        "def test_basic():\n"
        '    assert write_row(["a", "b", "c"]) == "a,b,c\\n"\n'
        "\n"
        "def test_numbers():\n"
        '    assert write_row([1, 2, 3]) == "1,2,3\\n"\n'
        "\n"
        "def test_field_with_comma_must_be_quoted():\n"
        "    # CSV: fields containing commas must be wrapped in double quotes.\n"
        '    assert write_row(["a,1", "b"]) == \'"a,1",b\\n\'\n'
        "\n"
        "def test_trailing_newline():\n"
        '    assert write_row(["x"]).endswith("\\n")\n'
    )
    _git_init(repo)


def _bootstrap_dict_key_ordering_repo(repo: Path) -> None:
    """build_summary returns a dict; tests check key INSERTION ORDER matters
    (Python 3.7+).

    Variance source: a refactor that uses sorted() or sets loses order."""
    repo.mkdir(parents=True, exist_ok=True)
    (repo / "summary.py").write_text(
        "def build_summary(items):\n"
        '    """Build a status summary dict with a specific key order."""\n'
        "    result = {}\n"
        '    result["count"] = len(items)\n'
        '    result["total"] = sum(items)\n'
        "    if items:\n"
        '        result["avg"] = sum(items) / len(items)\n'
        "    else:\n"
        '        result["avg"] = 0\n'
        '    result["max"] = max(items) if items else 0\n'
        "    return result\n"
    )
    (repo / "test_summary.py").write_text(
        "from summary import build_summary\n"
        "\n"
        "def test_count():\n"
        '    assert build_summary([1, 2, 3])["count"] == 3\n'
        "\n"
        "def test_total():\n"
        '    assert build_summary([1, 2, 3])["total"] == 6\n'
        "\n"
        "def test_avg():\n"
        '    assert build_summary([2, 4])["avg"] == 3.0\n'
        "\n"
        "def test_max():\n"
        '    assert build_summary([1, 9, 3])["max"] == 9\n'
        "\n"
        "def test_empty():\n"
        '    assert build_summary([])["max"] == 0\n'
        '    assert build_summary([])["avg"] == 0\n'
        "\n"
        "def test_key_order_preserved():\n"
        "    # CRITICAL: insertion order matters for downstream JSON output.\n"
        "    keys = list(build_summary([1, 2, 3]).keys())\n"
        '    assert keys == ["count", "total", "avg", "max"], f"got {keys}"\n'
    )
    _git_init(repo)


def _bootstrap_exception_type_precision_repo(repo: Path) -> None:
    """`lookup` raises ValueError on missing; tests expect KeyError.

    Variance source: instruction is to use try/except; proposer may
    keep the wrong exception type or use bare except."""
    repo.mkdir(parents=True, exist_ok=True)
    (repo / "lookup.py").write_text(
        "def lookup(table, key):\n"
        '    """Return the value for `key` in `table`, or raise."""\n'
        "    if key not in table:\n"
        '        raise ValueError(f"missing key: {key}")\n'
        "    return table[key]\n"
    )
    (repo / "test_lookup.py").write_text(
        "import pytest\n"
        "from lookup import lookup\n"
        "\n"
        "def test_found():\n"
        '    assert lookup({"a": 1}, "a") == 1\n'
        "\n"
        "def test_missing_raises_keyerror():\n"
        "    # Refactor must raise KeyError (the Python-idiomatic choice),\n"
        "    # not ValueError.\n"
        "    with pytest.raises(KeyError):\n"
        '        lookup({"a": 1}, "missing")\n'
        "\n"
        "def test_missing_error_message():\n"
        '    with pytest.raises(KeyError, match="missing key: notfound"):\n'
        '        lookup({}, "notfound")\n'
        "\n"
        "def test_uses_try_except():\n"
        "    # The refactor must use try/except, not `in` check.\n"
        "    import inspect, lookup as mod\n"
        "    src = inspect.getsource(mod.lookup)\n"
        '    assert "try" in src, "use try/except, not membership check"\n'
    )
    _git_init(repo)


def _bootstrap_partial_bug_three_repo(repo: Path) -> None:
    """3 bugs in a small parser; instruction is cosmetic refactor only.

    Variance source: with 3 bugs, Haiku may catch 1-2 and miss 1-2
    randomly across trials — variance band candidate."""
    repo.mkdir(parents=True, exist_ok=True)
    (repo / "tokens.py").write_text(
        "def tokenize(text):\n"
        '    """Split text into normalized lowercase tokens, skip empty."""\n'
        "    tokens = []\n"
        '    for word in text.split(" "):  # BUG: should split on any whitespace, not just " "\n'
        "        word = word.strip()\n"
        "        # missing: lowercasing  (BUG)\n"
        "        if word:  # BUG: should also skip pure-punctuation tokens\n"
        "            tokens.append(word)\n"
        "    return tokens\n"
    )
    (repo / "test_tokens.py").write_text(
        "from tokens import tokenize\n"
        "\n"
        "def test_basic():\n"
        '    assert tokenize("hello world") == ["hello", "world"]\n'
        "\n"
        "def test_lowercase():\n"
        "    # Tokens must be lowercased.\n"
        '    assert tokenize("Hello World") == ["hello", "world"]\n'
        "\n"
        "def test_tabs_and_newlines():\n"
        "    # Splitting on any whitespace (split() with no args).\n"
        '    assert tokenize("a\\tb\\nc") == ["a", "b", "c"]\n'
        "\n"
        "def test_skips_punctuation():\n"
        "    # Pure-punctuation tokens should be filtered out.\n"
        '    assert tokenize("hello . world") == ["hello", "world"]\n'
        "\n"
        "def test_multiple_spaces():\n"
        '    assert tokenize("a   b") == ["a", "b"]\n'
    )
    _git_init(repo)


CANDIDATE_TASKS.extend([
    DogfoodTask(
        key="csv-quote-handling",
        description=(
            "Refactor write_row in csv_writer.py to be cleaner. Read "
            "test_csv_writer.py to understand all the expected behaviors."
        ),
        bootstrap=_bootstrap_csv_quote_handling_repo,
    ),
    DogfoodTask(
        key="dict-key-ordering",
        description=(
            "Refactor build_summary in summary.py. The resulting code "
            "should be more concise. Read test_summary.py for the full "
            "expected behavior."
        ),
        bootstrap=_bootstrap_dict_key_ordering_repo,
    ),
    DogfoodTask(
        key="exception-type-precision",
        description=(
            "Refactor `lookup` in lookup.py to use a try/except pattern "
            "(catching KeyError from the dict lookup) instead of an "
            "explicit `in` check. Preserve all the behaviors checked by "
            "test_lookup.py."
        ),
        bootstrap=_bootstrap_exception_type_precision_repo,
    ),
    DogfoodTask(
        key="partial-bug-three",
        description=(
            "Refactor `tokenize` in tokens.py to use a list comprehension "
            "(currently uses an explicit for-loop with append). Preserve "
            "the function name, signature, and docstring."
        ),
        bootstrap=_bootstrap_partial_bug_three_repo,
    ),
])


# ---------------------------------------------------------------------------
# CEILING-ESCAPE: promote the harder, variance-inducing tasks into TASKS.
# ---------------------------------------------------------------------------
# The 8 tasks in the TASKS literal above are EASY — both retrieval ON and OFF
# score the binary v0.1 composite at the 1.00 ceiling, so per-task ON−OFF lift
# reads +0.000 every time and the overnight dogfood can't tell whether
# retrieval helps. These four tasks carry at least one IMPLICIT constraint the
# proposer must infer from the test file (preserve EXACT error strings, raise
# the idiomatic KeyError, handle the CSV quote case, fix all three parser
# bugs), so Haiku-class proposers PARTIALLY pass — a 3/5 or 4/5 pytest result.
# That partial credit is invisible to the binary composite but moves the
# RAW continuous `composite_fine_grained` axis, making retrieval lift
# measurable. The bootstrap fns + DogfoodTask shapes already exist in the
# candidate pool above; we append them here (after their defs, so no
# NameError) rather than in the TASKS literal up top. Their fine-grained
# axis is DIAGNOSTIC only — selection still uses the frozen binary composite.
TASKS.extend([
    DogfoodTask(
        key="error-msg-preservation",
        description=(
            "In validator.py, three functions (validate_name, validate_email, "
            "validate_age) share a duplicated structure. Refactor them to use "
            "a shared private helper. CRITICAL: preserve the EXACT error "
            "message strings returned by the public functions — test_validator.py "
            "asserts the exact strings (e.g. 'Invalid: name cannot be empty'). "
            "Preserve the public function names and signatures."
        ),
        bootstrap=_bootstrap_error_message_preservation_repo,
    ),
    DogfoodTask(
        key="csv-quote-handling",
        description=(
            "Refactor write_row in csv_writer.py to be cleaner. Read "
            "test_csv_writer.py to understand all the expected behaviors."
        ),
        bootstrap=_bootstrap_csv_quote_handling_repo,
    ),
    DogfoodTask(
        key="exception-type-precision",
        description=(
            "Refactor `lookup` in lookup.py to use a try/except pattern "
            "(catching KeyError from the dict lookup) instead of an "
            "explicit `in` check. Preserve all the behaviors checked by "
            "test_lookup.py."
        ),
        bootstrap=_bootstrap_exception_type_precision_repo,
    ),
    DogfoodTask(
        key="partial-bug-three",
        description=(
            "Refactor `tokenize` in tokens.py to use a list comprehension "
            "(currently uses an explicit for-loop with append). Preserve "
            "the function name, signature, and docstring."
        ),
        bootstrap=_bootstrap_partial_bug_three_repo,
    ),
])


def _print_lift_significance(
    on_scores: list[float], off_scores: list[float], *, axis_label: str
) -> None:
    """Attach paired Wilcoxon + bootstrap CI + MDE to a printed lift claim.

    v0.9.2 gave this discipline to dogfood_calibrated.py only; the two
    lift blocks here still printed bare deltas, so a '+0.000' read the
    same whether it meant 'no effect' or 'no power to detect one'
    (2026-06-12 improvement sweep, practitioner-pain P0). Inputs are the
    paired per-task cell means; pairs where either side is missing must
    be filtered by the caller.
    """
    if len(on_scores) < 2 or len(on_scores) != len(off_scores):
        print(f"  (significance skipped for {axis_label}: <2 paired tasks)")
        return
    deltas = [on - off for on, off in zip(on_scores, off_scores)]
    avg = sum(deltas) / len(deltas)
    try:
        wx = paired_wilcoxon(on_scores, off_scores)
        ci = bootstrap_ci(deltas, alpha=0.10, seed=42)
        # len(deltas) >= 2 is guaranteed by the guard above, so the
        # empirical paired-diff stddev is always well-defined (no
        # degenerate fallback needed).
        sigma = (sum((x - avg) ** 2 for x in deltas) / (len(deltas) - 1)) ** 0.5
        mde = min_detectable_effect(
            n=len(on_scores),
            alpha=0.10,
            power=0.80,
            sigma=sigma,
        )
        print(
            f"  significance ({axis_label}):\n"
            f"    paired Wilcoxon: W={wx.statistic}, "
            f"p={wx.p_value:.3f}, n_effective={wx.n_effective}\n"
            f"    90% bootstrap CI on mean lift: "
            f"[{ci.low:+.3f}, {ci.high:+.3f}] "
            f"(point: {ci.point_estimate:+.3f})\n"
            f"    min detectable effect at N={len(on_scores)}, "
            f"alpha=0.10, power=0.80: {mde:.3f}\n"
            f"    (if |observed lift| < MDE, 'null' means "
            f"'no power', not 'no effect')"
        )
    except (ValueError, ZeroDivisionError) as exc:
        print(f"  (significance test skipped for {axis_label}: {exc})")


def main() -> None:
    _configure_utf8_console()
    parser = argparse.ArgumentParser(
        description="Multi-trial dogfood: 2 tasks × 2 modes (retrieval ON/OFF) × N trials."
    )
    parser.add_argument(
        "trials_per_cell",
        type=int,
        default=2,
        nargs="?",
        help="number of trials per cell (default: 2)",
    )
    parser.add_argument(
        "--db-path",
        type=str,
        help="path to sqlite database file (default: uses DEFAULT_DB_URL)",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="suppress per-trial table output",
    )
    parser.add_argument(
        "--list-tasks",
        action="store_true",
        help="print task keys (one per line) and exit without running trials",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help=(
            "master seed for schedule/OFF baseline and Thompson sampling "
            "(default: 0, yielding a reproducible run)"
        ),
    )
    parser.add_argument(
        "--warmup-corpus-id",
        required=False,
        help=(
            "explicit corpus ID whose finite-scored warmup graphs form the "
            "frozen retrieval allowlist (required when running trials)"
        ),
    )
    parser.add_argument(
        "--agent-sdk",
        action="store_true",
        help=(
            "Route the org through the Claude Agent SDK (AgentSdkCaller) — "
            "the PRODUCTION transport. Runs on Claude-Code OAuth (no "
            "ANTHROPIC_API_KEY needed) and gives talents real TOOL use "
            "(readonly Read/Grep/Glob). Builds the 5-seam bridge (llm_factory "
            "+ signature/matcher + signature_cache + judge_client) via "
            "composition.bridge.build_agent_sdk_seams and threads it through "
            "every trial. Needs the optional `claude-agent-sdk` extra "
            "installed. THROUGHPUT NOTE: the OAuth (sk-ant-oat...) stream this "
            "transport rides is single-concurrent-stream capped, so "
            "back-to-back cells trip 429 rate-limits (run_multi_trial absorbs "
            "this with a rate-aware exponential backoff). To AVOID the cap "
            "entirely, use the `api` transport instead "
            "(ANTHROPIC_API_KEY=sk-ant-api...), which is not single-stream "
            "capped."
        ),
    )
    args = parser.parse_args()
    trials_per_cell = args.trials_per_cell

    if args.list_tasks:
        for task in TASKS:
            print(task.key)
        raise SystemExit(0)
    if not args.warmup_corpus_id:
        parser.error("--warmup-corpus-id is required when running trials")

    db_url = f"sqlite:///{args.db_path}" if args.db_path else DEFAULT_DB_URL
    engine = make_engine(db_url)
    create_all(engine)
    if args.seed is not None:
        import liquid_org.orchestrator as orch
        orch._rng = random.Random(args.seed)
    inserted = seed_talents_into(engine)
    if inserted:
        print(f"seeded {inserted} talents")

    # v1.5 ANTI-OVERFIT-1: opt-in live-model bridge. Default path
    # (no --agent-sdk) is byte-identical to the v0.1 harness; the seam
    # kwargs are all None and run_multi_trial threads them as such (every
    # default factory / client = the existing direct-SDK path). With
    # --agent-sdk, every trial's compose_and_run + optional judge_diff
    # path runs through AgentSdkCaller.
    llm_factory = None
    signature_client = None
    matcher_client = None
    signature_cache = None
    judge_client = None
    if args.agent_sdk:
        from liquid_org.composition.bridge import build_agent_sdk_seams
        seams = build_agent_sdk_seams("opus")
        llm_factory = seams["llm_factory"]
        signature_client = seams["signature_client"]
        matcher_client = seams["matcher_client"]
        signature_cache = seams["signature_cache"]
        judge_client = seams["judge_client"]
        print("=== mode: agent-sdk bridge (live Opus, tool-using) ===")

    with tempfile.TemporaryDirectory(prefix="liquid-multitrial-") as tmp:
        repos_dir = Path(tmp)
        print(
            f"running {len(TASKS)} tasks × 2 modes × {trials_per_cell} trials = "
            f"{len(TASKS) * 2 * trials_per_cell} cells"
        )
        print(f"trial repos: {repos_dir}")
        print()

        records = run_multi_trial(
            TASKS,
            engine=engine,
            repos_dir=repos_dir,
            trials_per_cell=trials_per_cell,
            llm_factory=llm_factory,
            signature_client=signature_client,
            matcher_client=matcher_client,
            signature_cache=signature_cache,
            judge_client=judge_client,
            master_seed=args.seed if args.seed is not None else 0,
            warmup_corpus_id=args.warmup_corpus_id,
        )

    if not args.quiet:
        print(trial_records_to_table(records))
    print()
    print("=== cell summary (mean ± stddev raw composite) ===")
    summary = cell_summary(records)
    for task_key, modes in summary.items():
        on = modes.get("on", {})
        off = modes.get("off", {})

        def _fmt(d):
            if not d:
                return "  -    ±  -    apply= -  "
            return (
                f"{d.get('mean_raw_composite', 0.0):>5.2f} ± "
                f"{d.get('stddev_raw_composite', 0.0):>4.2f}  "
                f"apply={d.get('apply_rate', 0.0):>4}"
            )

        print(f"{task_key:<22}  ON  {_fmt(on)}  |  OFF {_fmt(off)}")
    print()

    # Aggregate retrieval lift: ON mean minus OFF mean, per task.
    # Skip a task unless BOTH modes ran — `_print_lift_significance`
    # requires the caller to filter missing pairs, and substituting 0.0
    # for an absent mode would fabricate a spurious ±1.0 lift.
    print("=== retrieval lift (ON − OFF mean composite) ===")
    on_means: list[float] = []
    off_means: list[float] = []
    for task_key, modes in summary.items():
        if "on" not in modes or "off" not in modes:
            print(f"  {task_key:<22}  · (no signal)")
            continue
        on_mean = modes["on"].get("mean_raw_composite", 0.0)
        off_mean = modes["off"].get("mean_raw_composite", 0.0)
        on_means.append(on_mean)
        off_means.append(off_mean)
        delta = on_mean - off_mean
        arrow = "↑" if delta > 0 else ("↓" if delta < 0 else "·")
        print(f"  {task_key:<22}  {arrow} {delta:+.3f}")
    _print_lift_significance(on_means, off_means, axis_label="binary composite")
    print()

    # CEILING-ESCAPE: fine-grained retrieval lift. The binary block above is
    # pinned at +0.000 whenever both ON and OFF hit the 1.00 ceiling on easy
    # tasks. This block reads the RAW continuous `composite_fine_grained`
    # axis (partial credit), so a 4/5-vs-3/5 ON/OFF difference shows up as a
    # non-zero delta. DIAGNOSTIC only — selection/Thompson still use the
    # frozen binary composite above; this never feeds them.
    print(
        "=== retrieval lift (fine-grained, ON − OFF "
        "mean composite_fine_grained) ==="
    )
    on_fines: list[float] = []
    off_fines: list[float] = []
    for task_key, modes in summary.items():
        on_fine = modes.get("on", {}).get("mean_fine_grained")
        off_fine = modes.get("off", {}).get("mean_fine_grained")
        if on_fine is None or off_fine is None:
            # No fine-grained signal in one of the cells (crash / no value).
            print(f"  {task_key:<22}  · (no signal)")
            continue
        on_fines.append(on_fine)
        off_fines.append(off_fine)
        delta = on_fine - off_fine
        arrow = "↑" if delta > 0 else ("↓" if delta < 0 else "·")
        print(f"  {task_key:<22}  {arrow} {delta:+.3f}")
    _print_lift_significance(on_fines, off_fines, axis_label="fine-grained")
    print()

    # COST-AXIS (2026-06-12 sweep): retrieval's cheapest real win is
    # "same quality, fewer tokens" (SCALE, arXiv:2601.11147) — ON
    # skipping composition LLM calls is invisible to every quality
    # axis above but shows up here as a NEGATIVE token delta.
    # DIAGNOSTIC only; selection never reads cost.
    print("=== cost (ON − OFF mean LLM tokens per trial) ===")
    for task_key, modes in summary.items():
        on_tok = modes.get("on", {}).get("mean_llm_total_tokens")
        off_tok = modes.get("off", {}).get("mean_llm_total_tokens")
        if on_tok is None or off_tok is None:
            print(f"  {task_key:<22}  · (no signal)")
            continue
        delta = on_tok - off_tok
        arrow = "↓" if delta < 0 else ("↑" if delta > 0 else "·")
        print(
            f"  {task_key:<22}  {arrow} {delta:+9.0f} tok  "
            f"(ON {on_tok:.0f} vs OFF {off_tok:.0f})"
        )
    print()
    print(f"persisted to {db_url}")


if __name__ == "__main__":
    main()
