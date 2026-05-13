"""Grader + AST validator tests.

Known-good refactor: whitespace-only change, all axes pass.
Known-bad refactor: function body deleted, AST node_count_delta spikes,
                    pytest fails.
"""

from __future__ import annotations

from pathlib import Path
from textwrap import dedent

from liquid_org.eval.ast_validator import validate_refactor
from liquid_org.eval.grader import grade_refactor


def test_ast_validator_detects_preserved_signature():
    before = "def add(x, y):\n    return x + y\n"
    after = "def add(x, y):\n    return  x + y  # tidy spacing\n"
    report = validate_refactor(before, after)
    assert report["add"]["function_preserved"] is True
    assert report["add"]["signature_match"] is True
    # body has the same single Return node
    assert report["add"]["node_count_delta"] == 0


def test_ast_validator_detects_body_collapse():
    before = "def add(x, y):\n    if x > 0:\n        return x + y\n    return y\n"
    after = "def add(x, y):\n    pass\n"
    report = validate_refactor(before, after)
    assert report["add"]["function_preserved"] is True
    assert report["add"]["signature_match"] is True
    # before has If + 2 Returns + comparisons; after has only Pass
    assert report["add"]["node_count_delta"] > 0


def test_ast_validator_detects_signature_drift():
    before = "def add(x, y):\n    return x + y\n"
    after = "def add(x, y, z):\n    return x + y + z\n"
    report = validate_refactor(before, after)
    assert report["add"]["function_preserved"] is True
    assert report["add"]["signature_match"] is False


def test_ast_validator_detects_removed_function():
    before = "def add(x, y):\n    return x + y\n"
    after = "# function removed\n"
    report = validate_refactor(before, after)
    assert report["add"]["function_preserved"] is False


def test_grader_known_good_refactor(tmp_path: Path):
    # Project layout: package + one test file. Both should lint + pass.
    (tmp_path / "math_pkg.py").write_text(
        dedent(
            """\
            def add(x, y):
                return x + y
            """
        )
    )
    (tmp_path / "test_math_pkg.py").write_text(
        dedent(
            """\
            from math_pkg import add

            def test_add():
                assert add(2, 3) == 5
            """
        )
    )
    result = grade_refactor(tmp_path)
    assert result.ruff_ok is True
    assert result.pytest_ok is True


def test_grader_known_bad_refactor(tmp_path: Path):
    # Body-collapse refactor: test will fail.
    (tmp_path / "math_pkg.py").write_text(
        dedent(
            """\
            def add(x, y):
                return None  # bug
            """
        )
    )
    (tmp_path / "test_math_pkg.py").write_text(
        dedent(
            """\
            from math_pkg import add

            def test_add():
                assert add(2, 3) == 5
            """
        )
    )
    result = grade_refactor(tmp_path)
    assert result.pytest_ok is False  # bad refactor caught
