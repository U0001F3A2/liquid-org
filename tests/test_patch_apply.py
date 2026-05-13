"""Patch extraction + application tests."""

from __future__ import annotations

import subprocess
from pathlib import Path
from textwrap import dedent

from liquid_org.runtime.patch_apply import apply_diff, extract_diff


def _git_init(repo: Path) -> None:
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    subprocess.run(
        ["git", "-c", "user.email=t@t", "-c", "user.name=t", "config", "commit.gpgsign", "false"],
        cwd=repo,
        check=True,
    )


def test_extract_fenced_diff():
    text = dedent(
        """\
        Here's the patch:

        ```diff
        --- a/foo.py
        +++ b/foo.py
        @@ -1,3 +1,3 @@
        -def foo():
        -    return 1
        +def foo():
        +    return 2
        ```

        That should do it.
        """
    )
    diff = extract_diff(text)
    assert diff is not None
    assert diff.startswith("--- a/foo.py")
    assert "+    return 2" in diff


def test_extract_bare_diff_with_git_header():
    text = dedent(
        """\
        diff --git a/foo.py b/foo.py
        --- a/foo.py
        +++ b/foo.py
        @@ -1 +1 @@
        -old
        +new
        """
    )
    diff = extract_diff(text)
    assert diff is not None
    assert diff.startswith("diff --git")
    assert "+new" in diff


def test_extract_bare_diff_without_git_header():
    text = dedent(
        """\
        --- a/foo.py
        +++ b/foo.py
        @@ -1 +1 @@
        -old
        +new
        """
    )
    diff = extract_diff(text)
    assert diff is not None
    assert diff.startswith("--- a/foo.py")


def test_extract_returns_none_for_prose():
    text = "I think we should refactor this, maybe extract a helper function."
    assert extract_diff(text) is None


def test_extract_prefers_fenced_over_bare():
    """If both exist, the fenced block is more reliable."""
    text = dedent(
        """\
        Some prose with a hint of --- a/foo.py drift, but the real patch is below.

        ```diff
        --- a/foo.py
        +++ b/foo.py
        @@ -1 +1 @@
        -real
        +patch
        ```
        """
    )
    diff = extract_diff(text)
    assert diff is not None
    assert "+patch" in diff


def test_apply_diff_modifies_file(tmp_path: Path):
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "foo.py").write_text("def foo():\n    return 1\n")
    _git_init(repo)
    subprocess.run(["git", "add", "-A"], cwd=repo, check=True)
    subprocess.run(
        ["git", "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-q", "-m", "init"],
        cwd=repo,
        check=True,
    )

    diff = dedent(
        """\
        --- a/foo.py
        +++ b/foo.py
        @@ -1,2 +1,2 @@
         def foo():
        -    return 1
        +    return 2
        """
    )
    ok, msg = apply_diff(diff, repo)
    assert ok, f"apply failed: {msg}"
    assert (repo / "foo.py").read_text() == "def foo():\n    return 2\n"
    # patch file was cleaned up
    assert not (repo / ".liquid_patch.diff").exists()


def test_apply_diff_returns_error_for_malformed_patch(tmp_path: Path):
    repo = tmp_path / "repo"
    repo.mkdir()
    _git_init(repo)
    ok, msg = apply_diff("this is not a diff", repo)
    assert ok is False
    assert msg  # some error message present
    assert not (repo / ".liquid_patch.diff").exists()
