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


def _commit_all(repo: Path) -> None:
    subprocess.run(["git", "add", "-A"], cwd=repo, check=True)
    subprocess.run(
        ["git", "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-q", "-m", "init"],
        cwd=repo,
        check=True,
    )


def test_apply_diff_reconstructs_rangeless_hunk_header(tmp_path: Path):
    """LLMs (esp. via the claude-code transport) emit @@ headers with NO
    line ranges, e.g. ``@@ def main():``. Plain ``git apply`` rejects these
    ("No valid patches in input"); the fallback repairs the header by
    locating the hunk's context in the file and recomputing counts.

    Regression for the self-evolve loop's first observed apply=False
    failure (graph a calibration graph, run_multi_trial --quiet task).
    """
    repo = tmp_path / "repo"
    repo.mkdir()
    # 20 filler lines so the hunk's true start (21) differs from a naive 1.
    src = "".join(f"line{i}\n" for i in range(1, 21))
    src += "def main():\n    x = 1\n    return x\n"
    (repo / "m.py").write_text(src)
    _git_init(repo)
    _commit_all(repo)

    rangeless = (
        "--- a/m.py\n"
        "+++ b/m.py\n"
        "@@ def main():\n"
        " def main():\n"
        "     x = 1\n"
        "-    return x\n"
        "+    return x + 1\n"
    )
    ok, msg = apply_diff(rangeless, repo)
    assert ok, f"fallback should reconstruct + apply, got: {msg}"
    assert "reconstructed" in msg
    assert "return x + 1" in (repo / "m.py").read_text()
    assert not (repo / ".liquid_patch.diff").exists()


def test_apply_diff_fast_path_still_used_for_valid_diff(tmp_path: Path):
    """A well-formed diff applies on the fast path (message is plain
    'applied', not the reconstruction path)."""
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "foo.py").write_text("def foo():\n    return 1\n")
    _git_init(repo)
    _commit_all(repo)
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
    assert ok and msg == "applied"
