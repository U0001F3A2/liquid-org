"""v1.5 ROLLBACK-2 — fresh self-mod worktrees must ignore `.cache/`.

The SignatureCache writes JSON under `.cache/signatures/`. The plaintext
embedding field has been stripped from `SignatureCache.put` (see
`liquid_org/composition/signature.py`), but as a belt-and-suspenders
defense the self-mod harness seeds `info/exclude` in every freshly-cut
worktree so a stray `git add -A` cannot stage `.cache/*` regardless of
what `.gitignore` on `main` happens to say at the moment of fork.

These tests verify both halves of that contract: the file is written to
the right place (worktree gitdir's `info/exclude`, NOT
`worktree/.git/info/exclude` — worktrees have a `.git` FILE, not a
folder), and `git check-ignore` actually treats `.cache/foo.json` as
ignored as a result.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from liquid_org.orchestration.self_mod import _make_worktree


def _init_repo(repo_root: Path) -> None:
    """Build a minimal git repo with a `main` branch and one commit so
    `git worktree add ... main` succeeds. We pin user.{name,email} via
    -c flags rather than `git config` so the test inherits no global
    state (CI runners often lack a global identity)."""
    subprocess.run(
        ["git", "-c", "init.defaultBranch=main", "init", "-q"],
        cwd=repo_root, check=True,
    )
    (repo_root / "README.md").write_text("seed\n", encoding="utf-8")
    subprocess.run(["git", "add", "README.md"], cwd=repo_root, check=True)
    subprocess.run(
        [
            "git",
            "-c", "user.name=test",
            "-c", "user.email=test@example.com",
            "commit", "-q", "-m", "seed",
        ],
        cwd=repo_root, check=True,
    )
    # Ensure the branch is called `main` even on git versions whose
    # init.defaultBranch flag was ignored.
    subprocess.run(
        ["git", "branch", "-M", "main"],
        cwd=repo_root, check=True, capture_output=True,
    )


def _resolve_common_gitdir(worktree: Path) -> Path:
    """Mirror the production resolver. We use `--git-common-dir` rather
    than `--git-dir` because `info/exclude` lives in the SHARED gitdir,
    not the per-worktree one — verified on git 2.43+: writing the marker
    to the per-worktree `info/exclude` is silently ignored by
    `check-ignore`. See the comment in `_make_worktree`."""
    r = subprocess.run(
        ["git", "rev-parse", "--git-common-dir"],
        cwd=worktree, capture_output=True, text=True, check=True,
    )
    gd = Path(r.stdout.strip())
    return gd if gd.is_absolute() else (worktree / gd).resolve()


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    root = tmp_path / "repo"
    root.mkdir()
    _init_repo(root)
    return root


def test_make_worktree_writes_to_info_exclude(repo: Path) -> None:
    """`_make_worktree` MUST write `.cache/` into the shared gitdir's
    `info/exclude` (resolved via `git rev-parse --git-common-dir`).
    The per-worktree gitdir reached via Path(worktree)/".git" would be
    a FILE (worktrees have a `.git` file pointing at the per-worktree
    gitdir under `<repo>/.git/worktrees/<name>/`), and even if we
    correctly followed that file, git reads `info/exclude` only from
    the COMMON dir — writing it under the per-worktree gitdir is a
    no-op."""
    worktree, _branch = _make_worktree("rb2", repo_root=repo)
    try:
        gitdir = _resolve_common_gitdir(worktree)
        exclude = gitdir / "info" / "exclude"
        assert exclude.exists(), f"info/exclude was not created at {exclude}"
        contents = exclude.read_text(encoding="utf-8")
        assert ".cache/" in contents.splitlines(), (
            f"`.cache/` not found in {exclude}; got:\n{contents}"
        )
    finally:
        subprocess.run(
            ["git", "worktree", "remove", "--force", str(worktree)],
            cwd=repo, capture_output=True,
        )


def test_freshly_cut_worktree_ignores_dot_cache(repo: Path) -> None:
    """The end-to-end behavior: `git check-ignore` reports that
    `.cache/foo.json` is ignored inside the worktree. Exit code 0
    means "yes, this path is ignored" — exit code 1 means "no". We
    assert the exit code rather than parsing stdout so the test does
    not depend on git's verbose-output format."""
    worktree, _branch = _make_worktree("rb2", repo_root=repo)
    try:
        result = subprocess.run(
            ["git", "check-ignore", ".cache/foo.json"],
            cwd=worktree, capture_output=True, text=True,
        )
        assert result.returncode == 0, (
            f".cache/foo.json is NOT ignored in fresh worktree {worktree}; "
            f"git check-ignore stdout={result.stdout!r} "
            f"stderr={result.stderr!r}"
        )
    finally:
        subprocess.run(
            ["git", "worktree", "remove", "--force", str(worktree)],
            cwd=repo, capture_output=True,
        )
