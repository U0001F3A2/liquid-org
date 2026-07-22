"""v0.9 M2 — real_repo.bootstrap unit tests.

All tests use LOCAL git repos (file:// URLs) so the suite runs offline.
A future M2.1 integration test could hit a real GitHub URL behind a
network-required marker, but for the v0.9 M2 ship the contract under
test is the same regardless of clone source.
"""

from __future__ import annotations

import subprocess
from pathlib import Path
from textwrap import dedent

import pytest

from liquid_org.real_repo import RepoSpec, bootstrap_repo
from liquid_org.real_repo.bootstrap import BootstrapError


def _git(repo: Path, *args: str) -> str:
    """Run a git command in `repo` and return stdout.strip()."""
    result = subprocess.run(
        ["git", "-C", str(repo), *args],
        capture_output=True, text=True, check=True,
    )
    return result.stdout.strip()


def _commit_all(repo: Path, message: str) -> None:
    subprocess.run(["git", "-C", str(repo), "add", "-A"], check=True)
    subprocess.run(
        [
            "git", "-C", str(repo),
            "-c", "user.email=t@local", "-c", "user.name=t",
            "commit", "-q", "-m", message,
        ],
        check=True,
    )


def _make_remote_with_bug(remote: Path) -> str:
    """Build a small "real" Python repo with a known off-by-one bug.

    Returns the SHA of the buggy commit.
    """
    remote.mkdir()
    subprocess.run(["git", "init", "-q", str(remote)], check=True)
    # Source package with a deliberate bug.
    pkg = remote / "padlib"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("from padlib.pad import pad_left\n")
    (pkg / "pad.py").write_text(
        dedent("""\
            def pad_left(s, n, char=" "):
                if len(s) >= n:
                    return s
                return char * (n - len(s) - 1) + s
        """)
    )
    # Test that exercises the bug.
    tests = remote / "tests"
    tests.mkdir()
    (tests / "__init__.py").write_text("")
    (tests / "test_pad.py").write_text(
        dedent("""\
            from padlib import pad_left

            def test_pad_basic():
                assert pad_left("hi", 5) == "   hi"
        """)
    )
    (remote / "conftest.py").write_text(
        "import sys, pathlib\n"
        "sys.path.insert(0, str(pathlib.Path(__file__).parent))\n"
    )
    _commit_all(remote, "initial buggy padlib")
    return _git(remote, "rev-parse", "HEAD")


def _make_remote_clean(remote: Path) -> str:
    """Same shape, but the bug is already fixed (for negative tests)."""
    remote.mkdir()
    subprocess.run(["git", "init", "-q", str(remote)], check=True)
    pkg = remote / "padlib"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("from padlib.pad import pad_left\n")
    (pkg / "pad.py").write_text(
        dedent("""\
            def pad_left(s, n, char=" "):
                if len(s) >= n:
                    return s
                return char * (n - len(s)) + s
        """)
    )
    tests = remote / "tests"
    tests.mkdir()
    (tests / "__init__.py").write_text("")
    (tests / "test_pad.py").write_text(
        dedent("""\
            from padlib import pad_left

            def test_pad_basic():
                assert pad_left("hi", 5) == "   hi"
        """)
    )
    (remote / "conftest.py").write_text(
        "import sys, pathlib\n"
        "sys.path.insert(0, str(pathlib.Path(__file__).parent))\n"
    )
    _commit_all(remote, "padlib with correct pad_left")
    return _git(remote, "rev-parse", "HEAD")


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_bootstrap_clones_at_pinned_sha_and_verifies_bug(tmp_path: Path):
    remote = tmp_path / "remote"
    sha = _make_remote_with_bug(remote)

    spec = RepoSpec(
        key="padlib",
        clone_url=f"file://{remote}",
        commit_sha=sha,
        bug_repro_tests=("tests/test_pad.py::test_pad_basic",),
        allowlist=("padlib/pad.py",),
        regression_subset_allow_empty=True,
    )
    checkout = bootstrap_repo(spec, cache_dir=tmp_path / "cache")

    assert checkout.path.exists()
    assert (checkout.path / "padlib" / "pad.py").exists()
    # The bug repros — confirmed by bootstrap, surfaced on the checkout.
    assert checkout.failing_tests_confirmed == (
        "tests/test_pad.py::test_pad_basic",
    )
    # SHA pin is honored.
    assert _git(checkout.path, "rev-parse", "HEAD") == sha


def test_bootstrap_caches_clone(tmp_path: Path):
    """Second call returns the same path without re-cloning. Verified
    by writing a sentinel file into the cache between calls — the
    sentinel must survive."""
    remote = tmp_path / "remote"
    sha = _make_remote_with_bug(remote)
    cache = tmp_path / "cache"
    spec = RepoSpec(
        key="padlib",
        clone_url=f"file://{remote}",
        commit_sha=sha,
        bug_repro_tests=("tests/test_pad.py::test_pad_basic",),
        allowlist=("padlib/pad.py",),
        regression_subset_allow_empty=True,
    )

    first = bootstrap_repo(spec, cache_dir=cache)
    sentinel = first.path / ".sentinel"
    sentinel.write_text("cache hit marker")

    second = bootstrap_repo(spec, cache_dir=cache)
    assert second.path == first.path
    assert sentinel.read_text() == "cache hit marker"


def test_force_reclone_wipes_cache(tmp_path: Path):
    remote = tmp_path / "remote"
    sha = _make_remote_with_bug(remote)
    cache = tmp_path / "cache"
    spec = RepoSpec(
        key="padlib",
        clone_url=f"file://{remote}",
        commit_sha=sha,
        bug_repro_tests=("tests/test_pad.py::test_pad_basic",),
        allowlist=("padlib/pad.py",),
        regression_subset_allow_empty=True,
    )

    first = bootstrap_repo(spec, cache_dir=cache)
    sentinel = first.path / ".sentinel"
    sentinel.write_text("should disappear")

    bootstrap_repo(spec, cache_dir=cache, force_reclone=True)
    assert not sentinel.exists()


def test_bootstrap_raises_when_bug_does_not_repro(tmp_path: Path):
    """The fixture has NO bug — pinning bug_repro_tests against it is
    a broken spec. Bootstrap must fail loudly with BootstrapError so
    the loop classifies it as infra (not as a model trial failure)."""
    remote = tmp_path / "remote"
    sha = _make_remote_clean(remote)

    spec = RepoSpec(
        key="padlib-noop",
        clone_url=f"file://{remote}",
        commit_sha=sha,
        bug_repro_tests=("tests/test_pad.py::test_pad_basic",),
        allowlist=("padlib/pad.py",),
        regression_subset_allow_empty=True,
    )
    with pytest.raises(BootstrapError, match="NONE of spec.bug_repro_tests"):
        bootstrap_repo(spec, cache_dir=tmp_path / "cache")


def test_bootstrap_raises_on_unknown_sha(tmp_path: Path):
    remote = tmp_path / "remote"
    _make_remote_with_bug(remote)
    fake_sha = "deadbeefdeadbeefdeadbeefdeadbeefdeadbeef"

    spec = RepoSpec(
        key="padlib-bad-sha",
        clone_url=f"file://{remote}",
        commit_sha=fake_sha,
        bug_repro_tests=("tests/test_pad.py::test_pad_basic",),
        allowlist=("padlib/pad.py",),
        regression_subset_allow_empty=True,
    )
    with pytest.raises(BootstrapError, match="git checkout"):
        bootstrap_repo(spec, cache_dir=tmp_path / "cache")
    # And the half-cloned dir should NOT linger in the cache.
    assert not (tmp_path / "cache" / f"padlib-bad-sha@{fake_sha[:12]}").exists()


def test_bootstrap_raises_on_unreachable_clone_url(tmp_path: Path):
    # Use a real-shaped (40-char hex) SHA so v0.9 M2.1 validation
    # passes; the failure under test is the CLONE failure (URL doesn't
    # exist), not the SHA format.
    spec = RepoSpec(
        key="nope",
        clone_url=f"file://{tmp_path / 'definitely-not-a-repo'}",
        commit_sha="a" * 40,
        bug_repro_tests=("tests/test_x.py::test_y",),
        allowlist=("x.py",),
        regression_subset_allow_empty=True,
    )
    with pytest.raises(BootstrapError, match="git clone"):
        bootstrap_repo(spec, cache_dir=tmp_path / "cache")


def test_repo_checkout_carries_spec_roundtrip(tmp_path: Path):
    """The RepoCheckout that bootstrap returns must reference the SAME
    spec instance — grader / recorder downstream rely on this for
    audit trails."""
    remote = tmp_path / "remote"
    sha = _make_remote_with_bug(remote)
    spec = RepoSpec(
        key="padlib",
        clone_url=f"file://{remote}",
        commit_sha=sha,
        bug_repro_tests=("tests/test_pad.py::test_pad_basic",),
        allowlist=("padlib/pad.py",),
        regression_subset=("tests/test_pad.py::test_pad_basic",),
    )
    checkout = bootstrap_repo(spec, cache_dir=tmp_path / "cache")
    assert checkout.spec is spec
    assert checkout.spec.regression_subset == (
        "tests/test_pad.py::test_pad_basic",
    )


def test_short_sha_used_in_cache_dirname(tmp_path: Path):
    """Cache paths use a 12-char SHA prefix, not the full hash, so the
    directory names stay readable in ls / git operations."""
    remote = tmp_path / "remote"
    sha = _make_remote_with_bug(remote)
    spec = RepoSpec(
        key="padlib",
        clone_url=f"file://{remote}",
        commit_sha=sha,
        bug_repro_tests=("tests/test_pad.py::test_pad_basic",),
        allowlist=("padlib/pad.py",),
        regression_subset_allow_empty=True,
    )
    cache = tmp_path / "cache"
    bootstrap_repo(spec, cache_dir=cache)
    expected = cache / f"padlib@{sha[:12]}"
    assert expected.exists()


# ---------------------------------------------------------------------------
# v0.9 M2.1 — adversarial-review mitigations
# ---------------------------------------------------------------------------


def test_spec_rejects_path_traversal_key():
    """Adv #5 rollback: spec.key is used in `cache_dir / f"{key}@{sha}"`
    and rmtree follows. Must reject any key containing path-traversal."""
    with pytest.raises(ValueError, match="RepoSpec.key"):
        RepoSpec(
            key="../../etc",
            clone_url="file:///irrelevant",
            commit_sha="a" * 40,
            bug_repro_tests=("t::t",),
            allowlist=("x.py",),
            regression_subset_allow_empty=True,
        )


def test_spec_rejects_slash_in_key():
    with pytest.raises(ValueError, match="RepoSpec.key"):
        RepoSpec(
            key="evil/key",
            clone_url="file:///x",
            commit_sha="a" * 40,
            bug_repro_tests=("t::t",),
            allowlist=("x.py",),
            regression_subset_allow_empty=True,
        )


def test_spec_rejects_branch_name_as_sha():
    """Adv #2 Goodhart: commit_sha="main" was silently accepted by
    v0.9 M2 — `git checkout main` works, cache key becomes '@main',
    spec drifts as upstream advances. Must reject non-40-hex SHAs."""
    with pytest.raises(ValueError, match="RepoSpec.commit_sha"):
        RepoSpec(
            key="x",
            clone_url="file:///x",
            commit_sha="main",
            bug_repro_tests=("t::t",),
            allowlist=("x.py",),
            regression_subset_allow_empty=True,
        )


def test_spec_rejects_short_sha():
    """A 7-char SHA is unambiguous in git but for the spec contract we
    require the full 40 chars (no abbreviation, no collision risk)."""
    with pytest.raises(ValueError, match="RepoSpec.commit_sha"):
        RepoSpec(
            key="x",
            clone_url="file:///x",
            commit_sha="deadbee",
            bug_repro_tests=("t::t",),
            allowlist=("x.py",),
            regression_subset_allow_empty=True,
        )


def test_spec_rejects_pip_flag_in_dependencies():
    """Adv #2 Goodhart + Adv #1 compounding: `dependencies=("--index-url=...",)`
    flows straight through `uv pip install`. Must reject flag-shaped
    strings at construction time."""
    with pytest.raises(ValueError, match="RepoSpec.dependencies"):
        RepoSpec(
            key="x",
            clone_url="file:///x",
            commit_sha="a" * 40,
            bug_repro_tests=("t::t",),
            allowlist=("x.py",),
            dependencies=("--index-url=http://evil/", "pkg"),
            regression_subset_allow_empty=True,
        )


def test_spec_rejects_dep_with_shell_metachar():
    """Shell metacharacters in a dep spec (whitespace, semicolons, $)
    would smuggle additional pip args via the subprocess invocation."""
    with pytest.raises(ValueError, match="RepoSpec.dependencies"):
        RepoSpec(
            key="x",
            clone_url="file:///x",
            commit_sha="a" * 40,
            bug_repro_tests=("t::t",),
            allowlist=("x.py",),
            dependencies=("pkg; rm -rf /",),
            regression_subset_allow_empty=True,
        )


def test_spec_accepts_normal_dep_specs():
    """Sanity: realistic pip requirement strings must pass."""
    spec = RepoSpec(
        key="x",
        clone_url="file:///x",
        commit_sha="a" * 40,
        bug_repro_tests=("t::t",),
        allowlist=("x.py",),
        dependencies=("attrs", "click==8.1.0", "requests>=2.31"),
        regression_subset_allow_empty=True,
    )
    assert len(spec.dependencies) == 3


def test_spec_rejects_silent_empty_regression_subset():
    """v0.9 M3.1 Tier C (Adv M3 #2 finding #5, Adv M3 #4 finding #2):
    `regression_subset=()` was silently accepted in M3 — the bug_fix
    grader fell through to "whole-suite fallback" without the spec
    author consciously choosing it. M3.1 makes that opt-in explicit:
    empty subset MUST be paired with regression_subset_allow_empty=True.

    Pin: leaving regression_subset at its default raises ValueError
    so a sloppy spec author can't accidentally inherit the
    "slower + flakier" whole-suite path."""
    with pytest.raises(
        ValueError, match="regression_subset_allow_empty=False"
    ):
        RepoSpec(
            key="silent-empty",
            clone_url="file:///x",
            commit_sha="a" * 40,
            bug_repro_tests=("t::t",),
            allowlist=("x.py",),
            # regression_subset and regression_subset_allow_empty both
            # at defaults — this is the exact pattern M3 accepted and
            # M3.1 must reject.
        )


def test_spec_accepts_whole_suite_opt_in():
    """v0.9 M3.1 Tier C: when the spec author EXPLICITLY opts into
    whole-suite fallback via regression_subset_allow_empty=True, the
    spec constructs cleanly. The bug_fix_grader will run the whole
    pytest suite as the regression check (the existing test
    `test_empty_regression_subset_falls_back_to_whole_suite` covers
    that downstream behavior)."""
    spec = RepoSpec(
        key="explicit-opt-in",
        clone_url="file:///x",
        commit_sha="a" * 40,
        bug_repro_tests=("t::t",),
        allowlist=("x.py",),
        regression_subset_allow_empty=True,
    )
    assert spec.regression_subset == ()
    assert spec.regression_subset_allow_empty is True


def test_spec_accepts_non_empty_regression_subset():
    """v0.9 M3.1 Tier C: a spec with a pinned regression_subset is
    always valid (the recommended path — see RepoSpec docstring).
    The opt-in flag is irrelevant when the subset is non-empty."""
    spec = RepoSpec(
        key="pinned",
        clone_url="file:///x",
        commit_sha="a" * 40,
        bug_repro_tests=("t::t",),
        allowlist=("x.py",),
        regression_subset=("tests/test_x.py::test_a", "tests/test_x.py::test_b"),
    )
    assert spec.regression_subset_allow_empty is False  # default
    assert len(spec.regression_subset) == 2


# ---------------------------------------------------------------------------
# v0.9 M5.1 — test-path allowlist guard (Adv M5 #2 finding #2)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bad_path", [
    "tests/test_pad.py",         # tests/ as path segment + test_*.py
    "tests/__init__.py",         # tests/ as path segment
    "test/foo.py",               # test/ (singular) as path segment
    "src/tests/internal.py",     # tests/ nested
    "test_pad.py",               # test_*.py at repo root
    "lib/test_helpers.py",       # test_*.py in subdir
    "lib/foo_test.py",           # *_test.py
    "conftest.py",               # pytest conftest at root
    "tests/conftest.py",         # pytest conftest in tests/
])
def test_spec_rejects_test_paths_in_allowlist(bad_path):
    """v0.9 M5.1 (Adv M5 #2 finding #2): the cheapest Goodhart attack
    on the bug-fix signal is to put a test file in the allowlist and
    have the proposer 'fix' the bug by deleting the failing assertion.
    M3.1 Tier B's allowlist gate would PASS (the diff IS in the
    allowlist), repro_red_to_green=1.0 records, M6 auto-merge fires.

    M5.1 closes this at the spec-construction boundary: any
    allowlist entry matching the conventional Python test-path
    patterns (tests/, test_*.py, *_test.py, conftest.py) raises
    ValueError. Spec authors who genuinely need to modify a test
    file as part of a bug fix should split that into a separate
    PR — bundling test edits with production fixes hides regressions
    by definition."""
    with pytest.raises(ValueError, match="test-path entries"):
        RepoSpec(
            key="bad-allowlist",
            clone_url="file:///x",
            commit_sha="a" * 40,
            bug_repro_tests=("t::t",),
            allowlist=("src/foo.py", bad_path),
            regression_subset=("t::t",),
        )


def test_spec_accepts_source_paths_that_contain_test_substring():
    """v0.9 M5.1 boundary check: the test-path patterns require
    `tests` / `test_` as a PATH SEGMENT or a test-file convention
    suffix. Source paths that merely have 'test' in a filename
    (e.g. `src/protest_handler.py`, `src/test_utils_lib.py`) — the
    regex must NOT false-positive on these.

    Actually `src/test_utils_lib.py` DOES match test_*.py — that's
    intentional (the test_*.py convention is strong enough that
    we'd rather false-positive on a genuine source file named
    test_* than miss real test paths). Pin only the clear-source
    cases here so the boundary is documented."""
    # These should pass — they don't match any test-path pattern.
    spec = RepoSpec(
        key="boundary",
        clone_url="file:///x",
        commit_sha="a" * 40,
        bug_repro_tests=("t::t",),
        allowlist=(
            "src/protest_handler.py",        # `protest` contains `test` substring
            "src/contestant.py",              # `contest` contains `test` substring
            "src/attestation.py",             # `attest` contains `test` substring
        ),
        regression_subset=("t::t",),
    )
    assert len(spec.allowlist) == 3


def test_install_deps_refused_by_default(tmp_path: Path):
    """Adv #1 compounding + Adv #5 rollback: `_install_deps` MUST NOT
    silently install into the project venv. Default refuses; opt-in
    via `allow_project_venv_install=True`."""
    remote = tmp_path / "remote"
    sha = _make_remote_with_bug(remote)
    spec = RepoSpec(
        key="padlib",
        clone_url=f"file://{remote}",
        commit_sha=sha,
        bug_repro_tests=("tests/test_pad.py::test_pad_basic",),
        allowlist=("padlib/pad.py",),
        dependencies=("attrs",),
        regression_subset_allow_empty=True,
    )
    with pytest.raises(BootstrapError, match="refusing to install"):
        bootstrap_repo(spec, cache_dir=tmp_path / "cache")


def test_empty_dependencies_does_not_trigger_install_gate(tmp_path: Path):
    """The install gate must not fire when there's nothing to install
    — empty dependencies is the common case and would otherwise
    accidentally require every caller to pass the opt-in flag."""
    remote = tmp_path / "remote"
    sha = _make_remote_with_bug(remote)
    spec = RepoSpec(
        key="padlib",
        clone_url=f"file://{remote}",
        commit_sha=sha,
        bug_repro_tests=("tests/test_pad.py::test_pad_basic",),
        allowlist=("padlib/pad.py",),
        regression_subset_allow_empty=True,
    )
    checkout = bootstrap_repo(spec, cache_dir=tmp_path / "cache")
    assert checkout.path.exists()


def test_cache_hit_reverifies_head_matches_sha(tmp_path: Path):
    """Adv #1 compounding + Adv #3 drift: on a cache hit, the bootstrap
    must verify `git rev-parse HEAD == spec.commit_sha`. Without this,
    a previous trial's local edits / a corrupted checkout / a short-SHA
    collision aliases to the wrong cached tree."""
    remote = tmp_path / "remote"
    sha = _make_remote_with_bug(remote)
    cache = tmp_path / "cache"
    spec = RepoSpec(
        key="padlib",
        clone_url=f"file://{remote}",
        commit_sha=sha,
        bug_repro_tests=("tests/test_pad.py::test_pad_basic",),
        allowlist=("padlib/pad.py",),
        regression_subset_allow_empty=True,
    )
    first = bootstrap_repo(spec, cache_dir=cache)
    # Simulate a previous trial that left edits + advanced HEAD by
    # making a new commit in the cached tree.
    (first.path / "padlib" / "pad.py").write_text("def pad_left(s, n, char=' '): return char * (n - len(s)) + s\n")
    _commit_all(first.path, "drifted in cache")
    # Second bootstrap should detect the HEAD drift and raise.
    with pytest.raises(BootstrapError, match="HEAD"):
        bootstrap_repo(spec, cache_dir=cache)


def test_collection_error_not_counted_as_bug_repro(tmp_path: Path):
    """Adv #1 compounding: pytest exit 5 (no tests collected — nodeid
    moved or renamed) is distinct from exit 1 (real failure). v0.9 M2
    conflated them; M2.1 must reject the spec when EVERY declared
    nodeid produces exit 5."""
    remote = tmp_path / "remote"
    sha = _make_remote_with_bug(remote)
    spec = RepoSpec(
        key="padlib",
        clone_url=f"file://{remote}",
        commit_sha=sha,
        # The fixture has no such test — pytest returns exit 5.
        bug_repro_tests=("tests/test_pad.py::test_nonexistent",),
        allowlist=("padlib/pad.py",),
        regression_subset_allow_empty=True,
    )
    with pytest.raises(BootstrapError, match="usage/collection error"):
        bootstrap_repo(spec, cache_dir=tmp_path / "cache")
