"""Clone + cache + verify a real-repo bug-fix spec.

v0.9 M2 scope: the minimum bootstrap that lets `real_repo_dogfood.py`
(M4) compose against a NON-TOY external repo without re-cloning every
trial. Three responsibilities only:

  1. CLONE at the pinned SHA (or restore from cache)
  2. INSTALL declared deps into the project venv (skip if empty)
  3. VERIFY the bug actually reproduces at this SHA

Per-repo venv isolation, language-agnostic test runners, and remote-
URL auth are M2.1+ work.

Cache layout:

    .claude/real_repo_cache/
        <repo_key>@<short_sha>/      # the cloned tree
        <repo_key>@<short_sha>.log   # bootstrap stdout+stderr
"""

from __future__ import annotations

import os
import shutil
import stat
import subprocess
import sys
from pathlib import Path

from liquid_org.real_repo.spec import RepoCheckout, RepoSpec

DEFAULT_CACHE_DIR = Path(".claude/real_repo_cache")


class BootstrapError(RuntimeError):
    """Raised when bootstrap can't produce a verified checkout.

    Distinct from a TRIAL failure (proposer can't fix the bug) — a
    bootstrap failure means the spec is broken or the environment can't
    clone/install/run. The loop should classify this as `"infra"` (NOT
    a model failure) so the circuit breaker counts it correctly.
    """


def _remove_tree(path: Path) -> None:
    """Remove a cache tree, clearing Git's Windows read-only pack bits.

    Git marks packed object files read-only on Windows. A plain recursive
    delete then leaves a failed clone or force-reclone cache behind,
    turning a recoverable refresh into a permanent cache miss.
    """

    def _clear_readonly_and_retry(operation, target, error) -> None:
        if os.name != "nt" or not isinstance(error, PermissionError):
            raise error
        mode = os.stat(target).st_mode
        if mode & stat.S_IWRITE:
            # Do not turn a genuine ACL or open-handle failure into an
            # apparent success. Only Git's explicit read-only bit is ours
            # to clear.
            raise error
        os.chmod(target, mode | stat.S_IWRITE)
        operation(target)

    shutil.rmtree(path, onexc=_clear_readonly_and_retry)


def _run(
    cmd: list[str],
    cwd: Path | None = None,
    *,
    timeout: int = 120,
    env: dict[str, str] | None = None,
) -> tuple[int, str]:
    """Run a subprocess and return (returncode, combined stdout+stderr).

    `env` (v0.9.1 Security reviewer P1 #4): when provided, the
    subprocess sees ONLY this env (no parent inheritance). Callers
    running anything against an untrusted cloned repo MUST pass
    `safe_subprocess_env()` so operator secrets aren't visible.
    None (default) preserves the legacy parent-env-inherit behavior
    — used for `git clone` etc. where the operator's git config
    is needed for HTTPS auth / proxies.
    """
    result = subprocess.run(
        cmd, cwd=cwd, capture_output=True, text=True, timeout=timeout,
        encoding="utf-8", errors="replace",
        env=env,
    )
    return result.returncode, (result.stdout or "") + (result.stderr or "")


def _clone_at_sha(
    clone_url: str,
    sha: str,
    dest: Path,
) -> str:
    """Clone `clone_url` into `dest` and checkout `sha`. Returns log.

    Uses a two-step clone-then-checkout instead of `git clone --depth=1`
    + `--branch=<sha>` because GitHub doesn't allow direct SHA fetch
    for shallow clones on most repos. The trade-off: we pay for the
    full history on first clone; subsequent trials hit the cache.
    """
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        raise BootstrapError(
            f"clone destination already exists: {dest} "
            f"(caller should have checked cache first)"
        )

    # v0.9.1 (Security reviewer P0 #2): defense-in-depth `-c`
    # overrides + `--` separator so a clone_url that somehow slipped
    # past `validate_clone_url` (typo in the regex, future allowlist
    # widening) can't exec via `ext::sh -c <cmd>` or be re-interpreted
    # as a `--upload-pack=...` flag.
    from liquid_org.security import safe_git_clone_flags
    code, log = _run(
        ["git", *safe_git_clone_flags(), "clone", "--", clone_url, str(dest)],
        timeout=180,
    )
    if code != 0:
        # Don't leave a half-cloned dir on disk for the cache to think
        # is a valid hit.
        if dest.exists():
            _remove_tree(dest)
        raise BootstrapError(
            f"git clone {clone_url} failed (exit {code}):\n{log[-800:]}"
        )

    code, checkout_log = _run(
        ["git", "checkout", sha], cwd=dest, timeout=30,
    )
    log += checkout_log
    if code != 0:
        if dest.exists():
            _remove_tree(dest)
        raise BootstrapError(
            f"git checkout {sha} failed in {dest} (exit {code}):\n"
            f"{checkout_log[-800:]}"
        )
    return log


def _install_deps(
    deps: tuple[str, ...],
    cwd: Path,
    *,
    allow_project_venv_install: bool = False,
) -> str:
    """Install `deps` into the project venv. Returns log. No-op if empty.

    v0.9 M2.1 (Adv #1 + Adv #5): refuses to install by default. Without
    this gate, every spec with non-empty `dependencies` silently
    mutates the project's main venv — after 10 specs the project's own
    304-test suite starts failing intermittently for reasons
    attributable to a leaked transitive dep.

    Caller must opt in with `allow_project_venv_install=True`. M2.1's
    purpose is to defer the install path until per-repo venv isolation
    lands; until then, the only `dependencies` allowed are the empty
    tuple (the deferred kwarg is the explicit "I know what I'm doing"
    signal, NOT a default-on convenience).

    Per-repo venv isolation is the M2.2 work the prior reviewer flagged.
    """
    if not deps:
        return ""
    if not allow_project_venv_install:
        raise BootstrapError(
            f"refusing to install {deps!r} into the project venv. "
            f"v0.9 M2.1 disables the install path by default — without "
            f"per-repo venv isolation (M2.2), every install corrupts "
            f"the live project venv and (over cycles) the project's "
            f"own test suite. To opt in for diagnostic runs, pass "
            f"`allow_project_venv_install=True` to bootstrap_repo. "
            f"To ship a spec with deps, wait for the M2.2 isolation work."
        )
    code, log = _run(
        ["uv", "pip", "install", *deps], cwd=cwd, timeout=180,
    )
    if code != 0:
        raise BootstrapError(
            f"uv pip install {' '.join(deps)} failed (exit {code}):\n"
            f"{log[-800:]}"
        )
    return log


def _verify_repro(
    spec: RepoSpec, repo_dir: Path,
) -> tuple[tuple[str, ...], str]:
    """Run each bug_repro_test under pytest; confirm at least one fails.

    Returns (confirmed_failing_tests, combined_log).

    Raises BootstrapError if NONE of the declared bug-repro tests
    actually fail at this SHA — the spec is either pinned at the wrong
    commit, has stale test nodeids, or describes a bug that's already
    been fixed upstream. Either way the spec can't be trusted to
    measure proposer skill, so we fail loudly here.

    We run each nodeid separately so a partial confirmation still
    produces a useful checkout: if 2/3 declared bugs repro and 1 has
    been silently fixed upstream, the loop runs against the 2 that
    repro and the spec author can update the third.
    """
    # v0.9 M2.1 (Adv #1): pytest exit codes carry MORE information than
    # "zero vs nonzero":
    #   0 = all collected tests passed
    #   1 = at least one test FAILED (real bug repro signal)
    #   2 = user interrupted / internal error
    #   3 = pytest internal error
    #   4 = command-line USAGE error
    #   5 = NO TESTS WERE COLLECTED (the nodeid does not exist)
    # The original v0.9 M2 conflated exit 1 (real failure) with exit 5
    # (test moved / renamed / nodeid is wrong). A spec pinned at an
    # old SHA whose tests have been refactored would "verify" cleanly
    # because exit 5 looked like a failure. The proposer (M3+) could
    # then game this by creating the missing test file and the
    # `repro_red_to_green` axis would flip without actually fixing a
    # bug.
    failing: list[str] = []
    bad_nodeids: list[str] = []  # exit 5: nodeid doesn't exist
    combined_log = ""
    # v0.9.1 (Security reviewer P1 #3+#4): pytest of a freshly-cloned
    # untrusted repo must NOT see operator secrets via inherited env,
    # and must NOT auto-load arbitrary pytest11 plugins from the
    # cloned repo's installed deps.
    from liquid_org.security import safe_subprocess_env
    verify_env = safe_subprocess_env()
    for nodeid in spec.bug_repro_tests:
        code, log = _run(
            [
                sys.executable, "-m", "pytest", "-q", "--tb=short",
                "-p", "no:cacheprovider", "--import-mode=importlib",
                nodeid,
            ],
            cwd=repo_dir, timeout=120, env=verify_env,
        )
        combined_log += f"\n--- pytest {nodeid} (exit {code}) ---\n{log[-400:]}"
        if code == 1:
            failing.append(nodeid)
        elif code in (4, 5):
            # Usage/collection error — the nodeid doesn't resolve to a
            # real test at this SHA. NOT a bug repro; flag for the
            # error message below so the spec author sees what broke.
            bad_nodeids.append(nodeid)
        # exit 0 (test passed) and exits 2/3 (interrupt/internal) are
        # both "didn't reproduce" — neither counts as bug-repro.
    if not failing:
        bad_msg = (
            f" {len(bad_nodeids)} nodeids returned pytest exit 4/5 "
            f"(usage/collection error — test moved or renamed): "
            f"{bad_nodeids!r}."
            if bad_nodeids else ""
        )
        raise BootstrapError(
            f"NONE of spec.bug_repro_tests REPRODUCED (pytest exit 1) at "
            f"{spec.commit_sha[:12]}; declared {len(spec.bug_repro_tests)} "
            f"but none failed.{bad_msg} spec is either pinned wrong, has "
            f"stale nodeids, or the bug was fixed upstream. log tail:\n"
            f"{combined_log[-1500:]}"
        )
    return tuple(failing), combined_log


def bootstrap_repo(
    spec: RepoSpec,
    *,
    cache_dir: Path | None = None,
    force_reclone: bool = False,
    allow_project_venv_install: bool = False,
) -> RepoCheckout:
    """Produce a `RepoCheckout` for `spec`, using cache when possible.

    The single entry point. Flow:
      1. Compute cache path `<cache_dir>/<spec.key>@<short_sha>/`
      2. If the dir exists and `force_reclone=False`, treat as cache hit
      3. Cache miss: git clone + checkout SHA → cache path
      4. Cache miss: install declared deps (no-op if dependencies==())
      5. Cache hit (v0.9 M2.1): verify `git rev-parse HEAD` still matches
         `spec.commit_sha` — defends against cache aliasing under short-
         SHA collision and against on-disk corruption / dirty checkouts.
      6. Run pytest on each bug_repro_test; require ≥1 fails with exit 1
      7. Return RepoCheckout

    `force_reclone=True` deletes the cached copy and re-clones.

    `allow_project_venv_install=True` opts into the M2.1-gated install
    path. Default refuses — see `_install_deps` docstring.

    Raises BootstrapError on any step's failure. Caller (the loop)
    classifies these as "infra" errors per the v0.6.1 convention,
    NOT model failures against the circuit breaker.
    """
    cache_dir = cache_dir or DEFAULT_CACHE_DIR
    cache_dir.mkdir(parents=True, exist_ok=True)
    short = spec.commit_sha[:12]
    repo_dir = cache_dir / f"{spec.key}@{short}"

    log = ""
    cache_hit = repo_dir.exists() and not force_reclone
    if force_reclone and repo_dir.exists():
        _remove_tree(repo_dir)

    if not cache_hit:
        log += _clone_at_sha(spec.clone_url, spec.commit_sha, repo_dir)
        log += _install_deps(
            spec.dependencies, repo_dir,
            allow_project_venv_install=allow_project_venv_install,
        )
    else:
        log += f"--- cache hit: {repo_dir} ---\n"
        # v0.9 M2.1 (Adv #1 + Adv #3): on a cache hit, RE-VERIFY that
        # the checked-out commit still matches `spec.commit_sha`. Without
        # this:
        #   - short-SHA collision (12 hex chars = 48 bits; theoretical
        #     birthday at ~16M entries per key) would alias different
        #     specs onto one cache dir
        #   - a prior trial that left local edits in the cached tree
        #     (or a `git checkout` that drifted, or filesystem
        #     corruption) would silently feed wrong content to the
        #     grader
        # Cost: one git invocation per bootstrap (~10ms cached); trivial.
        code, head_out = _run(
            ["git", "rev-parse", "HEAD"], cwd=repo_dir, timeout=10,
        )
        actual_sha = head_out.strip()
        if code != 0 or actual_sha != spec.commit_sha:
            raise BootstrapError(
                f"cache hit at {repo_dir} but HEAD ({actual_sha!r}) "
                f"does not match spec.commit_sha "
                f"({spec.commit_sha!r}). Either short-SHA collision, "
                f"on-disk corruption, or a previous trial left local "
                f"edits. Run `bootstrap_repo(spec, force_reclone=True)` "
                f"to recover."
            )

    confirmed, verify_log = _verify_repro(spec, repo_dir)
    log += verify_log

    return RepoCheckout(
        path=repo_dir,
        spec=spec,
        failing_tests_confirmed=confirmed,
        bootstrap_log=log,
    )
