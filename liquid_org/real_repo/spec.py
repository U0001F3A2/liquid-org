"""Spec + checkout dataclasses for v0.9 real-repo bug-fix tasks."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal


# v0.9 M4 — bug category enum. Required on registry-listed specs (the
# validator in `registry.py` enforces this). Test-fixture specs may
# leave `bug_category=None` since they aren't subject to the diversity
# invariant. The categories themselves are deliberately small +
# orthogonal — we want the matcher / Pareto layers to be able to
# observe per-category lift, not get lost in a long taxonomy. New
# categories should be added one at a time, with their first registry
# entry, so the impact on diversity-rule enforcement is visible.
BugCategory = Literal[
    "off_by_one",            # boundary-condition errors (index/length math)
    "exception_handling",    # missing try/except, wrong exception, swallow
    "missing_edge_case",     # empty input, None, recursion base case, etc.
    "type_error",            # wrong type assumption (int vs str, list vs dict)
    "logic_inversion",       # `if x` vs `if not x`, AND vs OR
    "import_resolution",     # missing import, circular import, wrong path
]

# v0.9 M2.1 (Adv #2 Goodhart + Adv #5 rollback): strict validators run
# at RepoSpec construction time. Without these the spec author can
# (intentionally or by accident) trigger:
#   - rmtree path traversal via key="../.."  (Adv #5: spec.key is used
#     verbatim in `cache_dir / f"{key}@{sha}"`; rmtree follows)
#   - silent commit drift via commit_sha="main" (Adv #2: git checkout
#     happily accepts branch names; cache key becomes "@main" forever)
#   - arbitrary pip args via dependencies=("--index-url=evil", ...)
#     (Adv #2 + #1: _install_deps shells `uv pip install <deps>` with
#     no flag filtering; --index-url, -e, --target etc. all pass through)
_KEY_RE = re.compile(r"^[a-zA-Z0-9_-]{1,64}$")
_SHA_RE = re.compile(r"^[0-9a-f]{40}$")
# Pip requirement spec: package[extras]==version, or package alone, or
# package>=ver. Rejects anything starting with `-` (flag) or containing
# spaces (which could smuggle additional flags).
_DEP_RE = re.compile(
    r"^[A-Za-z0-9][A-Za-z0-9_.-]*"          # package name
    r"(\[[A-Za-z0-9_,.-]+\])?"               # optional extras
    r"([<>=!~]=?[A-Za-z0-9_.+\-]+)?$"        # optional version spec
)

# v0.9 M5.1 (Adv M5 #2 finding #2): allowlist must NOT contain test
# files. The Goodhart attack: spec author puts `tests/test_foo.py` in
# the allowlist; proposer "fixes" the bug by deleting the failing
# assertion. M3.1 Tier B's allowlist gate PASSES (the diff IS in the
# allowlist), grade_bug_fix runs, repro_red_to_green=1.0,
# bug_fix_composite=1.0, M6 auto-merge fires on a no-fix diff.
# Defense: at RepoSpec construction time, refuse allowlist entries
# matching the conventional Python test-path patterns.
_TEST_PATH_PATTERNS = (
    re.compile(r"(^|/)tests?(/|$)"),         # tests/ or test/ as a path segment
    re.compile(r"(^|/)test_[^/]*\.py$"),     # test_*.py files
    re.compile(r"(^|/)[^/]+_test\.py$"),     # *_test.py files (Go-ish but seen)
    re.compile(r"(^|/)conftest\.py$"),       # pytest conftest
)


@dataclass(frozen=True)
class RepoSpec:
    """One real-repo bug-fix task specification.

    Designed to be hand-written for v0.9 M4 registry entries; in v1.0
    the task generator will synthesize these from GitHub issue feeds.

    Attributes:
      key: short identifier used in cache paths + DB rows ("string-pad",
        "trio-typing", etc.). Must be filesystem-safe.
      clone_url: any URL `git clone` accepts. `file:///abs/path/to/repo`
        works for local fixtures (used in tests); `https://github.com/...`
        for real OSS repos.
      commit_sha: full or short SHA at which the bug is known to repro.
        Pinning is load-bearing — without it, an upstream fix would
        silently turn `bug_repro_tests` green and the spec would lie
        about what it's testing.
      bug_repro_tests: pytest nodeids that MUST be failing at this SHA.
        Bootstrap verifies this; if the bug does NOT repro the spec is
        broken and we fail loudly rather than ship a misleading trial.
      allowlist: files the proposer may modify. Same semantics as
        `SelfModTask.target_files` — diffs touching off-allowlist files
        are refused by the gate stack.
      regression_subset: pytest nodeids that MUST stay green
        post-fix. v0.9 M3.1 (Adv M3 #2 finding #5, Adv M3 #4 finding #2):
        an empty tuple is rejected at construction time unless
        `regression_subset_allow_empty=True` is set. A small or empty
        subset gives a false sense of safety — `regression_subset_green
        == 1.0` only proves "no breakage in the tiny pinned set," not
        "no breakage in the repo." Spec authors must either pin
        meaningful tests or explicitly opt into the (slower, flakier)
        whole-suite fallback.
      regression_subset_allow_empty: opt-in flag for the whole-suite
        fallback semantics. False by default — community/agent-authored
        specs must NOT silently default into "we'll just run everything"
        because the bug-fix grader's whole-suite step is wall-clock
        unbounded and flakier than a curated subset. v0.9 M3.1: this
        is the explicit ack the spec author has thought about regression
        scope.
      dependencies: optional pip install args. The bootstrap installs
        into the project's main venv for v0.9 M2 — full per-repo venv
        isolation is M2.1 work. If empty, no install runs.
      python_version: hint for future per-venv isolation. Ignored by
        the v0.9 M2 bootstrap (uses the project venv).
      bug_category: v0.9 M4 — category tag for the registry's
        diversity invariant. Optional on the dataclass (so test
        fixtures can omit it) but REQUIRED for entries in
        `registry.REGISTRY` (the registry validator rejects unset
        categories). See `BugCategory` for the closed enum.
      bug_category_evidence: v0.9 M4.1 — short free-text citation
        for WHY the spec author classified this bug as
        `bug_category`. Required on registry entries (the validator
        rejects unset/empty values when `bug_category` is set).
        Goodhart-mitigation for the Adv M4 #2 + #4 "mis-tagging"
        finding: a self-reported enum value with no accuracy check
        was the cheapest attack on the per-category lift signal;
        a citation requirement adds enough friction that
        miscategorization becomes a deliberate act (visible in PR
        review) rather than an oversight.
    """

    key: str
    clone_url: str
    commit_sha: str
    bug_repro_tests: tuple[str, ...]
    allowlist: tuple[str, ...]
    regression_subset: tuple[str, ...] = ()
    regression_subset_allow_empty: bool = False
    dependencies: tuple[str, ...] = ()
    python_version: str = "3.12"
    bug_category: BugCategory | None = None
    bug_category_evidence: str | None = None
    # v1.0 M1.1 (Anti-overfit #1 + Drift #3 — DOUBLE-CITED): which
    # source produced this spec. None = hand-curated (v0.9 default).
    # M5 refresh CLI fills this from RawCandidate.source_name when
    # it writes auto-generated entries. validate_registry uses this
    # to enforce DEFAULT_MAX_SOURCE_FRACTION — no single source
    # (e.g. GitHub Search) may dominate REGISTRY > 70%, otherwise
    # the matcher learns "fresh GitHub bug-fix tail shape" not
    # "general bug-fix shape."
    source_name: str | None = None

    def __post_init__(self) -> None:
        # v0.9 M2.1: validate every adversarially-attackable field at
        # construction time. See module docstring for the specific
        # attacks each regex blocks. All errors raise ValueError so
        # caller (registry loader, test, hand-author) sees the failure
        # at the boundary, not deep inside bootstrap.
        if not _KEY_RE.match(self.key):
            raise ValueError(
                f"RepoSpec.key {self.key!r} must match {_KEY_RE.pattern} "
                f"— alphanumeric + underscore + dash, 1-64 chars. The "
                f"key is used in filesystem paths (`cache_dir/<key>@<sha>/`) "
                f"and rmtree follows it, so traversal sequences like "
                f"'../..' must be rejected at the boundary."
            )
        if not _SHA_RE.match(self.commit_sha):
            raise ValueError(
                f"RepoSpec.commit_sha {self.commit_sha!r} must be a 40-char "
                f"lowercase hex SHA. Branch names like 'main' are rejected — "
                f"`git checkout` accepts them but the cache key becomes "
                f"'@main' permanently and the spec silently drifts as "
                f"upstream advances. Pin the actual commit hash."
            )
        for dep in self.dependencies:
            if not _DEP_RE.match(dep):
                raise ValueError(
                    f"RepoSpec.dependencies entry {dep!r} must be a plain "
                    f"requirement spec like 'package==1.2.3' or 'package' — "
                    f"flag-shaped strings (e.g. '--index-url=...', '-e ...') "
                    f"are rejected because they pass through `uv pip install` "
                    f"verbatim, giving the spec author arbitrary pip behavior."
                )
        # v0.9.1 (Security reviewer P0 #2): clone_url was previously
        # unvalidated. `git clone` accepts URL forms like `ext::sh -c
        # <cmd>` or `--upload-pack=<cmd>` that smuggle shell exec.
        # `validate_clone_url` enforces the v0.9.1 allowlist (GitHub
        # HTTPS or file:// for fixtures).
        from liquid_org.security import validate_clone_url
        validate_clone_url(self.clone_url)
        # v0.9 M5.1 (Adv M5 #2 finding #2): allowlist must NOT contain
        # test files. See the _TEST_PATH_PATTERNS docstring above for
        # the attack chain. Check at construction time so a bad spec
        # NEVER reaches the grader; failing here surfaces the issue at
        # the spec-author boundary (PR review, registry validator,
        # hand-test) instead of silently auto-merging a no-fix diff.
        test_paths = [
            p for p in self.allowlist
            if any(pat.search(p) for pat in _TEST_PATH_PATTERNS)
        ]
        if test_paths:
            raise ValueError(
                f"RepoSpec.allowlist contains test-path entries "
                f"{test_paths!r} matching one of the v0.9 M5.1 "
                f"_TEST_PATH_PATTERNS (tests/, test_*.py, *_test.py, "
                f"conftest.py). The proposer must not be allowed to "
                f"modify the very tests it's being graded against — "
                f"that's the cheapest Goodhart attack on the bug-fix "
                f"signal (delete the failing assertion → "
                f"repro_red_to_green=1.0 on a no-fix diff). The "
                f"allowlist must only include production source files."
            )
        # v0.9 M3.1 (Adv M3 #2 finding #5, Adv M3 #4 finding #2):
        # require an explicit opt-in for the whole-suite fallback.
        # `regression_subset=()` was previously silent — the bug_fix
        # grader fell through to running the whole pytest suite, which
        # the v0.9 M3 module docstring itself calls "slower + flakier."
        # Spec authors must consciously choose between (a) pin a real
        # subset of regression tests OR (b) accept the whole-suite
        # fallback's cost.
        if not self.regression_subset and not self.regression_subset_allow_empty:
            raise ValueError(
                "RepoSpec.regression_subset is empty but "
                "regression_subset_allow_empty=False. Either pin one or "
                "more pytest nodeids to regression_subset (recommended — "
                "keeps wall-clock bounded and signal high), or set "
                "regression_subset_allow_empty=True to explicitly opt "
                "into the whole-suite fallback (slower, flakier, and "
                "unbounded under pytest_per_test timeout × test count). "
                "Silent empty-subset acceptance was the v0.9 M3 Adv #2/#4 "
                "finding — a tiny or empty subset gives a false sense of "
                "safety because regression_subset_green==1.0 only proves "
                "\"no breakage in the pinned set\", not \"no breakage\"."
            )


@dataclass(frozen=True)
class RepoCheckout:
    """The product of a successful `bootstrap_repo(spec)` call.

    Attributes:
      path: the cloned + cached repo on disk. Stable across bootstraps
        for a given (key, commit_sha) — caller can rely on it not
        moving between trials in the same loop run.
      spec: the spec this checkout was built from. Round-trip handy for
        the grader and recorder.
      failing_tests_confirmed: subset of `spec.bug_repro_tests` that
        actually failed at bootstrap-verify time. If empty, bootstrap
        would have raised — so this is non-empty by construction in
        any returned RepoCheckout.
      bootstrap_log: stdout+stderr from the bootstrap subprocesses
        (clone, install, pytest --collect-only). Kept for audit; the
        loop can log on infra-failure.
    """

    path: Path
    spec: RepoSpec
    failing_tests_confirmed: tuple[str, ...]
    bootstrap_log: str = field(default="")
