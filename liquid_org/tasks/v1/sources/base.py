"""v1.0 M1 — candidate sources for the auto-task-generator.

Per `references/v1.0_design.md`: v1.0 sources the candidate stream
from two places:

  SwebenchLiteSource    — vendored YAML/JSON snapshot of SWE-bench-Lite
                          (~300 entries, reproducible, pinned commits)
  GitHubSearchSource    — GitHub Search API for label:bug + lang:python
                          + has:tests + small PR diff size (fresh tail)

Each source yields `RawCandidate` objects — UNTRUSTED text + URLs +
diffs. RawCandidate is NOT a RepoSpec; it's the pre-validation
shape that the M2 quality classifier filters and the M3 synthesizer
shapes into a RepoSpec candidate. The M4 validator then runs the
sandboxed clone + repro-verify gate before the spec enters REGISTRY.

# Why a Protocol + 2 concrete classes

Single interface means M5 (`scripts/v1_refresh_registry.py`) can
treat them identically. Future sources (GitLab, Gitea, a local
test-set dir) implement the same Protocol and slot in without
changing the pipeline.

# Security note (v0.9.1)

The `repo_full_name` + `base_commit_sha` from EITHER source flow
into a future `RepoSpec.clone_url`. v0.9.1's `validate_clone_url`
allowlist (GitHub HTTPS + file://) means:
  - SwebenchLiteSource entries pointing at github.com URLs pass.
  - GitHubSearchSource entries naturally use github.com URLs.
  - Sources pointing at other hosts (self-hosted GitLab,
    sourcehut, etc.) are REJECTED at spec construction, not here.
This module does NOT enforce clone_url shape — that's the
validator's job at the RepoSpec boundary.

# No real network in tests

Both source implementations accept an optional injected fetcher
(callable returning the raw response) so unit tests pass canned
fixtures without touching GitHub. Production callers leave the
fetcher unset and use the real HTTP path.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Mapping, Protocol, runtime_checkable



_log = logging.getLogger(__name__)


# v1.0 M1.1 (Drift reviewer "test-set contamination" finding —
# IMMEDIATE/MOST-SERIOUS). The default GitHub Search query was
# `state:closed has:linked_pr` which selects bugs whose fix is
# ALREADY in the public training-data crawl. Every proposer LLM
# trained past the fix SHA can pattern-match the canonical patch
# from memory — v1.0 would ship a "graded-on-training-set" bias
# as the default and every lift number would be invalid.
#
# The mitigation is two-pronged:
#  (a) default query adds `created:>YYYY-MM-DD` so issues opened
#      BEFORE the proposer's LLM cutoff are excluded by source;
#  (b) M4 validator records `fixing_pr_merged_at` so
#      `significance.py` can stratify lift on pre/post-cutoff
#      cohorts even when an operator widens the query.
#
# `LLM_TRAINING_CUTOFF_DATE` is set to the Claude knowledge-cutoff
# month as of the v0.9.2 ship date. Update whenever the proposer
# model upgrades.
LLM_TRAINING_CUTOFF_DATE = "2026-01-01"


# v1.0 M1.1 (Rollback + Compounding reviewers): metadata key
# constants make the source_metadata schema grep-able. M5.1 set
# this precedent with REAL_REPO_METADATA_KEYS. Both translators
# assert their assembled dict's keys match these tuples so a
# typo-rename in M3 fires AssertionError instead of silently
# breaking the M2 classifier.
SWEBENCH_METADATA_KEYS: tuple[str, ...] = (
    "test_patch",
    "PASS_TO_PASS",
    "version",
)
GITHUB_METADATA_KEYS: tuple[str, ...] = (
    "issue_number",
    "labels",
    "created_at",
    "updated_at",
    "comments_count",
    "pr_api_url",
)


@dataclass(frozen=True, kw_only=True)
class RawCandidate:
    """Pre-validation candidate shape from a `CandidateSource`.

    Untrusted text — `issue_title`, `issue_body`, `fixing_diff` may
    contain prompt-injection / shell-meta / arbitrary OSS content
    and MUST be sanitized before flowing to an LLM (M2 classifier
    is the next gate).

    Fields:
      source_id: globally-unique handle across sources, prefixed
        by source name. Examples:
          "swebench:django__django-11099"
          "github-search:psf/requests#6543"
        Used for de-duplication across multiple refresh cycles +
        for provenance (the M5 refresh writes this into
        `RepoSpec.source_url` indirectly).
      source_name: which source produced this candidate
        ("swebench-lite", "github-search"). The M2 classifier may
        weight sources differently (SWE-bench is pre-curated; GitHub
        Search is firehose).
      repo_full_name: GitHub `owner/repo` (or equivalent for other
        hosts). Used to build clone_url.
      issue_url: URL of the source issue, if any. May be None for
        SWE-bench entries that were derived from PRs only.
      issue_title: short text (raw).
      issue_body: long text (raw).
      fixing_pr_url: URL of the PR that fixed this bug, if known.
        SWE-bench always has this; GitHub Search may not (we may
        be picking the issue BEFORE a fix exists).
      base_commit_sha: 40-char SHA of the commit BEFORE the fix.
        This is what RepoSpec.commit_sha will pin to. Required;
        a candidate without a SHA can't be a real RepoSpec.
      fixing_diff: the unified-diff bytes the human PR applied, if
        known. Used by M3 spec_synthesizer to derive the allowlist
        (files touched) + regression_subset (test files touched).
        May be None when source doesn't ship the diff inline.
      failing_tests: pytest nodeids known to fail at base_commit_sha.
        SWE-bench includes these; GitHub Search infers them from
        the fixing PR's added tests.
      source_metadata: source-specific extras (e.g. SWE-bench's
        `problem_statement`, GitHub's `created_at` / `labels`).
        Opaque to the pipeline; M2 classifier may peek for
        signal but is not required to.
    """

    source_id: str
    source_name: str
    repo_full_name: str
    issue_url: str | None
    issue_title: str
    issue_body: str
    fixing_pr_url: str | None
    base_commit_sha: str
    fixing_diff: str | None
    failing_tests: tuple[str, ...]
    # v1.0 M1.1 (TRIPLE-CITED: Compounding HIGH + Drift MED +
    # Rollback IRREVERSIBLE): source_metadata used to be a plain
    # dict[str, Any] — frozen dataclass freezes top-level rebinding
    # only, so any consumer could `rc.source_metadata["foo"] = bar`
    # and silently corrupt the dict downstream stages see. The
    # `__post_init__` below wraps it in `MappingProxyType` so
    # mutation raises TypeError at the call site instead of corrupting
    # data 4 stages later. Annotated as `Mapping` (read-only Protocol)
    # so type checkers also enforce no-mutate-this at lint time.
    source_metadata: Mapping[str, Any] = field(default_factory=dict)
    # v1.0 M2.1 (Goodhart reviewer #5 HIGH — definitive):
    # `LLM_TRAINING_CUTOFF_DATE` is wired into GitHubSearchSource's
    # default query but NEVER consulted by SwebenchLiteSource.
    # SWE-bench-Lite is 2023-2024 vintage = 100% pre-cutoff = 100%
    # contamination-vulnerable (proposer LLM may have memorized the
    # canonical fix from its training corpus). When True, the M2
    # classifier hard-fails the candidate; M3+M4 never see it; lift
    # numbers stay valid. Sources that produce contamination-safe
    # candidates (GitHubSearch with the date filter) set False.
    contamination_risk: bool = False

    def __post_init__(self) -> None:
        # Wrap source_metadata in a read-only view. Use
        # object.__setattr__ to bypass the frozen-dataclass guard
        # (we ARE the dataclass at this point — this is the
        # standard "frozen + post_init normalization" idiom).
        if not isinstance(self.source_metadata, MappingProxyType):
            object.__setattr__(
                self,
                "source_metadata",
                MappingProxyType(dict(self.source_metadata)),
            )


@runtime_checkable
class CandidateSource(Protocol):
    """Protocol every source implements.

    `name` is the short tag (used as the `RawCandidate.source_name`
    prefix). `iter_candidates(max_n)` yields at most `max_n`
    candidates as an iterator (so sources can stream rather than
    materialize all candidates in memory).

    Implementations MUST NOT mutate global state or hold long-lived
    network connections — each `iter_candidates` call is independent
    so the M5 refresh CLI can call sources serially without
    side-effect ordering concerns.
    """

    name: str

    def iter_candidates(self, max_n: int) -> Iterable[RawCandidate]:
        ...

