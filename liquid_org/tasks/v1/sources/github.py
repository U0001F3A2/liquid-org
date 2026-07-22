"""v1.0 M1 — GitHubSearchSource (GitHub Search API fresh-tail reader).

Split out of `liquid_org/tasks/v1/sources.py` in v1.4-m6; original
module docstring + Protocol + RawCandidate now live in `base.py`.
"""

from __future__ import annotations

import logging
import warnings
from collections.abc import Iterator
from typing import Any, Callable

from liquid_org.security import sanitize_proposer_snapshot
from liquid_org.tasks.v1.sources.base import (
    GITHUB_METADATA_KEYS,
    LLM_TRAINING_CUTOFF_DATE,
    RawCandidate,
)

_log = logging.getLogger(__name__)

# ===========================================================================
# GitHubSearchSource
# ===========================================================================


# GitHub Search API endpoint. Caller injects a fetcher that takes the
# query URL + headers and returns the parsed JSON body. Production
# fetcher uses `urllib.request` or `requests`; tests pass a callable
# returning canned fixtures.
_GITHUB_SEARCH_URL = "https://api.github.com/search/issues"


class GitHubSearchSource:
    """Polls GitHub Search API for fresh bug-fix candidates.

    Default query is:
      label:bug language:python state:closed has:linked_pr archived:false
      created:>=YYYY-MM-DD

    The "state:closed + has:linked_pr" combination targets issues
    that have a known fix (the linked PR has the diff we need).
    Production code adds rate-limit handling + pagination; this M1
    module focuses on the fetcher boundary and per-candidate
    translation.

    Auth: GitHub Search API allows unauthenticated requests but at
    60 req/hr (vs 5000 authenticated). The `token` param threads
    `Authorization: Bearer <token>` if provided.
    """

    name = "github-search"

    def __init__(
        self,
        *,
        query: str | None = None,
        token: str | None = None,
        fetcher: Callable[
            [str, dict[str, str]], dict[str, Any]
        ] | None = None,
    ) -> None:
        # v1.0 M1.1 (Drift reviewer "test-set contamination"
        # IMMEDIATE finding): default query EXCLUDES issues opened
        # before LLM_TRAINING_CUTOFF_DATE. Otherwise we'd select
        # bugs whose canonical fix is already in the proposer
        # LLM's training corpus → graded-on-training-set bias →
        # invalid lift numbers by default. Callers can still pass
        # `query=` explicitly to override (e.g. for backtest
        # cohorts) but the DEFAULT is contamination-safe.
        if query is None:
            query = (
                f"label:bug language:python state:closed "
                f"has:linked_pr archived:false "
                f"created:>{LLM_TRAINING_CUTOFF_DATE}"
            )
        """`query` is the GitHub Search qualifier string (no `q=`
        prefix). `token` is an optional GitHub personal access token
        for the 5000 req/hr authenticated quota. `fetcher` (test-
        injected) defaults to a urllib-based HTTP client; tests can
        pass a callable that returns canned JSON.
        """
        self._query = query
        self._token = token
        self._fetcher = fetcher or _default_github_fetcher

    def iter_candidates(self, max_n: int) -> Iterator[RawCandidate]:
        headers: dict[str, str] = {
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
        }
        if self._token is not None:
            headers["Authorization"] = f"Bearer {self._token}"
        # v1.0 M1.1 (Compounding reviewer #3 HIGH): GitHub Search
        # API caps per_page at 100. Pre-M1.1 the source SILENTLY
        # truncated max_n > 100 to 100 with no warning — an M5
        # author reading the tests would conclude "this is correct
        # behavior" and the auto-refresh CLI would permanently miss
        # any candidate ranked beyond 100. Now we warn loudly so the
        # truncation is visible.
        if max_n > 100:
            warnings.warn(
                f"GitHubSearchSource: max_n={max_n} exceeds GitHub "
                f"Search API per_page cap of 100. Single-page request "
                f"will return at most 100 candidates. Pagination is "
                f"deferred to M5 — see references/v1.0_design.md.",
                stacklevel=2,
            )
        per_page = min(max_n, 100)
        url = (
            f"{_GITHUB_SEARCH_URL}?q={self._query}&per_page={per_page}"
        )
        response = self._fetcher(url, headers)
        # GitHub returns {"items": [...], "total_count": N, ...}.
        # Be defensive about shape — a fetcher fake might return
        # just the items list.
        items = response.get("items", []) if isinstance(response, dict) else response
        for item in items[:max_n]:
            yield _github_item_to_candidate(item)


def _default_github_fetcher(
    url: str, headers: dict[str, str]
) -> dict[str, Any]:
    """Default HTTP fetcher using stdlib urllib (no `requests` dep).

    Returns parsed JSON dict. Lets `urllib.error.HTTPError` propagate
    so the M5 caller can classify auth/rate-limit failures via the
    existing v0.9.1 anthropic-style classifier (real-repo dogfood's
    `_classify_infra_error` will need a new tag for github-api errors
    in M5 work — out of scope for M1).
    """
    import json
    import urllib.request

    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=30) as resp:  # noqa: S310
        body = resp.read().decode("utf-8")
    return json.loads(body)


def _github_item_to_candidate(item: dict[str, Any]) -> RawCandidate:
    """Translate one GitHub Search result item into a RawCandidate.

    GitHub Search returns issue records, NOT repos. We extract the
    repo from `repository_url` (form: `https://api.github.com/repos/owner/repo`)
    and rely on the M3 synthesizer to follow `pull_request.url` for
    the fixing diff (M1 doesn't fetch it inline — that's separate
    network work + rate-limit accounting).

    Required fields raise KeyError if absent; optional ones default
    to None / empty.
    """
    issue_number = item["number"]
    repo_url = item["repository_url"]
    # repository_url is the API URL; convert to owner/repo.
    repo_full_name = repo_url.rsplit("/repos/", 1)[-1]
    issue_html_url = item.get("html_url")
    pull_request = item.get("pull_request") or {}
    fixing_pr_url = pull_request.get("html_url") if pull_request else None
    raw_title = item.get("title", "")
    raw_body = item.get("body") or ""
    metadata = {
        "issue_number": issue_number,
        "labels": [
            label.get("name") for label in item.get("labels", [])
        ],
        "created_at": item.get("created_at"),
        "updated_at": item.get("updated_at"),
        "comments_count": item.get("comments"),
        "pr_api_url": pull_request.get("url") if pull_request else None,
    }
    # v1.0 M1.1 (Rollback reviewer #3): drift-assert against the
    # GITHUB_METADATA_KEYS constant so a typo-rename in M3 fires
    # AssertionError instead of silently breaking the classifier.
    assert set(metadata) == set(GITHUB_METADATA_KEYS), (
        f"GITHUB_METADATA_KEYS drift: assembled {set(metadata)} "
        f"vs constant {set(GITHUB_METADATA_KEYS)} — rename one or both."
    )
    return RawCandidate(
        source_id=f"github-search:{repo_full_name}#{issue_number}",
        source_name="github-search",
        repo_full_name=repo_full_name,
        issue_url=issue_html_url,
        # v1.0 M1.1 (Goodhart reviewer #3 HIGH): sanitize untrusted
        # OSS text via the v0.9.1 primitive so a malicious issue
        # body can't close the proposer's <repo-context> block
        # downstream.
        issue_title=sanitize_proposer_snapshot(raw_title),
        issue_body=sanitize_proposer_snapshot(raw_body),
        fixing_pr_url=fixing_pr_url,
        # GitHub Search doesn't return the base SHA inline. M3
        # synthesizer (or M4 validator) will resolve via the PR
        # API: the PR's base.sha is the pre-fix commit. M1 leaves
        # this as empty string; the consumer needs to fill it
        # before constructing a RepoSpec.
        base_commit_sha="",
        # Same story: no diff in the search result.
        fixing_diff=None,
        # Same story: no test nodeids in the search result; M3
        # parses the PR's test changes to infer these.
        failing_tests=(),
        source_metadata=metadata,
    )


__all__ = [
    "GitHubSearchSource",
    "_default_github_fetcher",
    "_github_item_to_candidate",
]
