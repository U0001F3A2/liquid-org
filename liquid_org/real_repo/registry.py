"""v0.9 M4 — curated real-repo bug-fix registry + diversity validator.

`REGISTRY` is a tuple of hand-authored `RepoSpec`s. The loop's
`real_repo_dogfood.py` (M5) draws from this tuple to dispatch
trials. The diversity invariant from [[anti-overfit-diverse-tasks]]
applies HERE — without enforcement, an operator could populate the
registry with five variants of the same `psf/requests` bug and the
matcher would silently overfit to one repo's idioms.

`validate_registry(specs, *, min_size, min_repos, min_categories,
max_repo_fraction)` enforces the diversity contract:

- every spec must have a non-None `bug_category` (the closed enum
  in `spec.py::BugCategory`)
- the registry must have ≥ `min_size` total specs
- the registry must touch ≥ `min_repos` DISTINCT repos (derived
  from `clone_url`)
- the registry must cover ≥ `min_categories` DISTINCT
  `bug_category` values
- no single repo may account for more than `max_repo_fraction`
  of the registry's total specs (default 30%, per the v0.9 design
  doc's "no single repo > 30% of registry" line)

Defaults match the v0.9 design doc's "≥4 distinct repos, ≥3
distinct bug categories, no single repo > 30%" requirement, with
`min_size=5` per the doc's "5-8 specs" range.

v0.9 M4 ships the validator + enum + (currently empty) REGISTRY
tuple. Populating REGISTRY with 5+ OSS specs is a separate data
work-item — bug archaeology on real Python OSS projects to find
small reproducible bugs with stable test subsets. The validator is
shipped FIRST so the data work can be incrementally checked against
it (run `validate_registry(REGISTRY)` after each new spec lands).
"""

from __future__ import annotations

import re
from collections import Counter
from urllib.parse import urlparse

from liquid_org.real_repo.spec import BugCategory, RepoSpec


# Default diversity thresholds per v0.9_design.md milestone 3.
# Exposed as constants so the validator's tests can override them
# without changing the production defaults.
DEFAULT_MIN_REGISTRY_SIZE = 5
DEFAULT_MIN_REPOS = 4
DEFAULT_MIN_CATEGORIES = 3
DEFAULT_MAX_REPO_FRACTION = 0.30
# v1.0 M1.1 (Anti-overfit + Drift DOUBLE-CITED): no single source
# (e.g. GitHub Search) may produce > 70% of REGISTRY. Without this,
# if the GitHub token expires for a week, only SwebenchLite candidates
# flow and the entire fresh-tail addition collapses to one source —
# stealth Goodhart where the matcher learns the dominant source's
# bug-fix shape instead of the general shape. 70% chosen because
# REGISTRY pre-v1.0 is 100% hand-curated (source_name=None counts
# as its own bucket); the cap kicks in once auto-generated entries
# arrive.
DEFAULT_MAX_SOURCE_FRACTION = 0.70


# v0.9 M4: hand-curated bug-fix specs. CURRENTLY EMPTY — the
# infrastructure ships first, the data lands incrementally. Each
# new entry should:
#   1. point at a stable pinned commit_sha on a small Python OSS repo
#   2. declare bug_category from the closed enum
#   3. include 1-3 specific bug_repro_tests (NOT the whole file)
#   4. include 3-10 regression_subset tests (the M3.1 floor is 1)
#   5. allowlist only the file(s) the fix should touch
#
# After each new entry: run `pytest tests/test_real_repo_registry.py`
# to confirm validate_registry(REGISTRY) still passes.
REGISTRY: tuple[RepoSpec, ...] = ()


class RegistryValidationError(ValueError):
    """Raised by `validate_registry` when the diversity contract is
    violated. Distinct from `ValueError` so callers can catch the
    diversity-class failures specifically (e.g. CI gate vs operator
    warning) without entangling with `RepoSpec.__post_init__`
    field-shape errors which are also `ValueError`.
    """


def _extract_repo_id(clone_url: str) -> str:
    """Best-effort canonical repo identifier from a clone URL.

    For GitHub-shaped URLs (https://github.com/<owner>/<repo>{.git}),
    returns `<owner>/<repo>` (the form humans use to identify repos).
    For `file://` URLs (test fixtures), returns the basename of the
    referenced path — different fixture dirs count as different
    "repos" for the diversity invariant, which is what we want.
    Anything else: hash the URL string (still stable but opaque).

    The repo identifier is what the "no single repo > 30%" check
    groups by. A regex-based normalizer keeps `github.com/Foo/Bar`,
    `github.com/Foo/Bar.git`, and `git@github.com:Foo/Bar.git` all
    mapping to the same id — important because spec authors might
    use any of these clone-URL forms.
    """
    # SSH-form first: git@github.com:owner/repo.git
    ssh_match = re.match(r"git@([^:]+):([^/]+)/(.+?)(?:\.git)?$", clone_url)
    if ssh_match:
        return f"{ssh_match.group(2)}/{ssh_match.group(3)}"

    parsed = urlparse(clone_url)
    if parsed.scheme == "file":
        # Test fixtures use file:// URLs to local dirs; basename is
        # the only stable identifier (the full path is per-tmpdir).
        path = parsed.path.rstrip("/")
        return path.rsplit("/", 1)[-1] if path else clone_url

    if parsed.netloc and parsed.path:
        # https://github.com/owner/repo(.git)?
        path = parsed.path.lstrip("/").rstrip("/")
        if path.endswith(".git"):
            path = path[:-4]
        if "/" in path:
            # Take owner/repo (drop any deeper components — e.g.
            # GitHub raw URLs can include /tree/branch/path).
            parts = path.split("/")
            if len(parts) >= 2:
                return f"{parts[0]}/{parts[1]}"
        return f"{parsed.netloc}/{path}"

    # Unknown shape — return the URL itself. Better than blowing up;
    # the validator's diversity check will still work (just less
    # human-readable in the error message).
    return clone_url


def _format_distribution(specs: tuple[RepoSpec, ...]) -> str:
    """Human-readable per-repo + per-category distribution. Used in
    every diversity-failure error message so the operator knows
    immediately which rule failed and where the imbalance is."""
    repos = Counter(_extract_repo_id(s.clone_url) for s in specs)
    cats = Counter(s.bug_category for s in specs)
    repo_str = ", ".join(f"{r}={n}" for r, n in repos.most_common())
    cat_str = ", ".join(f"{c}={n}" for c, n in cats.most_common())
    return f"repos: [{repo_str}]; bug_categories: [{cat_str}]"


def validate_registry(
    specs: tuple[RepoSpec, ...],
    *,
    min_size: int = DEFAULT_MIN_REGISTRY_SIZE,
    min_repos: int = DEFAULT_MIN_REPOS,
    min_categories: int = DEFAULT_MIN_CATEGORIES,
    max_repo_fraction: float = DEFAULT_MAX_REPO_FRACTION,
    max_source_fraction: float = DEFAULT_MAX_SOURCE_FRACTION,
) -> None:
    """Raise `RegistryValidationError` if the registry violates the
    diversity contract. See module docstring for the rule set.

    Empty registry (`len(specs) == 0`) is treated as "infrastructure
    is in place, data is pending" — passes silently. This lets v0.9
    M4 ship the validator BEFORE the 5+ OSS specs land. Once
    `len(specs) > 0`, every rule applies; partial population is
    rejected so a 1-spec registry can't accidentally ship as
    "validated."

    Rule order is by cheapest-first:
      1. bug_category required on every spec (cheap, per-spec)
      2. min_size (cheap, count)
      3. min_repos + min_categories (cheap, set ops)
      4. max_repo_fraction (slightly heavier — Counter scan)
    Each failure raises immediately; we DON'T accumulate multiple
    errors. Spec authors fix issues one at a time anyway.
    """
    if len(specs) == 0:
        # v0.9 M4 ship-the-framework-first concession. Documented in
        # the module docstring + the REGISTRY constant comment.
        return

    # Rule 1: bug_category required on every spec.
    uncategorized = [s.key for s in specs if s.bug_category is None]
    if uncategorized:
        raise RegistryValidationError(
            f"registry has {len(uncategorized)} spec(s) without "
            f"bug_category: {uncategorized}. Every registry-listed "
            f"spec must declare its bug_category (the closed enum "
            f"in `BugCategory`) so the diversity invariant can be "
            f"measured. Test fixtures can leave bug_category=None; "
            f"REGISTRY entries cannot."
        )

    # Rule 1b (v0.9 M4.1, Adv M4 #2 + #4): bug_category_evidence
    # required. A self-reported enum value with no citation was the
    # cheapest Goodhart attack on per-category lift — spec authors
    # would scribble any value to satisfy Rule 1. Requiring a
    # non-empty citation moves miscategorization from oversight to
    # visible-in-PR-review deliberate action.
    unevidenced = [
        s.key for s in specs
        if not (s.bug_category_evidence or "").strip()
    ]
    if unevidenced:
        raise RegistryValidationError(
            f"registry has {len(unevidenced)} spec(s) with "
            f"bug_category set but bug_category_evidence empty: "
            f"{unevidenced}. Every registry entry must cite WHY "
            f"its bug_category is the right tag (failing assertion "
            f"text, traceback frame, link to the upstream issue, "
            f"etc.) — a short string. The citation is a Goodhart "
            f"mitigation for mis-tagging (Adv M4 #2/#4 finding R1)."
        )

    # Rule 2: minimum registry size.
    if len(specs) < min_size:
        raise RegistryValidationError(
            f"registry has {len(specs)} spec(s), min required is "
            f"{min_size}. The v0.9 design doc anchors min=5 (and "
            f"up to 8); partial population is rejected so a too-"
            f"small registry can't ship as 'validated.' "
            f"Distribution: {_format_distribution(specs)}"
        )

    # Rule 3a: minimum distinct repos.
    repo_ids = {_extract_repo_id(s.clone_url) for s in specs}
    if len(repo_ids) < min_repos:
        raise RegistryValidationError(
            f"registry covers {len(repo_ids)} distinct repos, "
            f"min required is {min_repos}: {sorted(repo_ids)}. "
            f"Distribution: {_format_distribution(specs)}"
        )

    # Rule 3b: minimum distinct bug categories.
    categories = {s.bug_category for s in specs}
    if len(categories) < min_categories:
        raise RegistryValidationError(
            f"registry covers {len(categories)} distinct bug categories, "
            f"min required is {min_categories}: {sorted(categories)}. "
            f"Distribution: {_format_distribution(specs)}"
        )

    # Rule 4: per-repo cap.
    repo_counts = Counter(_extract_repo_id(s.clone_url) for s in specs)
    total = len(specs)
    over_cap = [
        (repo, n / total)
        for repo, n in repo_counts.items()
        if (n / total) > max_repo_fraction
    ]
    if over_cap:
        over_cap_str = ", ".join(
            f"{r}={frac:.0%}" for r, frac in over_cap
        )
        raise RegistryValidationError(
            f"registry has repo(s) over the {max_repo_fraction:.0%} "
            f"per-repo cap: [{over_cap_str}]. The matcher / Pareto "
            f"layers can overfit to a single repo's idioms when one "
            f"repo dominates the training distribution. Add specs "
            f"from other repos or remove some duplicates. "
            f"Distribution: {_format_distribution(specs)}"
        )

    # Rule 5 (v1.0 M1.1 — Anti-overfit + Drift DOUBLE-CITED):
    # per-SOURCE cap. No single AUTO-GENERATED source (e.g.
    # github-search, swebench-lite) may dominate REGISTRY beyond
    # max_source_fraction. Without this, an outage in one source
    # (GitHub token expiry, snapshot file unavailable) silently
    # collapses REGISTRY toward whichever source still flows —
    # invisible Goodhart on the matcher's training distribution.
    #
    # `source_name=None` (hand-curated specs, the v0.9 default)
    # is EXEMPT from the cap. The v0.9 design ships a 100%
    # hand-curated REGISTRY by default; the cap is intended for
    # the AUTO-source dominance failure mode that v1.0 introduces.
    source_counts = Counter(
        s.source_name for s in specs if s.source_name is not None
    )
    over_source_cap = [
        (name, n / total)
        for name, n in source_counts.items()
        if (n / total) > max_source_fraction
    ]
    if over_source_cap:
        over_str = ", ".join(
            f"{name}={frac:.0%}" for name, frac in over_source_cap
        )
        raise RegistryValidationError(
            f"registry has source(s) over the {max_source_fraction:.0%} "
            f"per-source cap: [{over_str}]. If an auto-generated source "
            f"dominates >{max_source_fraction:.0%} of REGISTRY (e.g. an "
            f"outage took out the other sources), the matcher learns "
            f"that source's bug-fix shape, not the general shape. Either "
            f"restore the other sources, add more hand-curated specs, "
            f"OR raise max_source_fraction explicitly. "
            f"Source distribution: {dict(source_counts)} "
            f"(plus {sum(1 for s in specs if s.source_name is None)} "
            f"hand-curated)"
        )


def validate_default_registry() -> None:
    """Convenience wrapper: `validate_registry(REGISTRY)` with all
    defaults. Used by tests/CI to gate the live registry against the
    diversity contract."""
    validate_registry(REGISTRY)


# Public API surface — keep small.
__all__ = [
    "BugCategory",
    "REGISTRY",
    "RegistryValidationError",
    "DEFAULT_MIN_REGISTRY_SIZE",
    "DEFAULT_MIN_REPOS",
    "DEFAULT_MIN_CATEGORIES",
    "DEFAULT_MAX_REPO_FRACTION",
    "validate_registry",
    "validate_default_registry",
]
