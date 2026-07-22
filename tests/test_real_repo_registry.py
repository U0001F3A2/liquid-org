"""v0.9 M4 — real-repo registry + diversity validator tests.

The validator's job is to enforce the [[anti-overfit-diverse-tasks]]
invariant on the curated `REGISTRY` tuple. These tests pin each rule
in isolation (with synthesized spec tuples) so a future spec author
gets a precise failure message when they violate one rule, not a
cryptic catch-all.

The current `REGISTRY` is empty by design — v0.9 M4 ships the
infrastructure first; 5+ OSS specs are a separate data work-item.
The `test_default_registry_validates` test pins that the empty-case
concession works; once REGISTRY grows, the same test enforces all
the diversity rules end-to-end.
"""

from __future__ import annotations

import pytest

from liquid_org.real_repo import (
    REGISTRY,
    RegistryValidationError,
    validate_registry,
)
from liquid_org.real_repo.registry import (
    _extract_repo_id,
    validate_default_registry,
)
from liquid_org.real_repo.spec import RepoSpec


# ---------------------------------------------------------------------------
# Helpers — synthesize specs with the cheapest valid base shape, then
# vary the field under test. _spec(...) keeps test bodies short.
# ---------------------------------------------------------------------------


def _spec(
    key: str,
    *,
    clone_url: str = "https://github.com/example/repo",
    bug_category: str | None = "off_by_one",
    bug_category_evidence: str | None = "test fixture — bug_repro test "
        "fails at `assert pad_left('hi', 5) == '   hi'` due to off-by-one "
        "in `char * (n - len(s) - 1) + s` (the -1 is the off-by-one).",
    regression_subset: tuple[str, ...] = ("tests/test_x.py::test_a",),
) -> RepoSpec:
    """Build a RepoSpec with the minimum-valid fields. Override only
    what the test cares about. v0.9 M4.1: includes a default
    `bug_category_evidence` citation so the validator's Rule 1b
    passes; tests that want to exercise the missing-evidence path
    override with `bug_category_evidence=None`."""
    return RepoSpec(
        key=key,
        clone_url=clone_url,
        commit_sha="a" * 40,
        bug_repro_tests=("tests/test_x.py::test_a",),
        allowlist=("src/foo.py",),
        regression_subset=regression_subset,
        bug_category=bug_category,
        bug_category_evidence=bug_category_evidence,
    )


# ---------------------------------------------------------------------------
# _extract_repo_id — the diversity validator's grouping key.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("url,expected", [
    # GitHub HTTPS, plain
    ("https://github.com/psf/requests", "psf/requests"),
    # GitHub HTTPS, .git suffix
    ("https://github.com/psf/requests.git", "psf/requests"),
    # GitHub HTTPS, trailing slash
    ("https://github.com/psf/requests/", "psf/requests"),
    # GitHub SSH form
    ("git@github.com:psf/requests.git", "psf/requests"),
    # file:// URL — basename only, so different fixture dirs are
    # different "repos" for the diversity check
    ("file:///tmp/some-tmpdir/padlib", "padlib"),
    # Non-github HTTPS (e.g. gitlab) — same owner/repo shape as
    # github, so the canonicalizer returns the same form. Theoretical
    # cross-host collision (gitlab `g/p` vs github `g/p`) is out of
    # scope for v0.9 — registry size is <10, manual review catches it.
    ("https://gitlab.com/group/proj", "group/proj"),
])
def test_extract_repo_id_canonicalizes_common_clone_url_shapes(url, expected):
    """The validator's per-repo cap needs different clone-URL forms
    of the same repo to map to the SAME id — otherwise an author who
    mixes https and ssh forms could accidentally bypass the cap."""
    assert _extract_repo_id(url) == expected


# ---------------------------------------------------------------------------
# Empty registry — the ship-the-framework-first concession.
# ---------------------------------------------------------------------------


def test_empty_registry_passes_validation():
    """v0.9 M4 ships with REGISTRY=(), so validate_registry((),
    ...) must pass silently. Once specs land, all rules apply."""
    validate_registry(())  # no exception


def test_default_registry_validates():
    """The actual production `REGISTRY` tuple must always validate.
    Today that's the empty-case concession; once specs land this
    becomes the live diversity-rule gate."""
    validate_default_registry()


# ---------------------------------------------------------------------------
# Rule 1 — every registry spec must have a bug_category.
# ---------------------------------------------------------------------------


def test_validator_rejects_spec_missing_bug_category():
    specs = (
        _spec("a", bug_category=None),
        _spec("b"),
    )
    with pytest.raises(RegistryValidationError, match="bug_category"):
        validate_registry(specs, min_size=2, min_repos=1, min_categories=1)


# ---------------------------------------------------------------------------
# Rule 2 — minimum registry size.
# ---------------------------------------------------------------------------


def test_validator_rejects_too_small_registry():
    specs = (_spec("a"), _spec("b"))  # 2 < min_size=3
    with pytest.raises(RegistryValidationError, match="min required is 3"):
        validate_registry(specs, min_size=3)


# ---------------------------------------------------------------------------
# Rule 3a — minimum distinct repos.
# ---------------------------------------------------------------------------


def test_validator_rejects_too_few_distinct_repos():
    # 5 specs but all on the same repo (clone_url default).
    specs = tuple(_spec(f"k-{i}") for i in range(5))
    with pytest.raises(RegistryValidationError, match="distinct repos"):
        validate_registry(specs, min_size=5, min_repos=4, min_categories=1)


# ---------------------------------------------------------------------------
# Rule 3b — minimum distinct categories.
# ---------------------------------------------------------------------------


def test_validator_rejects_too_few_distinct_categories():
    # 5 specs across 5 repos but only 2 categories.
    specs = tuple(
        _spec(
            f"k-{i}",
            clone_url=f"https://github.com/owner/repo-{i}",
            bug_category="off_by_one" if i < 3 else "type_error",
        )
        for i in range(5)
    )
    with pytest.raises(
        RegistryValidationError, match="distinct bug categories"
    ):
        validate_registry(specs, min_size=5, min_repos=4, min_categories=3)


# ---------------------------------------------------------------------------
# Rule 4 — per-repo cap.
# ---------------------------------------------------------------------------


def test_validator_rejects_repo_exceeding_max_fraction():
    # 10 specs total, 4 on the same repo = 40% > 30% default cap.
    over_repo = "https://github.com/owner/dominant"
    specs = tuple(
        _spec(
            f"k-{i}",
            clone_url=(over_repo if i < 4 else f"https://github.com/o/r-{i}"),
            bug_category=(
                ["off_by_one", "type_error", "logic_inversion"][i % 3]
            ),
        )
        for i in range(10)
    )
    with pytest.raises(RegistryValidationError, match="per-repo cap"):
        validate_registry(specs)  # use production defaults


def test_validator_accepts_repo_at_cap_boundary():
    """Exactly at the 30% cap (3 of 10 specs) — should pass. The cap
    is `> max_repo_fraction`, NOT `>=`, so authors can ship a repo
    at exactly the threshold."""
    cap_repo = "https://github.com/owner/cap"
    specs = tuple(
        _spec(
            f"k-{i}",
            clone_url=(cap_repo if i < 3 else f"https://github.com/o/r-{i}"),
            bug_category=(
                ["off_by_one", "type_error", "logic_inversion"][i % 3]
            ),
        )
        for i in range(10)
    )
    validate_registry(specs)  # no exception


# ---------------------------------------------------------------------------
# Happy path — a well-shaped registry passes all rules.
# ---------------------------------------------------------------------------


def test_validator_accepts_well_shaped_registry():
    """5 specs, 5 distinct repos, 3 distinct categories, no repo
    exceeds the cap. This is the SHAPE the curated REGISTRY should
    converge to once the OSS specs land."""
    specs = (
        _spec(
            "a", clone_url="https://github.com/owner/a",
            bug_category="off_by_one",
        ),
        _spec(
            "b", clone_url="https://github.com/owner/b",
            bug_category="type_error",
        ),
        _spec(
            "c", clone_url="https://github.com/owner/c",
            bug_category="logic_inversion",
        ),
        _spec(
            "d", clone_url="https://github.com/owner/d",
            bug_category="off_by_one",
        ),
        _spec(
            "e", clone_url="https://github.com/owner/e",
            bug_category="type_error",
        ),
    )
    validate_registry(specs)


# ---------------------------------------------------------------------------
# Live-REGISTRY pinning. When REGISTRY is non-empty, every entry
# inherits all 4 rules — these checks fire automatically.
# ---------------------------------------------------------------------------


def test_live_registry_entries_have_bug_category():
    """Belt-and-suspenders check: even when REGISTRY is small (and
    validate_default_registry's empty-case concession applies), each
    spec that IS in REGISTRY must declare bug_category. Closing the
    'I shipped one spec without a category' gap that the empty-case
    concession would otherwise allow."""
    for spec in REGISTRY:
        assert spec.bug_category is not None, (
            f"REGISTRY entry {spec.key!r} has bug_category=None. "
            f"Every registry-listed spec must declare its category "
            f"so the diversity invariant can be measured."
        )


# ---------------------------------------------------------------------------
# v0.9 M4.1 Rule 1b — bug_category_evidence required (Adv M4 #2 + #4).
# ---------------------------------------------------------------------------


def test_validator_rejects_missing_bug_category_evidence():
    """v0.9 M4.1 (Adv M4 #2 + #4 finding R1): a spec with bug_category
    set but bug_category_evidence empty bypasses the per-category
    diversity signal — the author could scribble any enum value with
    zero accountability. Rule 1b requires a non-empty citation."""
    specs = (
        _spec("a", bug_category_evidence=None),
        _spec("b"),
    )
    with pytest.raises(
        RegistryValidationError, match="bug_category_evidence"
    ):
        validate_registry(specs, min_size=2, min_repos=1, min_categories=1)


def test_validator_rejects_whitespace_only_bug_category_evidence():
    """Whitespace-only evidence is no better than empty — the
    validator must reject `"   "` and `"\\n"` as if they were None.
    Authors might paste from a wrapped editor and have invisible
    whitespace; making this loud catches it at the boundary."""
    specs = (
        _spec("a", bug_category_evidence="   \n\t "),
        _spec("b"),
    )
    with pytest.raises(
        RegistryValidationError, match="bug_category_evidence"
    ):
        validate_registry(specs, min_size=2, min_repos=1, min_categories=1)


def test_validator_accepts_substantive_bug_category_evidence():
    """Rule 1b passes when every entry has a non-empty evidence
    string. No length / shape check — the goal is to FORCE the author
    to author something, which makes mis-tagging visible in PR
    review, not to validate the content (which would be a
    fool's errand)."""
    specs = tuple(
        _spec(
            f"k-{i}",
            clone_url=f"https://github.com/o/r-{i}",
            bug_category=(
                ["off_by_one", "type_error", "logic_inversion"][i % 3]
            ),
            bug_category_evidence=(
                f"AssertionError at line {i} — verified manually"
            ),
        )
        for i in range(5)
    )
    validate_registry(specs)  # no exception


# ---------------------------------------------------------------------------
# v1.0 M1.1 Rule 5 — per-source cap (Anti-overfit + Drift DOUBLE-CITED)
# ---------------------------------------------------------------------------


def test_validator_rejects_dominant_auto_source():
    """v1.0 M1.1 (Anti-overfit + Drift DOUBLE-CITED): no
    auto-generated source may produce >70% of REGISTRY. 10 specs,
    9 from github-search = 90% > 70% cap → reject."""
    from dataclasses import replace
    specs = tuple(
        replace(
            _spec(
                f"k-{i}",
                clone_url=f"https://github.com/o/r-{i}",
                bug_category=(
                    ["off_by_one", "type_error", "logic_inversion"][i % 3]
                ),
            ),
            source_name=("github-search" if i < 9 else "swebench-lite"),
        )
        for i in range(10)
    )
    with pytest.raises(RegistryValidationError, match="per-source cap"):
        validate_registry(specs)


def test_validator_accepts_auto_source_at_cap_boundary():
    """Exactly at 70% cap (7 of 10 from one source) — passes.
    Cap is `>`, not `>=`."""
    from dataclasses import replace
    specs = tuple(
        replace(
            _spec(
                f"k-{i}",
                clone_url=f"https://github.com/o/r-{i}",
                bug_category=(
                    ["off_by_one", "type_error", "logic_inversion"][i % 3]
                ),
            ),
            source_name=(
                "github-search" if i < 7 else "swebench-lite"
            ),
        )
        for i in range(10)
    )
    validate_registry(specs)  # no exception


def test_validator_exempts_hand_curated_specs_from_source_cap():
    """v1.0 M1.1: source_name=None (hand-curated) is EXEMPT from
    the per-source cap. The v0.9 design ships a 100%-hand-curated
    REGISTRY by default; the cap is intended for the AUTO-source
    dominance failure mode v1.0 introduces. Legacy registries
    must continue to validate."""
    specs = tuple(
        _spec(
            f"k-{i}",
            clone_url=f"https://github.com/o/r-{i}",
            bug_category=(
                ["off_by_one", "type_error", "logic_inversion"][i % 3]
            ),
        )
        for i in range(5)
    )
    # All have source_name=None — 100% hand-curated. Passes.
    validate_registry(specs)


def test_validator_caps_auto_source_even_with_hand_curated_mixed_in():
    """Mixed: 5 hand-curated (None) + 8 github-search. Hand-curated
    don't count toward the source cap denominator-of-named-sources
    BUT the cap is computed against total registry size. 8/13 = 62%
    of total < 70% → passes. If we had 10/13 = 77% → fails."""
    from dataclasses import replace
    specs_pass = tuple(
        replace(
            _spec(
                f"k-{i}",
                clone_url=f"https://github.com/o/r-{i}",
                bug_category=(
                    ["off_by_one", "type_error", "logic_inversion"][i % 3]
                ),
            ),
            # 5 hand-curated, 8 github-search → 8/13 ≈ 62% ≤ 70%
            source_name=(None if i < 5 else "github-search"),
        )
        for i in range(13)
    )
    validate_registry(specs_pass)  # no exception
    # Now 3 hand-curated, 10 github-search → 10/13 ≈ 77% > 70%
    specs_fail = tuple(
        replace(
            _spec(
                f"k-{i}",
                clone_url=f"https://github.com/o/r-{i}",
                bug_category=(
                    ["off_by_one", "type_error", "logic_inversion"][i % 3]
                ),
            ),
            source_name=(None if i < 3 else "github-search"),
        )
        for i in range(13)
    )
    with pytest.raises(RegistryValidationError, match="per-source cap"):
        validate_registry(specs_fail)


def test_live_registry_entries_have_bug_category_evidence():
    """Companion to test_live_registry_entries_have_bug_category:
    every REGISTRY entry must have non-empty evidence too. Pre-M4.1,
    the empty-case concession would have allowed a single spec with
    just a category and no evidence to ship as 'validated.'"""
    for spec in REGISTRY:
        evidence = (spec.bug_category_evidence or "").strip()
        assert evidence, (
            f"REGISTRY entry {spec.key!r} has bug_category set but "
            f"bug_category_evidence empty. Rule 1b requires every "
            f"entry to cite WHY the category tag is correct."
        )
