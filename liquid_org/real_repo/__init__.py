"""v0.9 real-repo bug-fix infrastructure.

Per `references/v0.9_design.md` shape (b): the system composes against
external Python repositories (not toy fixtures) where a specific test is
known to fail at a pinned commit SHA, produces a patch, and is graded
on whether the bug-repro test goes red→green and the regression-subset
stays green.

Modules (v0.9 M4 status — spec, bootstrap, registry land; the M5
`real_repo_dogfood.py` wraps all three):

- `spec` — `RepoSpec` + `BugCategory` enum + `RepoCheckout`.
- `bootstrap` — `bootstrap_repo(spec) -> RepoCheckout` that clones at
  the pin SHA, caches under `.claude/real_repo_cache/`, and verifies
  the bug actually reproduces before handing the checkout to the loop.
- `registry` — curated `REGISTRY` tuple of bug-fix specs +
  `validate_registry(specs)` diversity-invariant validator.

Anti-overfit invariant (memory: anti-overfit-diverse-tasks): the
real-repo stream is ADDITIVE — runs alongside the existing toy-task
dogfood and self-mod loop, not as a replacement.
"""

from liquid_org.real_repo.bootstrap import bootstrap_repo
from liquid_org.real_repo.registry import (
    REGISTRY,
    RegistryValidationError,
    validate_default_registry,
    validate_registry,
)
from liquid_org.real_repo.spec import BugCategory, RepoCheckout, RepoSpec

# v0.9 M4.1 (Adv M4 #5): import-time invariant. `validate_default_registry`
# was dead code pre-M4.1 — no production caller, only tests. A bad REGISTRY
# could ship green if the operator skipped the test suite. Wiring it to
# import time fails LOUDLY at the boundary: any code path that imports
# `liquid_org.real_repo` (which includes the M5 dogfood script, the loop,
# CI, etc.) is forced through the validator.
#
# Empty REGISTRY passes silently per the M4 ship-the-framework-first
# concession; populated REGISTRY runs the full 4-rule check at every
# import. The validator is cheap (<1ms even at expected 5-8 spec
# size), so import-time call is correct.
validate_default_registry()


__all__ = [
    "BugCategory",
    "REGISTRY",
    "RegistryValidationError",
    "RepoCheckout",
    "RepoSpec",
    "bootstrap_repo",
    "validate_registry",
]
