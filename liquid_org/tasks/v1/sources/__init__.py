"""v1.0 M1 — candidate sources package.

Split out of the single `sources.py` file in v1.4-m6 (was 603 LOC
with 3 implementations in one file). Public API preserved via
re-exports; every existing `from liquid_org.tasks.v1.sources
import X` call site continues to work unchanged.

  - `base.py` — `RawCandidate` dataclass + `CandidateSource`
    Protocol + module-level constants
    (`LLM_TRAINING_CUTOFF_DATE`, `SWEBENCH_METADATA_KEYS`,
    `GITHUB_METADATA_KEYS`).
  - `swebench.py` — `SwebenchLiteSource` + helpers
    (`_default_jsonl_loader`, `_swebench_row_to_candidate`).
  - `github.py` — `GitHubSearchSource` + helpers
    (`_default_github_fetcher`, `_github_item_to_candidate`).

New code SHOULD import from the per-file modules for clarity:
  from liquid_org.tasks.v1.sources.github import GitHubSearchSource
The package-level re-exports below exist for back-compat with
v1.0–v1.3 call sites; preserve them indefinitely.
"""

from __future__ import annotations

from liquid_org.tasks.v1.sources.base import (
    GITHUB_METADATA_KEYS,
    LLM_TRAINING_CUTOFF_DATE,
    SWEBENCH_METADATA_KEYS,
    CandidateSource,
    RawCandidate,
)
from liquid_org.tasks.v1.sources.github import (
    GitHubSearchSource,
    _default_github_fetcher,
    _github_item_to_candidate,
)
from liquid_org.tasks.v1.sources.swebench import (
    SwebenchLiteSource,
    _default_jsonl_loader,
    _swebench_row_to_candidate,
)

__all__ = [
    "GITHUB_METADATA_KEYS",
    "LLM_TRAINING_CUTOFF_DATE",
    "SWEBENCH_METADATA_KEYS",
    "CandidateSource",
    "GitHubSearchSource",
    "RawCandidate",
    "SwebenchLiteSource",
    # Internal helpers re-exported for test compatibility:
    "_default_github_fetcher",
    "_default_jsonl_loader",
    "_github_item_to_candidate",
    "_swebench_row_to_candidate",
]
