"""v1.0 milestone modules.

  M1: sources.py — CandidateSource + SwebenchLiteSource + GitHubSearchSource
  M2: quality_classifier.py (deferred)
  M3: spec_synthesizer.py (deferred)
  M4: validate_spec_candidate.py (deferred)
  M5: ../../scripts/v1_refresh_registry.py (deferred)
  M6: threat_model.md (deferred — design doc, not code)

Each milestone adds its own module here without touching the
v0.9 surface (`liquid_org/real_repo/*`). The pipeline composes
left-to-right: source -> classifier -> synthesizer -> validator,
each layer narrows the candidate set.
"""

from liquid_org.tasks.v1.quality_classifier import (
    ClassificationResult,
    RUBRIC_CRITERIA,
    classify_candidate,
)
from liquid_org.tasks.v1.sources import (
    CandidateSource,
    GitHubSearchSource,
    RawCandidate,
    SwebenchLiteSource,
)

__all__ = [
    "CandidateSource",
    "ClassificationResult",
    "GitHubSearchSource",
    "RUBRIC_CRITERIA",
    "RawCandidate",
    "SwebenchLiteSource",
    "classify_candidate",
]
