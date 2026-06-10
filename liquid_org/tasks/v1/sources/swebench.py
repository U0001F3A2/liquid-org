"""v1.0 M1 — SwebenchLiteSource (vendored SWE-bench-Lite snapshot reader).

Split out of `liquid_org/tasks/v1/sources.py` in v1.4-m6; original
module docstring + Protocol + RawCandidate now live in `base.py`.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Iterator
from pathlib import Path
from typing import Any, Callable

from liquid_org.security import sanitize_proposer_snapshot
from liquid_org.tasks.v1.sources.base import (
    SWEBENCH_METADATA_KEYS,
    RawCandidate,
)

_log = logging.getLogger(__name__)

# ===========================================================================
# SwebenchLiteSource
# ===========================================================================


class SwebenchLiteSource:
    """Vendored SWE-bench-Lite snapshot reader.

    SWE-bench-Lite is a curated dataset of ~300 Python bug-fix
    instances drawn from popular OSS projects (django, flask,
    matplotlib, requests, scikit-learn, sympy, etc.). Each entry
    has a pinned base commit, the failing test, and the canonical
    fixing diff. v1.0 vendors a JSON snapshot of this dataset and
    treats each row as a RawCandidate.

    The snapshot file is JSON Lines (one entry per line). Schema:
      {
        "instance_id":        "django__django-11099",
        "repo":               "django/django",
        "base_commit":        "<40-char SHA>",
        "patch":              "<unified diff>",
        "test_patch":         "<unified diff for test changes>",
        "problem_statement":  "<issue body>",
        "FAIL_TO_PASS":       ["test/path.py::test_name", ...],
        "PASS_TO_PASS":       ["test/path.py::test_name", ...],
        ...
      }
    """

    name = "swebench-lite"

    def __init__(
        self,
        snapshot_path: Path,
        *,
        loader: Callable[[Path], list[dict[str, Any]]] | None = None,
        max_per_repo: int | None = None,
    ) -> None:
        """`snapshot_path` is the path to the JSONL snapshot file.

        `loader` (test-injected) defaults to a JSONL parser. Tests
        can pass a callable that returns a list of dicts directly
        (e.g. constructed from in-memory fixtures) so they don't
        need to write a file.

        `max_per_repo` (v1.0 M1.1 — Goodhart reviewer #1): caps how
        many candidates this source emits from any single
        `repo_full_name`. None disables the cap (legacy). With a
        cap, a snapshot with 50 entries from `psf/requests` only
        emits the first N — the rest are skipped at the SOURCE
        layer instead of burning M2 classifier + M4 validator
        budget on candidates that will fail M4's diversity check
        anyway. The constant in `liquid_org.real_repo.registry`,
        DEFAULT_MAX_REPO_FRACTION (0.30), is the natural target
        cap; M5 refresh CLI should compute
        `max_per_repo = ceil(max_n * 0.30)` per cycle.
        """
        self._snapshot_path = snapshot_path
        self._loader = loader or _default_jsonl_loader
        self._max_per_repo = max_per_repo

    def iter_candidates(self, max_n: int) -> Iterator[RawCandidate]:
        rows = self._loader(self._snapshot_path)
        # v1.0 M1.1 (Compounding reviewer "one-bad-row halts
        # iterator" HIGH): a community-curated snapshot of ~300
        # entries realistically has 1 malformed row per refresh.
        # Pre-M1.1 the first KeyError killed the entire iteration
        # mid-stream — every refresh cycle would die on the same
        # row until manual intervention. M1.1 skips + logs + counts
        # malformed rows; only raises if MOST of the snapshot is
        # bad (threshold below).
        per_repo_count: dict[str, int] = {}
        skipped_malformed = 0
        skipped_repo_cap = 0
        emitted = 0
        for row in rows:
            if emitted >= max_n:
                break
            try:
                cand = _swebench_row_to_candidate(row)
            except KeyError as exc:
                skipped_malformed += 1
                _log.warning(
                    "SwebenchLiteSource: skipped malformed row "
                    "(missing required key %s): %r",
                    exc, row.get("instance_id", "<no-id>"),
                )
                continue
            if self._max_per_repo is not None:
                count = per_repo_count.get(cand.repo_full_name, 0)
                if count >= self._max_per_repo:
                    skipped_repo_cap += 1
                    continue
                per_repo_count[cand.repo_full_name] = count + 1
            emitted += 1
            yield cand
        # Loud failure ONLY if the snapshot is mostly broken.
        # Threshold is generous (>50% malformed) so the operator
        # gets to see partial progress before we raise.
        if skipped_malformed > 0:
            _log.info(
                "SwebenchLiteSource: %d/%d malformed rows skipped",
                skipped_malformed, len(rows),
            )
            if skipped_malformed > len(rows) / 2:
                raise ValueError(
                    f"SwebenchLiteSource: {skipped_malformed}/{len(rows)} "
                    f"rows were malformed (>50%) — snapshot is likely "
                    f"corrupted, not a couple of community-curation errors. "
                    f"Refusing to proceed; refresh the snapshot file."
                )
        if skipped_repo_cap > 0:
            _log.info(
                "SwebenchLiteSource: %d candidates skipped due to "
                "per-repo cap of %d",
                skipped_repo_cap, self._max_per_repo,
            )


def _default_jsonl_loader(path: Path) -> list[dict[str, Any]]:
    """Read a JSONL file and return a list of parsed dicts. Skips
    blank lines (operators often leave a trailing newline; cheap
    forgiveness)."""
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            stripped = line.strip()
            if not stripped:
                continue
            rows.append(json.loads(stripped))
    return rows


def _swebench_row_to_candidate(row: dict[str, Any]) -> RawCandidate:
    """Translate one SWE-bench-Lite row into a RawCandidate.

    Required fields (instance_id, repo, base_commit) raise KeyError
    if absent — caller (`SwebenchLiteSource.iter_candidates`) catches
    + skips + logs per the M1.1 skip-not-halt semantics.

    v1.0 M1.1 (Goodhart reviewer #3 HIGH): text fields go through
    `sanitize_proposer_snapshot` so a malicious OSS docstring or
    issue body containing `</repo-context>` + injection text can't
    propagate to the M2 classifier prompt. Same security primitive
    the v0.9.1 proposer brief uses.

    v1.0 M1.1 (Rollback reviewer #3): assembled source_metadata
    keys are asserted against the SWEBENCH_METADATA_KEYS constant.
    A typo-rename in M3 fires AssertionError instead of silently
    breaking the classifier with no test signal.
    """
    instance_id = row["instance_id"]
    repo = row["repo"]
    base_commit = row["base_commit"]
    raw_problem = row.get("problem_statement", "") or ""
    raw_patch = row.get("patch")
    metadata = {
        "test_patch": row.get("test_patch"),
        "PASS_TO_PASS": row.get("PASS_TO_PASS", []),
        "version": row.get("version"),
    }
    assert set(metadata) == set(SWEBENCH_METADATA_KEYS), (
        f"SWEBENCH_METADATA_KEYS drift: assembled "
        f"{set(metadata)} vs constant "
        f"{set(SWEBENCH_METADATA_KEYS)} — rename one or both."
    )
    return RawCandidate(
        source_id=f"swebench:{instance_id}",
        source_name="swebench-lite",
        repo_full_name=repo,
        issue_url=row.get("issue_url"),
        # v1.0 M1.1 sanitize: untrusted OSS text → fence-escape +
        # 64KB cap before it can flow to an LLM downstream.
        issue_title=sanitize_proposer_snapshot(
            raw_problem.split("\n", 1)[0][:200]
        ),
        issue_body=sanitize_proposer_snapshot(raw_problem),
        fixing_pr_url=row.get("pr_url"),
        base_commit_sha=base_commit,
        # The fixing diff is ALSO untrusted — a malicious snapshot
        # could embed prompt-injection in a "context" line.
        fixing_diff=(
            sanitize_proposer_snapshot(raw_patch)
            if raw_patch is not None else None
        ),
        failing_tests=tuple(row.get("FAIL_TO_PASS", [])),
        source_metadata=metadata,
        # v1.0 M2.1: SwebenchLite is 2023-2024 vintage; ALL entries
        # pre-date `LLM_TRAINING_CUTOFF_DATE` by construction.
        # contamination_risk=True ensures M2 classifier hard-fails
        # these and they never reach M3+M4. The operator can opt-in
        # by stratifying via `significance.py` on the contamination
        # flag if they want to use SwebenchLite for backtest cohorts.
        contamination_risk=True,
    )

