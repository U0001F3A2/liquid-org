"""task_signature_v2 extraction.

Turns a raw task description (English or Korean) into the 4-axis
`TaskSignature` dict the matcher and org store key on. The LLM call is
deliberately small — Haiku is the right tool: structured JSON output,
modest reasoning depth.

Schema (contract 02):
  {
    "embedding": str,                  # the task's canonical short description
    "tool_requirements": [str],        # e.g. ["pytest", "ruff", "gh"]
    "decision_depth": str,             # "one-shot" | "multi-step" | "debate"
    "output_modality": str             # "code-patch" | "report" | "diff+tests"
  }
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import TypedDict

from liquid_org.composition.llm import (
    AnthropicCaller,
    LLMCaller,
    _find_project_root,
    parse_json_response,
)


class TaskSignature(TypedDict):
    embedding: str
    tool_requirements: list[str]
    decision_depth: str
    output_modality: str


_VALID_DECISION_DEPTH = {"one-shot", "multi-step", "debate"}
_VALID_OUTPUT_MODALITY = {"code-patch", "report", "diff+tests"}

# v1.5 COMPOUNDING-1 (sec): the cache key MUST cover not just the prompt text
# but also the schema enums and the TaskSignature field set. Otherwise the
# first stochastic CLI extraction is pinned forever and silently survives
# schema widenings (a new decision_depth value, a new TaskSignature field).
# We fold these into a compact 16-hex fingerprint that gets mixed into every
# cache path. Schema-widening => new path => fresh cache; old path becomes
# unreferenced on disk (no destructive bulk invalidation).
#
# TASK_SIGNATURE_FIELDS is discovered from the TypedDict at import time, with
# a literal fallback so cross-Python-version differences in
# TypedDict.__annotations__ ordering can't drift the fingerprint silently.
# We sort() everything (sets and the field list) to defeat dict/set ordering
# nondeterminism.
try:
    TASK_SIGNATURE_FIELDS: tuple[str, ...] = tuple(
        sorted(TaskSignature.__annotations__.keys())
    )
except AttributeError:  # pragma: no cover — TypedDict without __annotations__
    TASK_SIGNATURE_FIELDS = (
        "decision_depth",
        "embedding",
        "output_modality",
        "tool_requirements",
    )

_SCHEMA_FINGERPRINT = hashlib.sha256(
    (
        ",".join(sorted(_VALID_DECISION_DEPTH))
        + "|"
        + ",".join(sorted(_VALID_OUTPUT_MODALITY))
        + "|"
        + ",".join(TASK_SIGNATURE_FIELDS)
    ).encode("utf-8")
).hexdigest()[:16]


EXTRACTION_PROMPT = """You extract a structured task signature from a free-text \
task description. Return STRICT JSON only (no fences, no prose) matching this schema:

{{
  "embedding": "<one-sentence canonical restatement of the task, present tense>",
  "tool_requirements": ["<concrete tool names>"],
  "decision_depth": "one-shot" | "multi-step" | "debate",
  "output_modality": "code-patch" | "report" | "diff+tests"
}}

Field rules:

- embedding: Rewrite the task as ONE sentence in third person, ≤25 words. Strip \
project-specific names if they're not load-bearing.

- tool_requirements: Concrete tool names actually needed to perform the task. \
Drawn from: pytest, ruff, gh, git, mypy, docker, bq, psql, curl, jq. \
Omit tools that are merely conceptually adjacent. Empty list is valid.

- decision_depth: Use this rubric strictly.
  * "one-shot"   = a single targeted change, no review needed.
  * "multi-step" = needs plan -> patch -> test -> review (or similar) chain.
  * "debate"    = outcome depends on argumentation between competing roles \
(proposer vs auditor, etc.). Use this only when there are genuine tradeoffs.

- output_modality:
  * "code-patch"  = code is the primary deliverable (a diff or new file).
  * "report"      = the deliverable is text/analysis, even if it inspects code.
  * "diff+tests"  = code AND new/updated tests together.

TASK:
{task}
"""


# Cache-invalidation fingerprint: a short hash of the extraction prompt is
# folded into every cache key, so editing EXTRACTION_PROMPT automatically
# invalidates stale entries — no manual version bump to forget.
SIGNATURE_PROMPT_VERSION = hashlib.sha256(EXTRACTION_PROMPT.encode("utf-8")).hexdigest()[:12]


class SignatureCache:
    """Disk-backed cache for `extract_signature`.

    Keyed by ``hash(prompt_version + task_description)``. Exists because the
    `claude -p` backend cannot pass ``temperature=0`` (no CLI flag), so
    identical tasks can yield drifting signatures — which would break the
    retrieval reproducibility the matcher relies on. Caching makes the first
    extraction authoritative and reused thereafter, restoring the invariant
    across processes.

    One JSON file per key, written atomically (tmp + rename) — no
    read-modify-write races across concurrent extractions.
    """

    def __init__(
        self,
        cache_dir: Path | str | None = None,
        *,
        max_age_s: float | None = None,
        cache_version: int = 1,
    ) -> None:
        if cache_dir is None:
            root = _find_project_root() or Path.cwd()
            cache_dir = root / ".cache" / "signatures"
        self._dir = Path(cache_dir)
        # v1.5 COMPOUNDING-1 (sec): optional TTL + explicit cache_version.
        # `max_age_s` lets callers expire entries by wall-clock age (mtime-
        # based). `cache_version` is an integer payload version stamped into
        # every wrapped record; bump it on a schema break so old payloads
        # are treated as miss instead of silently rehydrating.
        self._max_age_s = max_age_s
        self._cache_version = cache_version

    def _path(self, task_description: str) -> Path:
        # v1.5 COMPOUNDING-1 (sec): the path hash now folds in
        # `_SCHEMA_FINGERPRINT` alongside the prompt version and the task
        # description. A schema widening (new enum value, new TaskSignature
        # field) yields a fresh path; old files on disk become unreferenced
        # rather than being read back with a stale schema.
        h = hashlib.sha256()
        h.update(SIGNATURE_PROMPT_VERSION.encode("utf-8"))
        h.update(b"\x00")
        h.update(_SCHEMA_FINGERPRINT.encode("utf-8"))
        h.update(b"\x00")
        h.update(task_description.encode("utf-8"))
        return self._dir / f"{h.hexdigest()}.json"

    def get(self, task_description: str) -> TaskSignature | None:
        path = self._path(task_description)
        try:
            # v1.5 COMPOUNDING-1 (sec): TTL check via mtime. If `max_age_s`
            # is set and the file is older, treat as miss (the live caller
            # then re-extracts and put() rewrites with a fresh mtime).
            if self._max_age_s is not None:
                try:
                    mtime = path.stat().st_mtime
                except OSError:
                    return None
                if (time.time() - mtime) > self._max_age_s:
                    return None

            data = json.loads(path.read_text(encoding="utf-8"))

            # v1.5 COMPOUNDING-1 (sec): only the WRAPPED shape
            # {"cache_version": N, "signature": {...}} is honored.
            # - Mismatched cache_version => miss (no coercion).
            # - LEGACY unwrapped shape (the rollback-2 payload pre-
            #   compounding-1) => miss. We do NOT silently coerce, because
            #   an unwrapped file might have been written under a different
            #   _SCHEMA_FINGERPRINT than the current process. Forcing a
            #   re-extraction is the safe default; on real users' boxes
            #   this is a one-time invalidation.
            if not isinstance(data, dict):
                return None
            if "cache_version" not in data or "signature" not in data:
                return None
            if data.get("cache_version") != self._cache_version:
                return None
            inner = data["signature"]
            if not isinstance(inner, dict):
                return None

            # v1.5 ROLLBACK-2 (sec): cached inner payloads OMIT the
            # `embedding` field on disk — that field is a one-sentence
            # restatement of the task description, which would otherwise
            # leak the raw task in plaintext if a freshly-cut self-mod
            # worktree forgot to ignore .cache/ and ran `git add -A`.
            # Reinflate with an empty string here so the TypedDict shape
            # is preserved and downstream consumers (matcher prompt, FTS
            # embedding column, `_fetch_candidates` BM25 narrowing) see
            # the expected key. Empty string is the right sentinel —
            # `_fetch_candidates` skips BM25 narrowing on falsy
            # `query_text` (and falls back to the full bucket), and
            # `index_graph_signature` writes "" into the FTS column
            # unchanged.
            if "embedding" not in inner:
                inner["embedding"] = ""
            return _build_signature(inner, allow_empty_embedding=True)
        except (OSError, json.JSONDecodeError, ValueError):
            # Missing, unreadable, or malformed (e.g. hand-edited) -> miss.
            return None

    def put(self, task_description: str, signature: TaskSignature) -> None:
        self._dir.mkdir(parents=True, exist_ok=True)
        path = self._path(task_description)
        tmp = path.with_suffix(".json.tmp")
        # v1.5 ROLLBACK-2 (sec): strip `embedding` before persisting. The
        # embedding is a one-sentence canonical restatement of the raw
        # task description, so writing it to disk would leak the task
        # text in plaintext if .cache/ ever escapes into a commit (e.g.
        # `git add -A` inside a freshly-cut self-mod worktree whose
        # .gitignore hasn't been seeded yet). The cache's job is to pin
        # decision_depth / output_modality / tool_requirements across
        # drifting LLM calls — none of those depend on the embedding.
        # `get()` reinflates with a sentinel so the TypedDict shape and
        # `_build_signature` invariants are preserved on cache-hit.
        inner = {k: v for k, v in signature.items() if k != "embedding"}
        # v1.5 COMPOUNDING-1 (sec): wrap the (already-rollback-2-stripped)
        # inner signature in {"cache_version", "signature"} so future schema
        # breaks can bump cache_version and have old payloads treated as
        # miss in `get()`. The rollback-2 embedding strip happens BEFORE
        # wrapping, so the inner dict still never carries the embedding.
        wrapped = {"cache_version": self._cache_version, "signature": inner}
        tmp.write_text(json.dumps(wrapped, ensure_ascii=False), encoding="utf-8")
        tmp.replace(path)  # atomic on POSIX


def _build_signature(
    data: dict, *, allow_empty_embedding: bool = False
) -> TaskSignature:
    """Validate a parsed extraction payload into a `TaskSignature`.

    Raises `ValueError` on malformed output rather than coercing. Shared by
    the live extraction path and the cache's read-side validation, so a
    hand-edited or corrupted cache file is rejected exactly like a bad LLM
    response.

    `allow_empty_embedding` (v1.5 ROLLBACK-2): on the cache-load path, the
    persisted payload intentionally omits `embedding` (it leaks the raw
    task description in plaintext — see `SignatureCache.put`). The cache
    rehydrates the field as the empty string before calling this validator;
    the flag lets that single, controlled call site pass while keeping the
    live-LLM path strict (a model that returns an empty embedding is still
    a contract violation).
    """
    missing = {"embedding", "tool_requirements", "decision_depth", "output_modality"} - data.keys()
    if missing:
        raise ValueError(f"signature extraction missing keys: {missing}")

    embedding = data["embedding"]
    tools = data["tool_requirements"]
    depth = data["decision_depth"]
    modality = data["output_modality"]

    if not isinstance(embedding, str):
        raise ValueError(f"embedding must be a string; got {embedding!r}")
    if not embedding.strip() and not allow_empty_embedding:
        raise ValueError(f"embedding must be a non-empty string; got {embedding!r}")
    if not isinstance(tools, list) or not all(isinstance(t, str) for t in tools):
        raise ValueError(f"tool_requirements must be list[str]; got {tools!r}")
    if depth not in _VALID_DECISION_DEPTH:
        raise ValueError(
            f"decision_depth must be one of {sorted(_VALID_DECISION_DEPTH)}; got {depth!r}"
        )
    if modality not in _VALID_OUTPUT_MODALITY:
        raise ValueError(
            f"output_modality must be one of {sorted(_VALID_OUTPUT_MODALITY)}; got {modality!r}"
        )

    return TaskSignature(
        embedding=embedding.strip(),
        tool_requirements=tools,
        decision_depth=depth,
        output_modality=modality,
    )


def extract_signature(
    task_description: str,
    *,
    client: LLMCaller | None = None,
    cache: SignatureCache | None = None,
) -> TaskSignature:
    """Extract a `TaskSignature` from `task_description`.

    Validates the response shape and enums; raises `ValueError` on malformed
    output rather than coercing. Composition layer is the only caller.

    `cache` (optional): a `SignatureCache`. When supplied, a cache hit short-
    circuits the LLM call. This is load-bearing for the `claude -p` backend,
    which CANNOT pass `temperature=0` (no CLI flag) — caching makes the first
    extraction authoritative so identical tasks keep mapping to the same
    signature, preserving retrieval reproducibility. When `None`, behaves
    exactly as before (every call hits the model).
    """
    if cache is not None:
        hit = cache.get(task_description)
        if hit is not None:
            return hit

    caller = client or AnthropicCaller()
    # temperature=0.0: same task description must produce same signature.
    # The N=5 baseline (2026-05-14) caught this confound — decision_depth
    # was flipping LINEAR ↔ HUB for identical task descriptions because the
    # Anthropic API defaults to temperature=1.0. (CLI backends can't honor
    # this — see `cache`.)
    response_text = caller(
        EXTRACTION_PROMPT.format(task=task_description),
        max_tokens=512,
        temperature=0.0,
    )
    signature = _build_signature(parse_json_response(response_text))

    if cache is not None:
        cache.put(task_description, signature)
    return signature
