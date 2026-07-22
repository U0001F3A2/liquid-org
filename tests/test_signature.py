"""Signature extraction tests — fake LLM, schema validation."""

from __future__ import annotations

import json
import os
import time

import pytest

from liquid_org.composition import signature as signature_mod
from liquid_org.composition.signature import SignatureCache, extract_signature


class FakeLLM:
    def __init__(self, response: str) -> None:
        self.response = response

    def __call__(self, prompt: str, *, max_tokens: int = 2048, **kwargs) -> str:
        return self.response


def _ok_response(**overrides) -> str:
    base = {
        "embedding": "Refactor the authentication module for clarity.",
        "tool_requirements": ["pytest", "ruff"],
        "decision_depth": "multi-step",
        "output_modality": "code-patch",
    }
    base.update(overrides)
    return json.dumps(base)


def test_happy_path_returns_typed_signature():
    sig = extract_signature("Refactor auth/login.py", client=FakeLLM(_ok_response()))
    assert sig["decision_depth"] == "multi-step"
    assert sig["output_modality"] == "code-patch"
    assert "pytest" in sig["tool_requirements"]
    assert sig["embedding"].endswith(".")


def test_rejects_invalid_decision_depth():
    bad = _ok_response(decision_depth="ultra")
    with pytest.raises(ValueError, match="decision_depth"):
        extract_signature("x", client=FakeLLM(bad))


def test_rejects_invalid_output_modality():
    bad = _ok_response(output_modality="something-else")
    with pytest.raises(ValueError, match="output_modality"):
        extract_signature("x", client=FakeLLM(bad))


def test_rejects_missing_keys():
    partial = json.dumps({"embedding": "x", "tool_requirements": []})
    with pytest.raises(ValueError, match="missing"):
        extract_signature("x", client=FakeLLM(partial))


def test_rejects_empty_embedding():
    bad = _ok_response(embedding="   ")
    with pytest.raises(ValueError, match="embedding"):
        extract_signature("x", client=FakeLLM(bad))


def test_strips_markdown_fences():
    fenced = f"```json\n{_ok_response()}\n```"
    sig = extract_signature("x", client=FakeLLM(fenced))
    assert sig["decision_depth"] == "multi-step"


def test_extract_signature_passes_temperature_zero():
    """Determinism: same task description must always produce the same
    signature. extract_signature MUST pass temperature=0.0 to the LLM."""

    seen_kwargs = {}

    class Recording:
        def __call__(self, prompt, *, max_tokens=2048, **kwargs):
            seen_kwargs.update(kwargs)
            return _ok_response()

    extract_signature("anything", client=Recording())
    assert seen_kwargs.get("temperature") == 0.0


# --- v1.5 ROLLBACK-2 cache-leak tripwires -----------------------------------
# The persisted cache file must NOT contain any of the embedding text — that
# field is a one-sentence restatement of the raw task description, so writing
# it to disk would leak the task in plaintext if `.cache/` ever got staged
# (e.g. a `git add -A` inside a freshly-cut self-mod worktree before this
# session's `.gitignore` update has merged into `main`). See ROLLBACK-2.


_LEAKY_EMBEDDING = "Refactor the authentication module for clarity."
_LEAKY_TASK = "Refactor auth/login.py for clarity"


def test_cache_put_does_not_persist_embedding(tmp_path):
    """Tripwire: the embedding text must never appear in the on-disk
    cache payload. We pick a distinctive substring of the embedding
    (not a common English word) and grep the cache file for it.

    If a future refactor reintroduces the embedding in `SignatureCache.put`,
    this test fails loudly with a security-coded message — much louder
    than the schema-validation tests that would still pass."""
    cache = SignatureCache(cache_dir=tmp_path)
    sig = extract_signature(
        _LEAKY_TASK,
        client=FakeLLM(_ok_response(embedding=_LEAKY_EMBEDDING)),
        cache=cache,
    )
    assert sig["embedding"] == _LEAKY_EMBEDDING  # in-memory result OK

    cache_files = list(tmp_path.rglob("*.json"))
    assert cache_files, "SignatureCache.put did not write a cache file"

    raw = cache_files[0].read_text(encoding="utf-8")
    assert "authentication module" not in raw, (
        f"SECURITY REGRESSION: embedding text leaked to disk at "
        f"{cache_files[0]}; contents:\n{raw}"
    )
    # Also assert the raw task description itself is not present (the
    # cache filename is a hash, so the task should not appear in the
    # payload either).
    assert "auth/login.py" not in raw


def test_cache_get_rehydrates_embedding_field(tmp_path):
    """Cache hits must still return a TaskSignature whose `embedding` key
    exists (downstream consumers — matcher prompt, FTS embedding column,
    `_fetch_candidates` — read it via `.get("embedding", "")`). After the
    leak fix, the persisted payload omits the field, so `get()` MUST
    rehydrate it with a default empty string."""
    cache = SignatureCache(cache_dir=tmp_path)
    extract_signature(
        _LEAKY_TASK,
        client=FakeLLM(_ok_response(embedding=_LEAKY_EMBEDDING)),
        cache=cache,
    )
    hit = cache.get(_LEAKY_TASK)
    assert hit is not None
    assert "embedding" in hit  # key present
    assert isinstance(hit["embedding"], str)  # right type
    assert hit["embedding"] == ""  # rehydrated as empty (default sentinel)
    # The non-leaky fields must round-trip exactly.
    assert hit["decision_depth"] == "multi-step"
    assert hit["output_modality"] == "code-patch"
    assert hit["tool_requirements"] == ["pytest", "ruff"]


# --- v1.5 COMPOUNDING-1 cache key coverage + TTL + payload version ---------
# Prior to compounding-1, the SignatureCache key covered ONLY the prompt
# text — not the enum sets, not the TaskSignature field set, no TTL, no
# payload version. A widening of `_VALID_DECISION_DEPTH` (or any future
# schema break) would silently rehydrate stale entries pinned by the very
# first stochastic CLI extraction. These tests pin the new behavior.


def _wrapped_payload(**overrides) -> dict:
    """Helper: build a wrapped on-disk payload matching the new shape."""
    inner = {
        "tool_requirements": ["pytest"],
        "decision_depth": "multi-step",
        "output_modality": "code-patch",
    }
    inner.update(overrides)
    return {"cache_version": 1, "signature": inner}


def test_schema_fingerprint_widening_invalidates_cache(tmp_path, monkeypatch):
    """Widening an enum (or adding a TaskSignature field) must yield a
    different cache path. We monkeypatch the module-level
    `_SCHEMA_FINGERPRINT` directly because the constant is computed at
    import time — replacing the source set after import has no effect on
    it."""
    cache = SignatureCache(cache_dir=tmp_path)
    task = "Refactor auth/login.py"
    original_path = cache._path(task)

    monkeypatch.setattr(
        signature_mod, "_SCHEMA_FINGERPRINT", "deadbeefdeadbeef"
    )
    widened_path = cache._path(task)

    assert original_path != widened_path, (
        "schema fingerprint must contribute to the cache path; otherwise "
        "schema widenings silently survive in old on-disk entries"
    )


def test_cache_version_bump_invalidates_old_payloads(tmp_path):
    """A payload written under cache_version=0 must be treated as miss
    when the cache is opened with cache_version=1. No coercion: the
    caller has to re-extract."""
    # Use cache_version=0 to write a path that's compatible with itself,
    # then re-open at cache_version=1.
    writer = SignatureCache(cache_dir=tmp_path, cache_version=0)
    task = "Some task that produces a stale payload"
    path = writer._path(task)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = _wrapped_payload()
    payload["cache_version"] = 0
    path.write_text(json.dumps(payload), encoding="utf-8")

    # Reader at the NEW cache_version sees the same path (path hash does
    # not include cache_version) but rejects the stale wrapped record.
    reader = SignatureCache(cache_dir=tmp_path, cache_version=1)
    assert reader._path(task) == path  # sanity: same path
    assert reader.get(task) is None


def test_max_age_s_treats_stale_payload_as_miss(tmp_path):
    """A payload older than `max_age_s` must be treated as miss. We
    backdate the file mtime with os.utime to simulate a stale entry."""
    cache = SignatureCache(cache_dir=tmp_path, max_age_s=60.0)
    task = "Task for TTL test"
    path = cache._path(task)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_wrapped_payload()), encoding="utf-8")

    # Backdate to 10 minutes ago.
    old = time.time() - 600.0
    os.utime(path, (old, old))

    assert cache.get(task) is None

    # Sanity: with no TTL, the same payload is a hit.
    no_ttl = SignatureCache(cache_dir=tmp_path)
    assert no_ttl.get(task) is not None


def test_legacy_unwrapped_payload_treated_as_miss(tmp_path):
    """Documents the policy: LEGACY unwrapped payloads (pre-compounding-1
    shape, just the inner fields with no `cache_version` wrapper) are
    NOT silently coerced. They are treated as miss, forcing a fresh
    extraction. Real users see a one-time invalidation."""
    cache = SignatureCache(cache_dir=tmp_path, cache_version=1)
    task = "Task with a legacy unwrapped payload on disk"
    path = cache._path(task)
    path.parent.mkdir(parents=True, exist_ok=True)
    legacy = {
        "tool_requirements": ["pytest"],
        "decision_depth": "multi-step",
        "output_modality": "code-patch",
    }
    path.write_text(json.dumps(legacy), encoding="utf-8")

    assert cache.get(task) is None


def test_wrapped_payload_round_trip_preserves_signature(tmp_path):
    """End-to-end: `put` writes the wrapped payload; `get` reads it back
    and rehydrates the embedding sentinel (rollback-2 still in effect).
    The non-embedding fields round-trip exactly."""
    cache = SignatureCache(cache_dir=tmp_path)
    task = "Refactor auth/login.py for clarity"
    extract_signature(
        task,
        client=FakeLLM(_ok_response()),
        cache=cache,
    )

    # The on-disk file must be wrapped.
    cache_files = list(tmp_path.rglob("*.json"))
    assert cache_files
    raw = json.loads(cache_files[0].read_text(encoding="utf-8"))
    assert raw["cache_version"] == 1
    assert "signature" in raw
    # rollback-2: inner must NOT contain the embedding key.
    assert "embedding" not in raw["signature"]

    hit = cache.get(task)
    assert hit is not None
    assert hit["decision_depth"] == "multi-step"
    assert hit["output_modality"] == "code-patch"
    assert hit["tool_requirements"] == ["pytest", "ruff"]
    # rollback-2: embedding rehydrated as sentinel.
    assert hit["embedding"] == ""
