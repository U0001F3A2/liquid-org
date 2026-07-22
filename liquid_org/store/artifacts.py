"""Per-graph filesystem artifacts — the v0.2 richer-feedback substrate.

Meta-Harness Table 3 evidence: full execution traces beat compressed scores
by ~15 median points. liquid-org's recorder previously wrote ~50 bytes of
normalized outcome per graph; this module adds a filesystem layout the
matcher (and future composers) can `grep`/`cat` through.

Layout on disk (default location: project_root/liquid_artifacts/g-<id>/):

    g-<id>/
      signature.json        — task_signature_v2 dict
      runtime_config.json   — topology + members (talent_id per node_label)
      messages.jsonl        — one JSON object per line; full state.messages
      patch.diff            — proposer's emitted diff (or omitted if none)
      grader.json           — grader axes + raw stdout (when graded)
      outcome.json          — recorder blob (composite, z-scores, change_applied)

All writes are idempotent — re-recording a graph overwrites grader.json and
outcome.json but never touches the original messages.jsonl. The recorder
appends a fresh `regraded_at` field if it sees an existing grader.json.

Trace serialization: each msg in messages.jsonl is a dict with
`talent_id`, `node_label`, `content`. Content can be long; we don't
truncate at write time (matcher will sample if needed).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

DEFAULT_ARTIFACTS_DIRNAME = "liquid_artifacts"


def default_artifacts_root(project_root: Path | None = None) -> Path:
    """Project-rooted default. Falls back to cwd if no pyproject.toml found."""
    if project_root is not None:
        return project_root / DEFAULT_ARTIFACTS_DIRNAME

    cwd = Path.cwd().resolve()
    p = cwd
    while True:
        if (p / "pyproject.toml").exists():
            return p / DEFAULT_ARTIFACTS_DIRNAME
        if p == p.parent:
            return cwd / DEFAULT_ARTIFACTS_DIRNAME
        p = p.parent


def graph_dir(graph_id: str, *, root: Path | None = None) -> Path:
    root = root or default_artifacts_root()
    return root / graph_id


def write_compose_artifacts(
    graph_id: str,
    *,
    signature: dict,
    runtime_config: dict,
    messages: list[dict],
    members: dict[str, dict],
    root: Path | None = None,
) -> Path:
    """Write the immutable-after-run artifacts: signature, runtime, messages.

    Called by the orchestrator immediately after compose_and_run completes.
    Returns the graph's artifacts directory.
    """
    d = graph_dir(graph_id, root=root)
    d.mkdir(parents=True, exist_ok=True)

    (d / "signature.json").write_text(json.dumps(dict(signature), indent=2))

    # Persist (topology name + node-label → talent_id) so the matcher can
    # see exactly which team was assembled without joining org_nodes.
    config_with_members = {
        **runtime_config,
        "members": {label: t["id"] for label, t in members.items()},
    }
    (d / "runtime_config.json").write_text(json.dumps(config_with_members, indent=2))

    with (d / "messages.jsonl").open("w") as f:
        for msg in messages:
            f.write(json.dumps(msg, ensure_ascii=False) + "\n")

    return d


def write_patch_artifact(
    graph_id: str,
    *,
    diff: str | None,
    apply_ok: bool,
    apply_message: str,
    root: Path | None = None,
) -> None:
    """Persist the proposer's emitted patch + apply outcome.

    `diff` may be None when the proposer emitted no detectable diff; we still
    write a `patch.diff` containing the apply_message so downstream tooling
    has something to read.
    """
    d = graph_dir(graph_id, root=root)
    d.mkdir(parents=True, exist_ok=True)
    body = diff if diff is not None else f"# no diff extracted: {apply_message}\n"
    (d / "patch.diff").write_text(body)
    (d / "patch.meta.json").write_text(
        json.dumps(
            {
                "apply_ok": apply_ok,
                "apply_message": apply_message,
                "diff_extracted": diff is not None,
            },
            indent=2,
        )
    )


def write_grader_artifact(
    graph_id: str,
    *,
    ruff_ok: bool,
    pytest_ok: bool,
    ast_validation: dict,
    raw: dict[str, Any],
    root: Path | None = None,
) -> None:
    d = graph_dir(graph_id, root=root)
    d.mkdir(parents=True, exist_ok=True)
    (d / "grader.json").write_text(
        json.dumps(
            {
                "ruff_ok": ruff_ok,
                "pytest_ok": pytest_ok,
                "ast_validation": ast_validation,
                "raw": raw,
            },
            indent=2,
        )
    )


def write_outcome_artifact(
    graph_id: str,
    *,
    raw_outcome: dict,
    normalized: dict,
    root: Path | None = None,
) -> None:
    d = graph_dir(graph_id, root=root)
    d.mkdir(parents=True, exist_ok=True)
    (d / "outcome.json").write_text(
        json.dumps(
            {"raw_outcome": raw_outcome, "normalized": normalized},
            indent=2,
        )
    )


# ---------------------------------------------------------------------------
# Read side — for the matcher and future composers
# ---------------------------------------------------------------------------


def load_messages(graph_id: str, *, root: Path | None = None) -> list[dict]:
    """Read messages.jsonl back as a list. Empty list if the file is missing."""
    path = graph_dir(graph_id, root=root) / "messages.jsonl"
    if not path.exists():
        return []
    out: list[dict] = []
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return out


def load_outcome(graph_id: str, *, root: Path | None = None) -> dict | None:
    path = graph_dir(graph_id, root=root) / "outcome.json"
    if not path.exists():
        return None
    return json.loads(path.read_text())


def load_patch_diff(graph_id: str, *, root: Path | None = None) -> str | None:
    """Read the canonical patch.diff bytes for a graph.

    Returns None when:
      - patch.diff doesn't exist (graphs persisted before v0.2.x, or proposer
        never reached the patch-write step), OR
      - the file is the `"# no diff extracted: ..."` placeholder that
        `write_patch_artifact` lays down when the proposer emitted no
        detectable diff. That placeholder has no fidelity value for a child
        attempting to reuse the parent's patch.
    """
    path = graph_dir(graph_id, root=root) / "patch.diff"
    if not path.exists():
        return None
    content = path.read_text()
    if content.startswith("# no diff extracted:"):
        return None
    return content


def build_trace_excerpt(
    graph_id: str,
    *,
    root: Path | None = None,
    max_chars_per_message: int = 600,
    max_total_chars: int = 4000,
) -> str | None:
    """Build a compact human-readable trace excerpt for the matcher prompt.

    Returns None when no messages.jsonl exists (e.g. graphs persisted before
    v0.2). The excerpt is bounded — individual messages truncated to
    `max_chars_per_message`, total to `max_total_chars`. The bound exists
    because the matcher prompt packs N candidates side-by-side.
    """
    messages = load_messages(graph_id, root=root)
    if not messages:
        return None

    parts: list[str] = []
    total = 0
    for msg in messages:
        label = msg.get("node_label", "?")
        tid = msg.get("talent_id", "?")
        content = (msg.get("content") or "").strip()
        if len(content) > max_chars_per_message:
            content = content[: max_chars_per_message - 12] + "…(truncated)"
        chunk = f"--- {label} ({tid}) ---\n{content}\n"
        if total + len(chunk) > max_total_chars:
            parts.append(f"…(omitted {len(messages) - len(parts)} more messages)")
            break
        parts.append(chunk)
        total += len(chunk)

    outcome = load_outcome(graph_id, root=root)
    if outcome:
        raw = outcome.get("raw_outcome", {})
        axes = raw.get("axes", {})
        change_applied = raw.get("change_applied")
        parts.append(
            f"--- outcome ---\n"
            f"change_applied={change_applied}  "
            f"composite={axes.get('composite')}  "
            f"ruff={axes.get('ruff')}  "
            f"pytest={axes.get('pytest')}  "
            f"ast={axes.get('ast')}\n"
        )

    return "\n".join(parts)


def build_parent_trace_for_reuse(
    graph_id: str,
    *,
    root: Path | None = None,
    max_total_chars: int = 8000,
) -> str | None:
    """Build the parent_trace handed to the child compose_and_run's talents.

    Distinct from `build_trace_excerpt` (which serves the matcher with a
    compact summary across many candidates packed side-by-side). This call
    is consumed by exactly ONE child per compose, so it can afford full
    fidelity — and that fidelity matters because the talent's job is often
    to *reconstruct* the parent's patch, not just to understand the prose.

    v0.6.2 motivation: `build_trace_excerpt` caps each message at 600 chars.
    For code-patch tasks the parent's value lives in the unified diff
    inside the proposer message. The 600-char cap fires mid-hunk on most
    real refactor patches; the child sees a truncated header
    (`@@ -1,8 +1,7 @@\n def bui…(truncated)`), reconstructs the body
    from memory, and ships a diff with a different hunk header that no
    longer applies. Empirically: 50% of v0.6 dict-key-ordering ON trials
    hit this path; mean composite of 0.25 on reusers vs 1.0 elsewhere
    (see CHANGELOG v0.6.2 + diagnostic report on disk).

    Fix: include the canonical `patch.diff` from disk VERBATIM. The
    talent then sees the prose summary AND the byte-exact patch. No
    mid-hunk truncation possible because `patch.diff` is not subject to
    `max_chars_per_message`; only the budget for the whole concatenation
    applies, and we never split a `patch.diff` — when the budget is too
    small for both, we drop the excerpt and keep the patch (patch is
    load-bearing for fidelity; excerpt is recoverable from the matcher's
    own view of the same graph).

    Returns None when neither a patch.diff nor a messages-derived excerpt
    is available (truly empty graph artifacts dir).
    """
    excerpt = build_trace_excerpt(graph_id, root=root)
    patch = load_patch_diff(graph_id, root=root)

    if patch is None:
        return excerpt  # may itself be None — caller handles

    patch_section = f"--- canonical patch.diff ---\n{patch}"

    # Oversized patch alone exceeds budget: ship the full patch regardless.
    # Truncating it would re-introduce the exact bug we're fixing.
    if len(patch_section) >= max_total_chars:
        return patch_section

    if excerpt is None:
        return patch_section

    combined = f"{excerpt}\n\n{patch_section}"
    if len(combined) <= max_total_chars:
        return combined

    # Both sections present but together they exceed the budget. The patch
    # is the high-fidelity artifact; the excerpt is approximate prose.
    # Drop the excerpt rather than truncating either.
    return patch_section
