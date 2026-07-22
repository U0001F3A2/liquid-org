"""Unit tests for liquid_org/store/artifacts.py."""

from __future__ import annotations

import json
from pathlib import Path

from liquid_org.store.artifacts import (
    build_parent_trace_for_reuse,
    build_trace_excerpt,
    graph_dir,
    load_messages,
    load_outcome,
    load_patch_diff,
    write_compose_artifacts,
    write_grader_artifact,
    write_outcome_artifact,
    write_patch_artifact,
)


def test_write_compose_artifacts_creates_three_files(tmp_path: Path):
    write_compose_artifacts(
        "g-test",
        signature={"embedding": "x", "tool_requirements": [], "decision_depth": "one-shot", "output_modality": "code-patch"},
        runtime_config={"runtime": "langgraph", "topology": "linear"},
        messages=[
            {"talent_id": "t-a", "node_label": "reader", "content": "hello"},
            {"talent_id": "t-b", "node_label": "proposer", "content": "world"},
        ],
        members={"reader": {"id": "t-a"}, "proposer": {"id": "t-b"}},
        root=tmp_path,
    )
    d = tmp_path / "g-test"
    assert (d / "signature.json").exists()
    assert (d / "runtime_config.json").exists()
    assert (d / "messages.jsonl").exists()

    # runtime_config should include members map
    rc = json.loads((d / "runtime_config.json").read_text())
    assert rc["members"] == {"reader": "t-a", "proposer": "t-b"}
    assert rc["topology"] == "linear"

    # messages.jsonl is one JSON per line
    lines = (d / "messages.jsonl").read_text().strip().splitlines()
    assert len(lines) == 2
    assert json.loads(lines[0])["content"] == "hello"


def test_write_patch_artifact_with_diff(tmp_path: Path):
    write_patch_artifact(
        "g-p",
        diff="--- a/foo\n+++ b/foo\n@@ -1 +1 @@\n-a\n+b\n",
        apply_ok=True,
        apply_message="applied",
        root=tmp_path,
    )
    d = tmp_path / "g-p"
    assert (d / "patch.diff").read_text().startswith("--- a/foo")
    meta = json.loads((d / "patch.meta.json").read_text())
    assert meta["apply_ok"] is True
    assert meta["diff_extracted"] is True


def test_write_patch_artifact_no_diff_writes_explanation(tmp_path: Path):
    write_patch_artifact(
        "g-nodiff",
        diff=None,
        apply_ok=False,
        apply_message="proposer emitted no detectable diff",
        root=tmp_path,
    )
    body = (tmp_path / "g-nodiff" / "patch.diff").read_text()
    assert "no diff extracted" in body
    meta = json.loads((tmp_path / "g-nodiff" / "patch.meta.json").read_text())
    assert meta["apply_ok"] is False
    assert meta["diff_extracted"] is False


def test_write_grader_artifact_roundtrip(tmp_path: Path):
    write_grader_artifact(
        "g-g",
        ruff_ok=True,
        pytest_ok=False,
        ast_validation={"foo.py": {"add": {"function_preserved": True, "signature_match": True, "node_count_delta": 0}}},
        raw={"ruff": "ok", "pytest": "FAILED"},
        root=tmp_path,
    )
    data = json.loads((tmp_path / "g-g" / "grader.json").read_text())
    assert data["ruff_ok"] is True
    assert data["pytest_ok"] is False
    assert data["raw"]["pytest"] == "FAILED"


def test_write_outcome_artifact_roundtrip(tmp_path: Path):
    write_outcome_artifact(
        "g-o",
        raw_outcome={"axes": {"composite": 0.5}, "change_applied": True, "task_class": "code_refactor"},
        normalized={"composite": 0.0, "ruff": 0.0, "pytest": 0.0, "ast": 0.0},
        root=tmp_path,
    )
    data = load_outcome("g-o", root=tmp_path)
    assert data is not None
    assert data["raw_outcome"]["axes"]["composite"] == 0.5
    assert data["normalized"]["composite"] == 0.0


def test_load_messages_returns_empty_when_missing(tmp_path: Path):
    assert load_messages("g-missing", root=tmp_path) == []


def test_build_trace_excerpt_returns_none_when_no_messages(tmp_path: Path):
    assert build_trace_excerpt("g-empty", root=tmp_path) is None


def test_build_trace_excerpt_includes_messages_and_outcome(tmp_path: Path):
    write_compose_artifacts(
        "g-tr",
        signature={"embedding": "x", "tool_requirements": [], "decision_depth": "one-shot", "output_modality": "code-patch"},
        runtime_config={"runtime": "langgraph", "topology": "linear"},
        messages=[
            {"talent_id": "t-reader", "node_label": "reader", "content": "FILE_OVERVIEW"},
            {"talent_id": "t-proposer", "node_label": "proposer", "content": "PROPOSED_DIFF"},
        ],
        members={"reader": {"id": "t-reader"}, "proposer": {"id": "t-proposer"}},
        root=tmp_path,
    )
    write_outcome_artifact(
        "g-tr",
        raw_outcome={"axes": {"composite": 1.0, "ruff": 1.0, "pytest": 1.0, "ast": 1.0}, "change_applied": True},
        normalized={"composite": 0.0},
        root=tmp_path,
    )
    excerpt = build_trace_excerpt("g-tr", root=tmp_path)
    assert excerpt is not None
    assert "FILE_OVERVIEW" in excerpt
    assert "PROPOSED_DIFF" in excerpt
    assert "change_applied=True" in excerpt
    assert "composite=1.0" in excerpt


def test_build_trace_excerpt_truncates_long_messages(tmp_path: Path):
    long_content = "x" * 5000
    write_compose_artifacts(
        "g-long",
        signature={"embedding": "x", "tool_requirements": [], "decision_depth": "one-shot", "output_modality": "code-patch"},
        runtime_config={"runtime": "langgraph", "topology": "linear"},
        messages=[{"talent_id": "t-x", "node_label": "x", "content": long_content}],
        members={"x": {"id": "t-x"}},
        root=tmp_path,
    )
    excerpt = build_trace_excerpt("g-long", root=tmp_path, max_chars_per_message=200)
    assert excerpt is not None
    # The truncation marker should be present.
    assert "(truncated)" in excerpt
    # Total length is bounded.
    assert len(excerpt) < 5000


def test_graph_dir_uses_provided_root(tmp_path: Path):
    d = graph_dir("g-x", root=tmp_path)
    assert d == tmp_path / "g-x"


# ---------------------------------------------------------------------------
# v0.6.2: load_patch_diff + build_parent_trace_for_reuse
# ---------------------------------------------------------------------------


def test_load_patch_diff_returns_none_when_missing(tmp_path: Path):
    """No patch.diff on disk → None (not a crash, not an empty string)."""
    assert load_patch_diff("g-nope", root=tmp_path) is None


def test_load_patch_diff_returns_none_for_no_diff_placeholder(tmp_path: Path):
    """`write_patch_artifact(diff=None, ...)` writes a placeholder file
    starting with `# no diff extracted:`. That's not real fidelity content;
    `load_patch_diff` must filter it out so the parent_trace path can
    fall back to the message excerpt."""
    write_patch_artifact(
        "g-noop",
        diff=None,
        apply_ok=False,
        apply_message="proposer emitted no detectable diff",
        root=tmp_path,
    )
    assert load_patch_diff("g-noop", root=tmp_path) is None


def test_load_patch_diff_returns_content_for_real_diff(tmp_path: Path):
    diff = (
        "--- a/auth.py\n"
        "+++ b/auth.py\n"
        "@@ -1,8 +1,7 @@\n"
        " def login(user):\n"
        "-    return {'a': 1, 'b': 2, 'c': 3}\n"
        "+    return dict(a=1, b=2, c=3)\n"
    )
    write_patch_artifact(
        "g-real",
        diff=diff,
        apply_ok=True,
        apply_message="applied",
        root=tmp_path,
    )
    assert load_patch_diff("g-real", root=tmp_path) == diff


def test_build_parent_trace_includes_canonical_patch_verbatim(tmp_path: Path):
    """v0.6.2 fix: the canonical patch.diff must appear in the parent_trace
    BYTE-EXACT (no per-message truncation, no character cap inside the
    diff body). This is the regression test for the dict-key truncation
    bug — a long-enough diff that would have been mid-hunk truncated by
    the matcher-grade excerpt must come through whole here."""
    # Force the excerpt path to materialize too, so we exercise the
    # combined branch — long enough proposer message that build_trace_excerpt
    # would truncate it.
    long_content = "PROPOSER PROSE " * 100  # ~1500 chars, > 600-char cap
    write_compose_artifacts(
        "g-fix",
        signature={"embedding": "x", "tool_requirements": [], "decision_depth": "one-shot", "output_modality": "code-patch"},
        runtime_config={"runtime": "langgraph", "topology": "linear"},
        messages=[{"talent_id": "t-p", "node_label": "proposer", "content": long_content}],
        members={"proposer": {"id": "t-p"}},
        root=tmp_path,
    )
    diff = (
        "--- a/file.py\n+++ b/file.py\n"
        "@@ -1,12 +1,11 @@\n"
        " def foo():\n"
        "-    return {'k1': 1, 'k2': 2, 'k3': 3, 'k4': 4, 'k5': 5}\n"
        "+    return dict(k1=1, k2=2, k3=3, k4=4, k5=5)\n"
    )
    write_patch_artifact(
        "g-fix", diff=diff, apply_ok=True, apply_message="applied", root=tmp_path,
    )

    trace = build_parent_trace_for_reuse("g-fix", root=tmp_path)
    assert trace is not None
    # Every byte of the canonical diff is present, verbatim.
    assert diff in trace, "canonical patch.diff was truncated or transformed"
    # And we labeled it so the talent can find the diff block in the prompt.
    assert "canonical patch.diff" in trace


def test_build_parent_trace_falls_back_to_excerpt_when_no_patch(tmp_path: Path):
    """When `patch.diff` is absent (older graphs, no-diff outcomes), the
    parent_trace must still return SOMETHING — the matcher-grade excerpt
    — rather than None. Otherwise we'd silently strip context the child
    talent could still benefit from."""
    write_compose_artifacts(
        "g-noop",
        signature={"embedding": "x", "tool_requirements": [], "decision_depth": "one-shot", "output_modality": "code-patch"},
        runtime_config={"runtime": "langgraph", "topology": "linear"},
        messages=[{"talent_id": "t-r", "node_label": "reader", "content": "looked at the file"}],
        members={"reader": {"id": "t-r"}},
        root=tmp_path,
    )
    write_patch_artifact(
        "g-noop", diff=None, apply_ok=False, apply_message="no diff",
        root=tmp_path,
    )

    trace = build_parent_trace_for_reuse("g-noop", root=tmp_path)
    assert trace is not None
    assert "reader" in trace
    assert "canonical patch.diff" not in trace


def test_build_parent_trace_keeps_oversized_patch_intact(tmp_path: Path):
    """If patch.diff alone exceeds max_total_chars, we ship it WHOLE rather
    than truncate. The whole point of v0.6.2 is that we never break a
    unified diff mid-hunk; the budget exists to bound prompt size, but
    the patch is non-negotiable. The excerpt is dropped instead — the
    child can recover prose context from elsewhere, the patch bytes have
    no other source."""
    huge_diff = "--- a/x\n+++ b/x\n" + ("@@ -1 +1 @@\n-foo\n+bar\n" * 500)
    assert len(huge_diff) > 8000  # confirms the test exercises the path
    write_patch_artifact(
        "g-huge", diff=huge_diff, apply_ok=True, apply_message="applied",
        root=tmp_path,
    )
    # Also write a message excerpt so the combined branch would normally fire.
    write_compose_artifacts(
        "g-huge",
        signature={"embedding": "x", "tool_requirements": [], "decision_depth": "one-shot", "output_modality": "code-patch"},
        runtime_config={"runtime": "langgraph", "topology": "linear"},
        messages=[{"talent_id": "t-r", "node_label": "reader", "content": "short prose"}],
        members={"reader": {"id": "t-r"}},
        root=tmp_path,
    )

    trace = build_parent_trace_for_reuse("g-huge", root=tmp_path, max_total_chars=8000)
    assert trace is not None
    # Patch is fully present, byte-exact.
    assert huge_diff in trace
    # Excerpt was dropped to make room for the patch.
    assert "reader" not in trace
