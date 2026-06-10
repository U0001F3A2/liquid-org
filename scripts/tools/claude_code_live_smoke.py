"""v1.5 live-model bridge smoke test — `claude -p` end-to-end.

Background: the project's direct-API credential is a Claude-Code-scoped
OAuth token (`sk-ant-oat...`) that the Anthropic SDK rejects with 401.
The v1.5 bridge routes the LLMCaller seam through the local `claude` CLI,
which authenticates with that same token and reaches a live model. This
script PROVES that path is alive on this machine — without it, every
LLM-dependent path is stub-driven (a long-standing v0.7+ blocker).

Two checks, both LIVE:
  (A) signature cache pins identical signature across two extractions.
      Cheap — ~1 model call.
  (B) full dogfood task end-to-end (LINEAR org, 4 talents on live Opus)
      produces a real grader composite. Expensive — ~5 model calls,
      ~$0.10–0.25, ~30–90s wall.

Run it when:
  - Verifying a fresh checkout / new machine can reach the live model.
  - After bumping ClaudeCodeCaller / SignatureCache or the CLI version.

Skip it from CI — this is a paid, non-deterministic live call. The
17 unit tests in `tests/test_claude_code_caller.py` cover the seam with
all subprocess calls mocked (no cost, no flake).

Usage:
    uv run python scripts/tools/claude_code_live_smoke.py
"""

from __future__ import annotations

import subprocess
import tempfile
import time
from pathlib import Path

from liquid_org.composition.llm import ClaudeCodeCaller
from liquid_org.composition.signature import SignatureCache, extract_signature
from liquid_org.dogfood import run_one_dogfood_task
from liquid_org.orchestrator import claude_code_llm_factory
from liquid_org.store.db import create_all, make_engine
from liquid_org.talents.seeds import seed_talents_into


def _bootstrap_repo(repo: Path) -> None:
    """A trivial repo with one function and one passing test."""
    repo.mkdir(parents=True, exist_ok=True)
    (repo / "math_pkg.py").write_text("def add(x, y):\n    return x+y\n")
    (repo / "test_math.py").write_text(
        "from math_pkg import add\n\ndef test_add():\n    assert add(2, 3) == 5\n"
    )
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    subprocess.run(["git", "add", "-A"], cwd=repo, check=True)
    subprocess.run(
        ["git", "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-q", "-m", "init"],
        cwd=repo, check=True,
    )


def main() -> None:
    task = "Reformat the add function to use a space around the + operator (x + y)."

    # (A) ----------------------------------------------------------------
    print("=== (A) signature cache against a LIVE call ===")
    with tempfile.TemporaryDirectory() as cd:
        cache = SignatureCache(cache_dir=Path(cd))
        sig_client = ClaudeCodeCaller(json_only=True)
        t0 = time.time()
        s1 = extract_signature(task, client=sig_client, cache=cache)
        t1 = time.time()
        s2 = extract_signature(task, client=sig_client, cache=cache)  # cache hit
        t2 = time.time()
        print(f"  live extract:  {t1 - t0:.1f}s -> {s1}")
        print(f"  cached extract:{t2 - t1:.3f}s -> {s2}")
        if s1 != s2:
            print("  FAIL: cache returned a different signature on hit")
            raise SystemExit(1)
        print("  PASS: cache pinned identical signature.")

    # (B) ----------------------------------------------------------------
    print("\n=== (B) full dogfood task via ClaudeCodeCaller (LIVE) ===")
    engine = make_engine("sqlite:///:memory:")
    create_all(engine)
    seed_talents_into(engine)

    with tempfile.TemporaryDirectory() as td:
        repo = Path(td) / "repo"
        _bootstrap_repo(repo)
        t0 = time.time()
        result = run_one_dogfood_task(
            task,
            repo,
            engine=engine,
            llm_factory=claude_code_llm_factory("opus"),
            signature_client=ClaudeCodeCaller(json_only=True),
            retrieval_enabled=False,  # fresh corpus; skip matcher for a minimal smoke
        )
        dt = time.time() - t0

    # The `normalized` axes are z-scores against a prior pool; with N=1 and
    # an in-memory DB they are cold-start 0.0 by design. The real signal is
    # the raw grader composite, derived from the frozen v0.1 formula
    # (ruff + pytest + ast) / 3.0 on the result's booleans.
    raw_composite = (
        float(result.ruff_ok)
        + float(result.pytest_ok)
        + (1.0 if all(
            fn.get("function_preserved") and fn.get("signature_match")
            for f in result.ast_validation.values()
            for fn in f.values()
        ) else 0.0)
    ) / 3.0

    print(f"  wall time: {dt:.1f}s")
    print(f"  graph_id: {result.graph_id}")
    print(f"  topology: {result.topology_used}")
    print(f"  signature: {result.signature}")
    print(f"  proposer_emitted_diff: {result.proposer_emitted_diff}")
    print(f"  apply_ok: {result.apply_ok} ({result.apply_message})")
    print(f"  ruff_ok: {result.ruff_ok}  pytest_ok: {result.pytest_ok}")
    print(f"  ast_preserved across files: {bool(result.ast_validation)}")
    print(f"  >>> RAW composite (v0.1 formula): {raw_composite:.2f}")
    print("      (normalized z-scores are 0 at cold-start by design)")

    if raw_composite < 1.0:
        print("  WARN: raw composite below 1.0 — live org did not ace every axis")
        raise SystemExit(2)
    print("  PASS: live org produced a real composite of 1.0.")


if __name__ == "__main__":
    main()
