"""Extract a unified diff from talent text and apply it to a git repo.

The proposer talent's persona instructs it to emit unified diffs (see
`liquid_org/talents/seeds.py`). LLMs are inconsistent — sometimes they fence
the diff in a ```diff block, sometimes they emit it bare, sometimes they
wrap it in prose. This module handles all three.

Apply uses `git apply --whitespace=fix` to absorb the most common cause of
patch rejection (trailing whitespace from LLM tokenization).
"""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

# Match a fenced diff: ```diff ... ``` or ```patch ... ```
_FENCED_DIFF_RE = re.compile(r"```(?:diff|patch)\s*\n(.*?)```", re.DOTALL)


def extract_diff(text: str) -> str | None:
    """Pull a unified diff out of LLM-generated text.

    Strategy:
      1. Fenced block (```diff or ```patch) — most reliable.
      2. Bare diff starting with `diff --git ` or `--- ` followed by `+++ `.

    Returns None if no diff structure is detected.
    """
    fenced = _FENCED_DIFF_RE.search(text)
    if fenced:
        body = fenced.group(1)
        return body if body.endswith("\n") else body + "\n"

    lines = text.splitlines(keepends=True)
    for i, line in enumerate(lines):
        if line.startswith("diff --git "):
            return "".join(lines[i:])
        # Standard `--- a/file` then `+++ b/file` pair
        if (
            line.startswith("--- ")
            and i + 1 < len(lines)
            and lines[i + 1].startswith("+++ ")
        ):
            return "".join(lines[i:])
    return None


def apply_diff(diff: str, repo_path: Path) -> tuple[bool, str]:
    """Apply a unified diff to `repo_path` via `git apply`.

    Uses lenient flags suited to LLM-generated diffs:
      --whitespace=fix    absorb trailing-whitespace noise
      --recount           ignore wrong @@ line counts (LLMs guess these)

    Returns (success, message). On failure the message is the stderr from
    git so the caller can record what went wrong without re-parsing.
    """
    patch_file = repo_path / ".liquid_patch.diff"
    patch_file.write_text(diff)
    try:
        result = subprocess.run(
            [
                "git",
                "apply",
                "--whitespace=fix",
                "--recount",
                str(patch_file),
            ],
            cwd=repo_path,
            capture_output=True,
            text=True,
            check=False,
        )
        if result.returncode == 0:
            return True, "applied"
        return False, (result.stderr or result.stdout or "git apply failed").strip()
    finally:
        try:
            patch_file.unlink()
        except FileNotFoundError:
            pass
