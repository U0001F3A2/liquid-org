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


# A well-formed unified-diff hunk header: @@ -l[,s] +l[,s] @@ [context]
_HUNK_HEADER_RE = re.compile(r"^@@ -\d+(?:,\d+)? \+\d+(?:,\d+)? @@")


def _reconstruct_hunk_headers(diff: str, repo_path: Path) -> str | None:
    """Repair missing/wrong @@ line ranges in an LLM-generated diff.

    LLMs frequently emit hunk headers with no line numbers at all
    (``@@ def main():``) or wrong ones. ``git apply`` — even with
    ``--recount`` — then rejects the whole patch ("No valid patches in
    input") or anchors the hunk at the wrong line. This recomputes each
    hunk's counts from its body and locates its true start line by matching
    the hunk's old side (context + deletions) against the current target
    file, rewriting every header into canonical
    ``@@ -old_start,old_count +new_start,new_count @@`` form.

    Returns the repaired diff, or None when nothing could be anchored (the
    caller then keeps git's original error). Used ONLY as a fallback after a
    normal apply fails — a mislocated hunk still has to survive the
    downstream test / scope / judge gates, so first-match anchoring is safe.
    """
    lines = diff.splitlines(keepends=True)
    out: list[str] = []
    i = 0
    file_lines: list[str] = []
    offset = 0  # cumulative (new - old) within the current file
    anchored_any = False
    while i < len(lines):
        line = lines[i]
        if line.startswith("+++ "):
            raw = re.sub(r"^b/", "", line[4:].strip()).split("\t", 1)[0]
            target = repo_path / raw
            file_lines = target.read_text().splitlines() if target.exists() else []
            offset = 0
            out.append(line)
            i += 1
            continue
        if line.startswith("@@"):
            j = i + 1
            body: list[str] = []
            while j < len(lines) and not lines[j].startswith(
                ("@@", "--- ", "+++ ", "diff --git ")
            ):
                body.append(lines[j])
                j += 1
            old_block = [b[1:].rstrip("\n") for b in body if b[:1] in (" ", "-")]
            old_count = len(old_block)
            new_count = sum(1 for b in body if b[:1] in (" ", "+"))
            old_start = 1
            if old_block and file_lines:
                for s in range(0, len(file_lines) - len(old_block) + 1):
                    if file_lines[s : s + len(old_block)] == old_block:
                        old_start = s + 1
                        anchored_any = True
                        break
            new_start = old_start + offset
            offset += new_count - old_count
            tail = ""
            if not _HUNK_HEADER_RE.match(line):
                ctx = line[2:].strip()
                tail = ctx[:-2].strip() if ctx.endswith("@@") else ctx
            header = f"@@ -{old_start},{old_count} +{new_start},{new_count} @@"
            if tail:
                header += f" {tail}"
            out.append(header + "\n")
            out.extend(body)
            i = j
            continue
        out.append(line)
        i += 1
    return "".join(out) if anchored_any else None


def apply_diff(diff: str, repo_path: Path) -> tuple[bool, str]:
    """Apply a unified diff to `repo_path` via `git apply`.

    Fast path uses lenient flags suited to LLM-generated diffs:
      --whitespace=fix    absorb trailing-whitespace noise
      --recount           ignore wrong @@ line counts (LLMs guess these)

    Fallback: if that fails, repair the hunk headers (LLMs often emit @@
    headers with missing line ranges that even --recount can't parse) and
    retry once. Returns (success, message); on failure the message is git's
    stderr from the FIRST attempt so the caller records the real problem.
    """
    patch_file = repo_path / ".liquid_patch.diff"

    def _try(patch_text: str, *, recount: bool) -> subprocess.CompletedProcess:
        # Keep unified-diff bytes stable across host platforms. In
        # particular, Windows default newline translation corrupts LF
        # patches before Git sees them.
        patch_file.write_text(
            patch_text, encoding="utf-8", newline="\n"
        )
        cmd = ["git", "apply", "--whitespace=fix"]
        if recount:
            cmd.append("--recount")
        cmd.append(str(patch_file))
        return subprocess.run(
            cmd,
            cwd=repo_path,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )

    try:
        result = _try(diff, recount=True)
        if result.returncode == 0:
            return True, "applied"
        first_err = (result.stderr or result.stdout or "git apply failed").strip()
        # Fallback: repair malformed/missing hunk headers and retry once.
        repaired = _reconstruct_hunk_headers(diff, repo_path)
        if repaired is not None and repaired != diff:
            retry = _try(repaired, recount=False)
            if retry.returncode == 0:
                return True, "applied (hunk headers reconstructed)"
        return False, first_err
    finally:
        try:
            patch_file.unlink()
        except FileNotFoundError:
            pass
