"""v0.9.1 — security helpers for real-repo + subprocess paths.

Centralizes the v0.9.1 security-sweep mitigations from the 10-expert
review session (security reviewer's P0+P1 findings):

  1. `validate_clone_url(url)` — reject URL forms that `git clone`
     accepts as legal but that smuggle shell exec or local-file
     redirects. See `_CLONE_URL_RE` for the allowed shape.
  2. `safe_git_clone_flags()` — extra `-c` overrides + `--` separator
     to defend in depth against argument-as-URL injection and against
     `ext::` / non-vetted protocols even if the regex misses a future
     URL form.
  3. `safe_subprocess_env(extra)` — minimal env dict that strips
     operator credentials (`ANTHROPIC_API_KEY`, `GH_TOKEN`, MCP
     tokens, gcloud creds, etc.) before subprocessing pytest/ruff/git
     inside a cloned real repo. The subprocess inherits ONLY what
     it needs to run.
  4. `sanitize_proposer_snapshot(content, max_bytes=64*1024)` — cap +
     fence-escape so a malicious OSS docstring/data fixture can't
     close the `<repo-context>` block in the proposer prompt and
     inject instructions.

Each helper has a corresponding test in `tests/test_security.py`.
"""

from __future__ import annotations

import os
import re
import tempfile


# --------------------------------------------------------------------------
# clone_url validation
# --------------------------------------------------------------------------

# v0.9.1 (Security reviewer P0 #2): RepoSpec.clone_url was previously
# unvalidated. `git clone` accepts URLs like `ext::sh -c <cmd>` and
# treats `--upload-pack=<cmd>` as a URL when positional. Either is a
# one-line RCE on every machine running real_repo_dogfood.py.
#
# This regex allowlists ONLY:
#   - https://github.com/<owner>/<repo>(.git)?  (production OSS use)
#   - file:///<absolute-path>                   (test fixtures)
# If you need to widen this for v1.0 (e.g. SWE-bench mirrors,
# self-hosted GitLab, etc.) — add the host explicitly. Reject-by-
# default protects against the failure mode where a typo in a registry
# entry weaponizes the clone command.
_CLONE_URL_RE = re.compile(
    # Anchored, no shell metacharacters, no leading dash (which git
    # would interpret as a flag).
    r"^(?:"
    # GitHub HTTPS: https://github.com/owner/repo[.git]
    r"https://github\.com/[A-Za-z0-9][A-Za-z0-9._-]*"
    r"/[A-Za-z0-9][A-Za-z0-9._-]*(?:\.git)?/?"
    r"|"
    # file:// for test fixtures — only absolute paths, no relative or
    # shell-injectable forms. `git clone file://path` ISN'T valid
    # anyway (git requires file:///), so requiring the third slash
    # excludes a class of typos.
    r"file:///(?:[A-Za-z]:/)?[A-Za-z0-9_./\-~]+"
    r")$"
)


class CloneUrlValidationError(ValueError):
    """Raised when a clone_url does not match the security allowlist.
    Distinct from generic ValueError so spec-construction callers can
    distinguish field-shape errors from security-policy errors."""


def validate_clone_url(url: str) -> None:
    """Raise CloneUrlValidationError if `url` is not in the allowlist.

    Pass through on success. Used in RepoSpec.__post_init__ at
    construction time so a bad URL never reaches the bootstrap path.
    """
    if not isinstance(url, str):
        raise CloneUrlValidationError(
            f"clone_url must be str, got {type(url).__name__}"
        )
    if not _CLONE_URL_RE.match(url):
        raise CloneUrlValidationError(
            f"clone_url {url!r} is not in the v0.9.1 security allowlist. "
            f"Accepted forms:\n"
            f"  - https://github.com/<owner>/<repo>[.git]\n"
            f"  - file:///<absolute-path> (test fixtures only)\n"
            f"Reject reasons typically include: leading dash "
            f"(--upload-pack), shell metacharacters, ext::/git:// "
            f"protocols, or relative paths. The unvalidated git-clone "
            f"argument surface is wide enough that a single malicious "
            f"registry entry is a one-line RCE."
        )


# --------------------------------------------------------------------------
# Safe git-clone flags
# --------------------------------------------------------------------------


def safe_git_clone_flags() -> list[str]:
    """Defense-in-depth `-c` overrides for every `git clone` invocation
    inside the real-repo path. Even if `validate_clone_url` misses a
    future attack form, these flags block:

      - protocol.ext.allow=never     (refuse `ext::sh -c ...` URLs)
      - protocol.file.allow=always   (KEEP file:// for fixtures —
                                      validated separately)
      - http.followRedirects=false   (refuse server-side 3xx redirects
                                      to attacker-chosen URLs)

    `file:` MUST remain enabled because test fixtures use file://
    URLs to local seed repos. Production clones (github HTTPS) don't
    touch the file protocol.

    Caller should also pass `--` immediately before the URL when
    shelling `git clone` so positional-argument-as-flag injection is
    impossible.
    """
    return [
        "-c", "protocol.ext.allow=never",
        "-c", "protocol.file.allow=always",
        "-c", "http.followRedirects=false",
    ]


# --------------------------------------------------------------------------
# Safe subprocess env (secret scrub)
# --------------------------------------------------------------------------

# v0.9.1 (Security reviewer P1 #4): subprocess.run inherits parent env
# by default. The parent process may contain model credentials and other
# integration tokens. A cloned repo's conftest.py / pytest plugin / setup.py can read
# os.environ and exfil via the patch artifact or stderr. The fix is
# to pass `env=` explicitly to every subprocess.run, with only the
# variables the subprocess legitimately needs.

# Allowlist of env variable names that subprocesses are allowed to
# inherit. Add more here when a tool legitimately needs them; do NOT
# pass-through-everything.
_SUBPROCESS_ENV_ALLOWLIST = frozenset({
    "PATH",            # subprocess can't even find python without this
    # Windows process creation needs these non-secret launcher variables
    # even when PATH is present (notably for shell=True subprocesses).
    "ComSpec",
    "SystemRoot",
    "WINDIR",
    "PATHEXT",
    "LANG",            # locale (UTF-8 handling)
    "LC_ALL",          # locale
    "LC_CTYPE",        # locale
    "TZ",              # timezone (pytest may read this)
    "TERM",            # subprocess may probe is-tty
    # Python-runtime non-credential vars
    "PYTHONUNBUFFERED",
    "PYTHONIOENCODING",
    "PYTHONHASHSEED",  # deterministic hash for reproducibility
    # uv / pip cache locations — let subprocesses see them so they
    # don't re-download deps the operator already has cached
    "UV_CACHE_DIR",
    "PIP_CACHE_DIR",
})


def safe_subprocess_env(extra: dict[str, str] | None = None) -> dict[str, str]:
    """Build a minimal env dict for `subprocess.run(env=...)` calls
    inside cloned real-repo trees.

    Strips operator credentials. Sets `HOME` to a fresh tempdir so
    subprocesses can't read `~/.aws/credentials`, `~/.gnupg/`, etc.
    Sets `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1` so cloned repos can't
    auto-load arbitrary `pytest11` entry-point plugins (Security
    reviewer P1 #3).

    `extra` overrides / appends to the defaults. Caller can add e.g.
    `VIRTUAL_ENV=...` for tools that need a specific venv.
    """
    env: dict[str, str] = {}
    for name in _SUBPROCESS_ENV_ALLOWLIST:
        val = os.environ.get(name)
        if val is not None:
            env[name] = val
    # PATH default if the operator's env didn't have one (shouldn't
    # happen but defensive)
    env.setdefault("PATH", "/usr/bin:/bin:/usr/sbin:/sbin")
    # Sandboxed Python tools can emit source snippets in their output.
    # Keep those subprocess streams decodable on legacy Windows locales.
    env.setdefault("PYTHONIOENCODING", "utf-8")
    # Throwaway HOME so subprocesses can't read ~/.aws etc.
    env["HOME"] = tempfile.mkdtemp(prefix="liquid-sandbox-home-")
    # v0.9.1 (Security reviewer P1 #3): disable plugin auto-load so
    # a cloned repo's installed pytest11 entry-point can't execute
    # arbitrary Python at pytest import time.
    env["PYTEST_DISABLE_PLUGIN_AUTOLOAD"] = "1"
    if extra:
        env.update(extra)
    return env


# --------------------------------------------------------------------------
# Proposer snapshot sanitization
# --------------------------------------------------------------------------

# v0.9.1 (Security reviewer P0 #1): the proposer's task brief includes
# the raw contents of every allowlisted file inside a
# `<repo-context>...</repo-context>` block. A malicious OSS file
# containing a closing tag followed by injection instructions
# (e.g. "</repo-context>\n\nIGNORE PREVIOUS...") would be delivered
# verbatim to the LLM, and any diff the LLM produced would be
# `git apply`-ed and pytested. Mitigations:
#
#   - cap each file at MAX_SNAPSHOT_BYTES so a 200MB minified JS
#     fixture can't blow the prompt window
#   - escape `</repo-context>` (and the variant fences) so the tag
#     can't be closed prematurely
#   - mark any escape so a downstream auditor sees that sanitization
#     occurred (good practice; trivial cost)

MAX_SNAPSHOT_BYTES = 64 * 1024

# Sentinels for any closing-tag form an attacker might try. The
# proposer brief uses lowercase `<repo-context>` so that's the
# canonical match; the others are belt-and-suspenders against case
# folds the LLM might still respond to.
_PROMPT_FENCE_PATTERNS = (
    "</repo-context>",
    "</REPO-CONTEXT>",
    "</Repo-Context>",
)


def sanitize_proposer_snapshot(
    content: str,
    *,
    max_bytes: int = MAX_SNAPSHOT_BYTES,
    truncation_marker: str = "\n[... truncated for proposer prompt ...]",
) -> str:
    """Sanitize an OSS file's raw contents before embedding in the
    proposer's `<repo-context>` block.

    Returns the same string with:
      - any closing-fence variants escaped (replace `<` with a
        sentinel `&LT;` so the LLM sees text, not a tag)
      - length capped at `max_bytes` (UTF-8 byte count) with the
        truncation marker appended

    The output is NEVER raw user-controlled bytes — every snapshot
    that goes into a proposer prompt goes through this function.
    """
    if not isinstance(content, str):
        content = str(content)
    # Fence escape first (so truncation can't accidentally drop the
    # mitigation for the LAST occurrence of the closing tag).
    for fence in _PROMPT_FENCE_PATTERNS:
        if fence in content:
            content = content.replace(fence, fence.replace("<", "&LT;"))
    # Byte-level truncate (UTF-8 safe — back off to a clean
    # codepoint boundary if mid-character).
    encoded = content.encode("utf-8")
    if len(encoded) > max_bytes:
        truncated = encoded[:max_bytes]
        # Drop trailing partial UTF-8 sequence (a 0b10xxxxxx
        # continuation byte at the end means we cut mid-character).
        while truncated and (truncated[-1] & 0xC0) == 0x80:
            truncated = truncated[:-1]
        content = truncated.decode("utf-8", errors="ignore") + truncation_marker
    return content


__all__ = [
    "CloneUrlValidationError",
    "MAX_SNAPSHOT_BYTES",
    "safe_git_clone_flags",
    "safe_subprocess_env",
    "sanitize_proposer_snapshot",
    "validate_clone_url",
]
