#!/usr/bin/env python3
"""Thin shim → `liquid-org compose`. Bundled-script fallback for the compose-org skill.

The transport-aware compose + run entry point for unattended/batch runs. Kept as
a tiny wrapper so the skill stays self-contained while the real logic lives in
one place (`liquid_org.cli.compose`). Identical CLI surface to
`liquid-org compose`:

    uv run python skills/compose-org/scripts/compose_org.py "<task>" [--db ...]
        [--model ...] [--transport auto|api|claude-cli|agent-sdk]
        [--no-retrieval] [--json]

Exit codes: 0 ok; 2 usage; 1 runtime failure (e.g. `claude` CLI unavailable).
"""

from __future__ import annotations

import sys

from liquid_org.cli.compose import main

if __name__ == "__main__":
    raise SystemExit(main(["compose", *sys.argv[1:]]))
