#!/usr/bin/env python3
"""Thin shim → `liquid-org record`. Bundled-script fallback for the compose-org skill.

Closes the loop: grades a composed org graph so high scorers become reusable.
Kept as a tiny wrapper so the skill stays self-contained while the real logic
lives in one place (`liquid_org.cli.compose`). Identical CLI surface to
`liquid-org record`:

    uv run python skills/compose-org/scripts/record_outcome.py <ORG_GRAPH_ID> \
        --ruff-ok --pytest-ok [--ast-pass-rate X] [--task-class ...] [--db ...]
    uv run python skills/compose-org/scripts/record_outcome.py <ORG_GRAPH_ID> --no-op

Exit codes: 0 ok; 2 usage; 1 runtime failure.
"""

from __future__ import annotations

import sys

from liquid_org.cli.compose import main

if __name__ == "__main__":
    raise SystemExit(main(["record", *sys.argv[1:]]))
