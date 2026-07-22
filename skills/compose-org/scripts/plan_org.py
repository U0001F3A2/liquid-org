#!/usr/bin/env python3
"""Thin shim → `liquid-org plan`. Bundled-script fallback for the compose-org skill.

The model-free "compose-without-run" entry point. Kept as a tiny wrapper so the
skill stays self-contained while the real logic lives in one place
(`liquid_org.cli.compose`). Identical CLI surface to `liquid-org plan`:

    uv run python skills/compose-org/scripts/plan_org.py "<task>" [--db ...]
        [--decision-depth ...] [--output-modality ...] [--no-reuse] [--json]

Exit codes: 0 ok; 2 usage; 1 runtime failure.
"""

from __future__ import annotations

import sys

from liquid_org.cli.compose import main

if __name__ == "__main__":
    raise SystemExit(main(["plan", *sys.argv[1:]]))
