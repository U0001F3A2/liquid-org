#!/usr/bin/env python3
"""Assemble a progressive-reveal animated GIF from a demo driver — zero installs.

Pipeline (all tooling already present: headless Chrome + Pillow):
  1. capture the REAL ANSI transcript from a driver script
  2. render progressive-reveal SVG frames (ansi_to_svg.py --rows --reveal)
  3. rasterize each frame with headless google-chrome
  4. stitch into a looping GIF with Pillow, holding the final frame

Run inside the project venv (Pillow is in the `dev` group):
    uv run python scripts/demo/build_gif.py                 # compose-org (default)
    uv run python scripts/demo/build_gif.py \
        --driver scripts/demo/integrations_demo.py \
        --title "liquid-org integrations" \
        --out docs/integrations/integration-demo.gif \
        --beats 4:700,9:900,18:1100,22:1500,25:2600
"""

from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from PIL import Image

REPO = Path(__file__).resolve().parent.parent.parent
DEMO = REPO / "scripts" / "demo"
SCALE = 2  # device-scale-factor for crisp text

# Default beats for compose_org_demo.py: (rows_shown, hold_ms).
_COMPOSE_BEATS = [
    (5, 800), (9, 700), (14, 900), (17, 1000), (19, 1600), (25, 2800),
]


def _chrome() -> str:
    for c in ("google-chrome", "google-chrome-stable", "chromium", "chromium-browser"):
        if shutil.which(c):
            return c
    sys.exit("no chrome/chromium binary found")


def _auto_beats(total_rows: int) -> list[tuple[int, int]]:
    """Reveal ~5 rows per beat; hold the final frame longer."""
    beats = [(r, 800) for r in range(5, total_rows, 5)]
    beats.append((total_rows, 2600))
    return beats


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--driver", default=str(DEMO / "compose_org_demo.py"))
    ap.add_argument("--title", default="compose-org · liquid-org")
    ap.add_argument("--out", default=str(REPO / "docs" / "demo" / "compose-org.gif"))
    ap.add_argument("--beats", default=None,
                    help="comma list of reveal:hold_ms, e.g. 5:800,9:700; "
                         "omit for compose-org default / auto")
    args = ap.parse_args()

    driver = Path(args.driver)
    title = args.title
    out = Path(args.out)
    chrome = _chrome()

    # 1. real transcript. Run under THIS interpreter — invoked via
    #    `uv run python build_gif.py`, sys.executable is the project venv (Pillow
    #    + langgraph + liquid_org all present), so drivers that import the package
    #    resolve correctly. One env, no system/venv split.
    ansi = subprocess.run(
        [sys.executable, str(driver)],
        cwd=REPO, capture_output=True, text=True, check=True,
    ).stdout
    total_rows = len([ln for ln in ansi.split("\n")]) - 1

    if args.beats:
        beats = [(int(r), int(h)) for r, h in (b.split(":") for b in args.beats.split(","))]
    elif driver.name == "compose_org_demo.py":
        beats = _COMPOSE_BEATS
    else:
        beats = _auto_beats(total_rows)
    BEATS = beats
    OUT = Path(out).resolve()
    TITLE = title

    frames: list[Image.Image] = []
    durations: list[int] = []
    with tempfile.TemporaryDirectory(prefix="liquid-gif-") as td:
        tmp = Path(td)
        for i, (reveal, hold) in enumerate(BEATS):
            svg = subprocess.run(
                [sys.executable, str(DEMO / "ansi_to_svg.py"),
                 "--title", TITLE, "--rows", str(total_rows),
                 "--reveal", str(reveal)],
                input=ansi, capture_output=True, text=True, check=True,
            ).stdout
            # All frames share one canvas size (--rows is fixed): read it so
            # Chrome's window matches the SVG exactly and nothing is clipped.
            m = re.search(r'width="(\d+)" height="(\d+)"', svg)
            sw, sh = int(m.group(1)), int(m.group(2))
            svg_path = tmp / f"f{i}.svg"
            png_path = tmp / f"f{i}.png"
            svg_path.write_text(svg)
            subprocess.run(
                [chrome, "--headless", "--no-sandbox", "--disable-gpu",
                 f"--force-device-scale-factor={SCALE}", "--hide-scrollbars",
                 f"--window-size={sw},{sh}",
                 "--default-background-color=ff21252b",
                 f"--screenshot={png_path}", svg_path.as_uri()],
                capture_output=True, check=True, timeout=90,
            )
            frames.append(Image.open(png_path).convert("RGB"))
            durations.append(hold)

    # Normalize frame sizes (chrome can vary by a pixel) to the first frame.
    w, h = frames[0].size
    frames = [f if f.size == (w, h) else f.crop((0, 0, w, h)) for f in frames]

    OUT.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(
        OUT, save_all=True, append_images=frames[1:], loop=0,
        duration=durations, optimize=True, disposal=2,
    )
    print(f"wrote {OUT.relative_to(REPO)}  ({OUT.stat().st_size // 1024} KB, "
          f"{len(frames)} frames, {w}x{h})")


if __name__ == "__main__":
    main()
