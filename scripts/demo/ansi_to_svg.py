#!/usr/bin/env python3
"""Render an ANSI-colored terminal transcript to a self-contained SVG.

Zero dependencies, no system tooling — so the demo screenshot can be
regenerated anywhere `python3` runs and committed as a crisp, diffable,
GitHub-embeddable asset (SVG renders inline in READMEs; unlike a GIF it
needs no recorder/encoder install).

Supports the minimal SGR subset emitted by compose_org_demo.py:
reset(0), bold(1), dim(2), and 8/16-color foregrounds (30-37, 90-97).

Usage:
    <ansi-producing-cmd> | python3 ansi_to_svg.py --title "..." > out.svg
"""

from __future__ import annotations

import argparse
import html
import re
import sys

# Dark palette (one-dark-ish). Index 0-7 normal, 8-15 bright.
PALETTE = {
    30: "#3f4451", 31: "#e06c75", 32: "#98c379", 33: "#e5c07b",
    34: "#61afef", 35: "#c678dd", 36: "#56b6c2", 37: "#abb2bf",
    90: "#5c6370", 91: "#e06c75", 92: "#98c379", 93: "#e5c07b",
    94: "#61afef", 95: "#c678dd", 96: "#56b6c2", 97: "#ffffff",
}
DEFAULT_FG = "#abb2bf"
BG = "#21252b"
CHROME = "#2c313a"

FONT = ('"SFMono-Regular", "JetBrains Mono", "DejaVu Sans Mono", '
        '"Menlo", "Consolas", monospace')
FS = 15            # font size px
CW = FS * 0.60     # monospace char width
LH = FS * 1.5      # line height
PAD_X = 22
PAD_TOP = 52       # room for window chrome
PAD_BOT = 20

_SGR = re.compile(r"\033\[([0-9;]*)m")


class Style:
    __slots__ = ("fg", "bold", "dim")

    def __init__(self) -> None:
        self.fg = DEFAULT_FG
        self.bold = False
        self.dim = False

    def apply(self, codes: list[int]) -> None:
        for c in codes or [0]:
            if c == 0:
                self.fg, self.bold, self.dim = DEFAULT_FG, False, False
            elif c == 1:
                self.bold = True
            elif c == 2:
                self.dim = True
            elif c in PALETTE:
                self.fg = PALETTE[c]


def _spans(line: str):
    """Yield (text, Style-snapshot) runs for one line, parsing SGR codes."""
    st = Style()
    pos = 0
    for m in _SGR.finditer(line):
        if m.start() > pos:
            yield line[pos:m.start()], (st.fg, st.bold, st.dim)
        codes = [int(x) for x in m.group(1).split(";") if x != ""] if m.group(1) else [0]
        st.apply(codes)
        pos = m.end()
    if pos < len(line):
        yield line[pos:], (st.fg, st.bold, st.dim)


def render(text: str, title: str, reveal: int | None = None,
           rows: int | None = None) -> str:
    raw_lines = text.replace("\t", "    ").split("\n")
    # Drop a single trailing empty line from the final newline.
    if raw_lines and raw_lines[-1] == "":
        raw_lines.pop()

    parsed = [list(_spans(ln)) for ln in raw_lines]
    max_cols = max(
        (sum(len(t) for t, _ in spans) for spans in parsed), default=0
    )
    max_cols = max(max_cols, len(title) + 8)

    # `rows` fixes the canvas height (so animation frames share dimensions);
    # `reveal` draws only the first N body rows (progressive reveal).
    total_rows = rows if rows is not None else len(parsed)
    shown = parsed if reveal is None else parsed[:reveal]

    width = int(PAD_X * 2 + max_cols * CW)
    height = int(PAD_TOP + total_rows * LH + PAD_BOT)

    out: list[str] = []
    out.append(
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" '
        f'height="{height}" viewBox="0 0 {width} {height}" '
        f'font-family={chr(39)}{FONT}{chr(39)} font-size="{FS}">'
    )
    # Window
    out.append(f'<rect width="{width}" height="{height}" rx="10" fill="{BG}"/>')
    out.append(f'<rect width="{width}" height="34" rx="10" fill="{CHROME}"/>')
    out.append(f'<rect y="22" width="{width}" height="12" fill="{CHROME}"/>')
    for i, col in enumerate(("#e06c75", "#e5c07b", "#98c379")):
        out.append(f'<circle cx="{20 + i * 20}" cy="17" r="6" fill="{col}"/>')
    out.append(
        f'<text x="{width / 2}" y="22" fill="#828a99" text-anchor="middle" '
        f'font-size="13">{html.escape(title)}</text>'
    )

    # Body
    for row, spans in enumerate(shown):
        y = PAD_TOP + row * LH
        col = 0
        for txt, (fg, bold, dim) in spans:
            if txt.strip() == "" and txt == "":
                continue
            x = PAD_X + col * CW
            col += len(txt)
            if not txt.strip():
                continue
            attrs = f'x="{x:.1f}" y="{y:.1f}" fill="{fg}"'
            if bold:
                attrs += ' font-weight="700"'
            if dim:
                attrs += ' opacity="0.62"'
            out.append(
                f'<text {attrs} xml:space="preserve">{html.escape(txt)}</text>'
            )
    out.append("</svg>")
    return "\n".join(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--title", default="liquid-org")
    ap.add_argument("--reveal", type=int, default=None,
                    help="draw only the first N body rows (progressive reveal)")
    ap.add_argument("--rows", type=int, default=None,
                    help="fix canvas height to N rows (for constant-size frames)")
    args = ap.parse_args()
    sys.stdout.write(
        render(sys.stdin.read(), args.title, reveal=args.reveal, rows=args.rows)
    )


if __name__ == "__main__":
    main()
