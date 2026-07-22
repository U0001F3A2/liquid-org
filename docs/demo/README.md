# compose-org demo media

![compose-org demo](./compose-org.gif)

A terminal walkthrough of liquid-org's differentiator: the **same task**
composed two ways against the live pool —

- **A · fresh assembly** (`--no-reuse`) — no memory, assembled from seeds
  → `hub-and-spoke`, 5 talents
- **B · with the evolved pool** — retrieves a **proven** past org
  (`reused_from …`) → a leaner `linear` team that scored well before

Everything shown is read live from `liquid-org plan` (a model-free,
zero-cost, no-API-key command) and the graph DB — nothing is hard-coded,
so the media can't drift from what the tool actually does.

## Regenerate

Zero extra installs — uses only `python3`, the project env, headless
`google-chrome` (for rasterizing), and Pillow (already present).

```bash
# static SVG screenshot
python3 scripts/demo/compose_org_demo.py \
  | python3 scripts/demo/ansi_to_svg.py --title "compose-org · liquid-org" \
  > docs/demo/compose-org.svg

# animated GIF (Pillow is in the dev group)
uv run python scripts/demo/build_gif.py
```

The demo runs against a **throwaway copy** of `liquid.db`, so it reads the
evolved pool (to show real retrieval) without mutating it.

## Files

| File | What |
|---|---|
| `scripts/demo/compose_org_demo.py` | driver — runs the real `plan` flow, emits an ANSI transcript |
| `scripts/demo/ansi_to_svg.py` | zero-dep ANSI→SVG terminal renderer (`--reveal`/`--rows` for frames) |
| `scripts/demo/build_gif.py` | stitches progressive-reveal frames into the GIF (Chrome + Pillow) |
| `docs/demo/compose-org.svg` | static screenshot |
| `docs/demo/compose-org.gif` | animated walkthrough |
