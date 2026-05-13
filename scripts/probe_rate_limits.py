"""Probe rate limits across models by making a single call to each.

Tells us whether the 429s on the planner were:
  (a) Opus-specific quota (Claude.ai subscription tier-restricted)
  (b) Burst rate limit (>= N concurrent or N/sec)
  (c) Total token-quota exhaustion

Run:
    uv run python scripts/probe_rate_limits.py
"""

from __future__ import annotations

import time

from liquid_org.composition.llm import AnthropicCaller


MODELS = [
    "claude-haiku-4-5-20251001",
    "claude-sonnet-4-6",
    "claude-opus-4-7",
]


def _probe(model: str) -> dict:
    try:
        caller = AnthropicCaller(model=model)
        t0 = time.time()
        resp = caller("Reply with just the digit 1.", max_tokens=8)
        dt = time.time() - t0
        return {
            "model": model,
            "ok": True,
            "latency_s": round(dt, 2),
            "first_chars": resp[:40],
        }
    except Exception as e:
        return {"model": model, "ok": False, "error_type": type(e).__name__, "msg": str(e)[:120]}


def main() -> None:
    for m in MODELS:
        result = _probe(m)
        if result["ok"]:
            print(f"✅ {result['model']:<35} {result['latency_s']:>5}s  {result['first_chars']!r}")
        else:
            print(f"❌ {result['model']:<35} {result['error_type']}: {result['msg']}")
        time.sleep(1)  # avoid rate-burst between probes


if __name__ == "__main__":
    main()
