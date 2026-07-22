"""v0.9.2 runtime safety: watchdog + budget tracking.

This module combines the v0.9.2 reliability + cost-control
primitives into one file (per v1.4-m4 cleanup). They were
originally separate (`liquid_org/watchdog.py` + `liquid_org/
budget.py`) but both are thin runtime-safety wrappers that the
outer loops invoke together, so co-location is cleaner.

Two concerns, kept distinguishable inside the file:

  ## Watchdog (Reliability reviewer P0 #2)
    Wraps a per-trial function with a wall-clock timeout.
    `run_with_watchdog(fn, *args, timeout_s=N, **kwargs) -> T`
    raises `WatchdogTimeoutError` if the inner call doesn't return
    in time. The outer loop classifies as `infra_class="watchdog"`
    so the M6 circuit-breaker counts it toward the same-class
    consecutive cap.

    Pre-v0.9.2 there was NO outer wall-clock cap; a hung anthropic
    call or stuck `git apply --3way` would stall the loop forever.

    Implementation: ThreadPoolExecutor with `future.result(timeout=N)`.
    Note: the hung thread continues in the background until process
    exit. The watchdog's job is to give the loop CONTROL back, not
    to kill the hung subprocess (that requires `multiprocessing.
    Process(...).terminate()` and is deferred until leaks become
    measurable).

  ## Budget tracking (Cost reviewer P0 #2)
    Process-global accumulator for Anthropic API tokens + dollars.
    `record_usage(model, in_tokens, out_tokens)` adds one call to
    the running total. `check_budget(cap_usd)` raises
    `BudgetExceededError` once the cap is crossed; CLI catches +
    exits cleanly (exit code 5 by convention, distinct from M6's
    exit 4).

    Why a process-global singleton (not threaded-through):
      - `AnthropicCaller` is constructed deep in the orchestrator
        (matcher, signature extractor, judge); threading a tracker
        parameter through every layer is invasive and breaks the
        `ModelFallbackCaller` composition.
      - Process-global matches the operator's mental model ("how
        much did THIS CLI invocation spend?").
      - Tests construct fake `AnthropicCaller`s that don't call
        `record_usage` — the tracker stays at 0 unless real API
        calls fire.

    Note: NOT thread-safe across process forks. If parallel-trial
    dispatch ships, each worker gets its own tracker and the parent
    aggregates via IPC.

Pricing table is the public Anthropic price list as of v0.9.2 ship
(2026-05-26). Update this table when Anthropic prices change —
there's no auto-fetch.
"""

from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout
from typing import Callable, TypeVar

# ---------------------------------------------------------------------------
# Watchdog
# ---------------------------------------------------------------------------

T = TypeVar("T")


class WatchdogTimeoutError(RuntimeError):
    """Raised by `run_with_watchdog` when the wrapped call exceeds
    the timeout. The outer loop classifies this via
    `classify_real_repo_infra_error` (or the toy harness's classifier)
    as `infra_class="watchdog"` so it increments the M6 same-class
    consecutive counter."""

    def __init__(self, timeout_s: float, fn_name: str) -> None:
        self.timeout_s = timeout_s
        self.fn_name = fn_name
        super().__init__(
            f"watchdog: {fn_name} exceeded {timeout_s:.0f}s wall-clock cap"
        )


def run_with_watchdog(
    fn: Callable[..., T],
    *args,
    timeout_s: float,
    fn_name: str | None = None,
    **kwargs,
) -> T:
    """Run `fn(*args, **kwargs)` with a `timeout_s` wall-clock cap.

    Raises `WatchdogTimeoutError` on timeout. Re-raises any exception
    `fn` raised normally (the watchdog only translates the timeout —
    everything else passes through unchanged so callers' existing
    classifier logic still fires).

    `fn_name` defaults to `fn.__name__`; tests / wrappers can pass an
    explicit name for clearer error messages when the wrapped
    function is a lambda or partial.

    The ThreadPoolExecutor lives only for the duration of the call;
    we don't reuse a pool, because a hung thread would otherwise
    occupy a slot in a reused pool indefinitely.
    """
    name = fn_name or getattr(fn, "__name__", "<anonymous>")
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(fn, *args, **kwargs)
        try:
            return future.result(timeout=timeout_s)
        except FutureTimeout as exc:
            # NOTE: this does NOT kill the underlying thread —
            # Python's ThreadPoolExecutor doesn't support thread
            # cancellation. The hung work continues in the
            # background until the process exits. For self_evolve /
            # real_repo CLIs (process eventually exits), this is
            # acceptable. The watchdog's job is to give CONTROL back
            # to the loop so it can advance + classify as infra.
            raise WatchdogTimeoutError(timeout_s, name) from exc


# ---------------------------------------------------------------------------
# Budget tracking
# ---------------------------------------------------------------------------

# Anthropic price list (USD per million tokens). Source: anthropic.com
# pricing page as of 2026-05-26. Keep in sync when prices change;
# the tests pin the keys but NOT the values (so a price refresh
# doesn't break the suite).
_PRICING_USD_PER_M = {
    # Claude 4 family
    "claude-haiku-4-5-20251001": (0.80, 4.00),
    "claude-haiku-4-5": (0.80, 4.00),  # short alias
    "claude-sonnet-4-6": (3.00, 15.00),
    "claude-opus-4-7": (15.00, 75.00),
    "claude-opus-4-7[1m]": (15.00, 75.00),
    # Legacy 3.x family (in case fallback chains include them)
    "claude-3-5-haiku-latest": (0.80, 4.00),
    "claude-3-5-sonnet-latest": (3.00, 15.00),
    "claude-3-opus-latest": (15.00, 75.00),
}

# Default fallback when model isn't in the table — assume Sonnet
# pricing (middle of the road). Better than $0/M which would silently
# under-report cost.
_DEFAULT_PRICING = (3.00, 15.00)


class BudgetExceededError(RuntimeError):
    """Raised by `UsageTracker.check_budget` when the dollar cap is
    crossed. The CLI's outer loop catches this, prints the per-class
    summary, and exits cleanly (exit code 5 by convention — distinct
    from the M6 circuit-breaker's exit 4)."""

    def __init__(self, dollars_spent: float, cap_usd: float) -> None:
        self.dollars_spent = dollars_spent
        self.cap_usd = cap_usd
        super().__init__(
            f"BUDGET EXCEEDED: ${dollars_spent:.2f} spent, cap was "
            f"${cap_usd:.2f}. Aborting before further API spend."
        )


class UsageTracker:
    """Thread-safe accumulator for Anthropic input/output tokens +
    dollar cost. One global instance per process; see module
    docstring for rationale."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.input_tokens = 0
        self.output_tokens = 0
        self.dollars = 0.0
        self.by_model: dict[str, tuple[int, int, float]] = {}

    def record_usage(
        self, model: str, input_tokens: int, output_tokens: int
    ) -> None:
        """Add one API call's usage to the running total. Called by
        the patched `AnthropicCaller.__call__` after each response."""
        pricing = _PRICING_USD_PER_M.get(model, _DEFAULT_PRICING)
        in_price, out_price = pricing
        call_dollars = (
            input_tokens * in_price + output_tokens * out_price
        ) / 1_000_000
        with self._lock:
            self.input_tokens += input_tokens
            self.output_tokens += output_tokens
            self.dollars += call_dollars
            prev_in, prev_out, prev_dollars = self.by_model.get(
                model, (0, 0, 0.0)
            )
            self.by_model[model] = (
                prev_in + input_tokens,
                prev_out + output_tokens,
                prev_dollars + call_dollars,
            )

    def check_budget(self, cap_usd: float | None) -> None:
        """Raise BudgetExceededError when accumulated cost exceeds
        `cap_usd`. None disables the check (legacy behavior)."""
        if cap_usd is None:
            return
        with self._lock:
            dollars = self.dollars
        if dollars > cap_usd:
            raise BudgetExceededError(dollars_spent=dollars, cap_usd=cap_usd)

    def totals(self) -> tuple[int, int, float]:
        """Thread-safe snapshot of (input_tokens, output_tokens, dollars).

        Callers that want PER-RUN usage (e.g. the dogfood cost axis)
        snapshot before and after the run and diff — valid under the
        sequential dogfood harness; parallel-trial dispatch would need
        per-worker trackers (see module docstring)."""
        with self._lock:
            return (self.input_tokens, self.output_tokens, self.dollars)

    def reset(self) -> None:
        """Zero the tracker. Tests use this between cases; production
        runs typically only call reset() once at CLI startup."""
        with self._lock:
            self.input_tokens = 0
            self.output_tokens = 0
            self.dollars = 0.0
            self.by_model = {}

    def summary(self) -> str:
        """One-line human-readable summary for end-of-run reporting."""
        with self._lock:
            total_in = self.input_tokens
            total_out = self.output_tokens
            total_dollars = self.dollars
            per_model = dict(self.by_model)
        if total_in == 0 and total_out == 0:
            return "usage: 0 tokens, $0.00"
        per_model_str = ", ".join(
            f"{m}={d[2]:.3f}USD" for m, d in sorted(per_model.items())
        )
        return (
            f"usage: {total_in:,} in + {total_out:,} out tokens = "
            f"${total_dollars:.3f} [{per_model_str}]"
        )


# Process-global tracker. Tests can monkeypatch this to a fresh
# instance for isolation; production callers (CLI) read it directly.
_GLOBAL_TRACKER = UsageTracker()


def global_tracker() -> UsageTracker:
    """Return the process-global UsageTracker singleton."""
    return _GLOBAL_TRACKER


def record_usage(model: str, input_tokens: int, output_tokens: int) -> None:
    """Convenience wrapper — record to the global tracker. Called
    from `AnthropicCaller.__call__` after each API response."""
    _GLOBAL_TRACKER.record_usage(model, input_tokens, output_tokens)


def check_budget(cap_usd: float | None) -> None:
    """Convenience wrapper — check the global tracker against
    `cap_usd`. Called by the CLI loop after each trial."""
    _GLOBAL_TRACKER.check_budget(cap_usd)


__all__ = [
    # Watchdog
    "WatchdogTimeoutError",
    "run_with_watchdog",
    # Budget
    "BudgetExceededError",
    "UsageTracker",
    "check_budget",
    "global_tracker",
    "record_usage",
]
