"""v1.3-m3 — `liquid-org-lifecycle` CLI.

Single subcommand today: `apply`. Walks talents + org_graphs +
candidate-buffer tables and runs the deterministic
`active → stale → archived` / `pending → expired` pre-pass.

Wiring this into a cron / scheduled task is deferred to a later
milestone; for v1.3-m3 the operator invokes it directly:

    uv run liquid-org-lifecycle apply
    uv run liquid-org-lifecycle apply --dry-run
    uv run liquid-org-lifecycle apply --db sqlite:///./liquid.db
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence

from liquid_org.state.lifecycle import LifecycleSummary, apply_all_transitions
from liquid_org.store.db import DEFAULT_DB_URL, create_all, make_engine


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="liquid-org-lifecycle",
        description=(
            "Deterministic lifecycle pre-pass for talents, org_graphs, "
            "and the candidate buffer."
        ),
    )
    sub = parser.add_subparsers(dest="command", required=True)

    apply_p = sub.add_parser(
        "apply",
        help=(
            "Walk all lifecycle-bearing tables and apply "
            "active->stale->archived / pending->expired transitions."
        ),
    )
    apply_p.add_argument(
        "--db",
        default=DEFAULT_DB_URL,
        help=(
            "SQLAlchemy URL for the liquid-org DB "
            "(default: sqlite:///./liquid.db)."
        ),
    )
    apply_p.add_argument(
        "--dry-run",
        action="store_true",
        help=(
            "Walk the same queries but issue no UPDATEs. Reports the "
            "counts of rows that WOULD transition."
        ),
    )
    return parser


def _format_summary(summary: LifecycleSummary, *, dry_run: bool) -> str:
    lines: list[str] = []
    header = "Lifecycle pre-pass" + (" (dry-run)" if dry_run else "")
    lines.append(header)
    lines.append("-" * len(header))
    if not summary.counts:
        lines.append("  (no rows inspected)")
    else:
        # Group by entity for readability.
        by_entity: dict[str, list[tuple[str, int]]] = {}
        for (entity, transition), n in summary.counts.items():
            by_entity.setdefault(entity, []).append((transition, n))
        for entity in sorted(by_entity):
            lines.append(f"  {entity}:")
            for transition, n in sorted(by_entity[entity]):
                lines.append(f"    {transition:<24} {n}")
    lines.append("")
    lines.append(f"total_inspected: {summary.total_inspected}")
    lines.append(f"wall_time_s:     {summary.wall_time_s:.3f}")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.command == "apply":
        engine = make_engine(args.db)
        # Ensure tables exist before the pre-pass walks them — a
        # fresh DB would otherwise blow up on the first SELECT.
        create_all(engine)
        summary = apply_all_transitions(engine, dry_run=args.dry_run)
        print(_format_summary(summary, dry_run=args.dry_run))
        return 0

    # argparse with required=True should already have raised; this
    # is defense in depth.
    parser.print_help()
    return 2


if __name__ == "__main__":
    sys.exit(main())
