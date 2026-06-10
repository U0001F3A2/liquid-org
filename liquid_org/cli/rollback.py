"""v1.3-m2 — Operator-facing CLI for the snapshot/rollback engine.

  liquid-org-rollback list      [--snapshot-dir DIR]
  liquid-org-rollback snapshot  --label TEXT [--db PATH] [--snapshot-dir DIR]
  liquid-org-rollback to        SNAPSHOT_ID --db PATH [--snapshot-dir DIR] [--force]
  liquid-org-rollback prune     [--keep N] [--snapshot-dir DIR]

argparse only — no Click/Typer dep (matches the rest of `scripts/`).

# Label sanitization

`--label` text is operator-supplied but never goes into a shell
context or a directory name (the directory name is the snapshot_id,
which is generated). It IS written verbatim into `label.txt` and
later displayed in the `list` table. We still apply a conservative
sanitization (strip control characters, cap length) so a label can't
inject ANSI escapes into the terminal output of `list` or contain
NULs that confuse downstream tooling. This is a defense-in-depth
measure modeled after `liquid_org.security.sanitize_proposer_snapshot`.
"""

from __future__ import annotations

import argparse
import re
import sys
from datetime import datetime
from pathlib import Path

from liquid_org.state.snapshot import (
    SnapshotError,
    list_snapshots,
    prune_snapshots,
    rollback_to,
    take_snapshot,
)


# Default DB path mirrors the engine default in store/db.py — both
# resolve to a `liquid.db` next to the project's CWD. Keeping them
# in sync is a soft contract; CLI flags override.
_DEFAULT_DB_PATH = Path("liquid.db")

# Default snapshot dir relative to DB. We compute this lazily in
# `_resolve_snapshot_dir` so a --db override flows through.
_DEFAULT_SNAPSHOT_SUBDIR = ".snapshots"

# Label sanitization: strip ASCII control chars (including the ESC
# byte that starts ANSI escape sequences) and cap length. The ASCII
# alphabet + most punctuation passes through unchanged. Non-ASCII
# unicode also passes through — labels are human text and we don't
# want to strip e.g. ko/jp/zh characters.
_LABEL_MAX_LEN = 256
_CONTROL_CHAR_RE = re.compile(r"[\x00-\x1f\x7f]")


def _sanitize_label(label: str) -> str:
    """Strip control chars + trim. Empty label after sanitization is
    allowed (the snapshot still gets created; the label sidecar
    contains the empty string)."""
    label = _CONTROL_CHAR_RE.sub("", label)
    label = label.strip()
    if len(label) > _LABEL_MAX_LEN:
        label = label[:_LABEL_MAX_LEN]
    return label


def _resolve_snapshot_dir(
    snapshot_dir: str | None, db_path: Path
) -> Path:
    if snapshot_dir is not None:
        return Path(snapshot_dir)
    return db_path.parent / _DEFAULT_SNAPSHOT_SUBDIR


def _fmt_size(num_bytes: int) -> str:
    """Compact human-readable bytes. Keeps the `list` table tidy."""
    units = ("B", "KB", "MB", "GB")
    size = float(num_bytes)
    for unit in units:
        if size < 1024 or unit == units[-1]:
            return f"{size:.1f}{unit}" if unit != "B" else f"{int(size)}B"
        size /= 1024
    return f"{int(num_bytes)}B"


def _fmt_created(dt: datetime) -> str:
    return dt.strftime("%Y-%m-%d %H:%M:%SZ")


# ---------------------------------------------------------------------------
# Subcommand handlers
# ---------------------------------------------------------------------------


def _cmd_list(args: argparse.Namespace) -> int:
    db_path = Path(args.db) if getattr(args, "db", None) else _DEFAULT_DB_PATH
    snapshot_dir = _resolve_snapshot_dir(args.snapshot_dir, db_path)
    snaps = list_snapshots(snapshot_dir)
    if not snaps:
        print(f"no snapshots under {snapshot_dir}")
        return 0
    # Compact table; padded to readable widths.
    print(f"snapshots under {snapshot_dir}:")
    print(f"  {'id':<18}  {'created':<22}  {'size':>9}  label")
    for snap in snaps:
        print(
            f"  {snap.snapshot_id:<18}  "
            f"{_fmt_created(snap.created_at):<22}  "
            f"{_fmt_size(snap.size_bytes):>9}  "
            f"{snap.label}"
        )
    return 0


def _cmd_snapshot(args: argparse.Namespace) -> int:
    label = _sanitize_label(args.label)
    db_path = Path(args.db) if args.db else _DEFAULT_DB_PATH
    snapshot_dir = _resolve_snapshot_dir(args.snapshot_dir, db_path)
    try:
        snap = take_snapshot(db_path, label=label, snapshot_dir=snapshot_dir)
    except SnapshotError as exc:
        print(f"snapshot failed: {exc}", file=sys.stderr)
        return 2
    print(
        f"snapshot created: {snap.snapshot_id} "
        f"({_fmt_size(snap.size_bytes)}) -> {snap.archive_path}"
    )
    return 0


def _cmd_to(args: argparse.Namespace) -> int:
    db_path = Path(args.db)
    snapshot_dir = _resolve_snapshot_dir(args.snapshot_dir, db_path)
    if not args.force:
        # WHY a typed-"yes" confirmation instead of y/N: the
        # operation is irreversible (the live DB is overwritten),
        # and operator-typed-y muscle memory frequently fires on
        # destructive prompts. A typed "yes" forces deliberate
        # consent.
        print(
            f"WARNING: rolling back will OVERWRITE {db_path} with the "
            f"contents of snapshot {args.snapshot_id}. The current DB "
            f"state will be lost unless you snapshot first."
        )
        try:
            response = input("type 'yes' to confirm: ")
        except EOFError:
            response = ""
        if response.strip() != "yes":
            print("rollback aborted")
            return 1
    try:
        rollback_to(
            args.snapshot_id,
            snapshot_dir=snapshot_dir,
            target_db_path=db_path,
        )
    except SnapshotError as exc:
        print(f"rollback failed: {exc}", file=sys.stderr)
        return 2
    print(f"rolled back {db_path} to snapshot {args.snapshot_id}")
    return 0


def _cmd_prune(args: argparse.Namespace) -> int:
    db_path = Path(args.db) if getattr(args, "db", None) else _DEFAULT_DB_PATH
    snapshot_dir = _resolve_snapshot_dir(args.snapshot_dir, db_path)
    try:
        pruned = prune_snapshots(snapshot_dir, keep_last=args.keep)
    except ValueError as exc:
        print(f"prune failed: {exc}", file=sys.stderr)
        return 2
    print(f"pruned {pruned} snapshot(s) under {snapshot_dir}")
    return 0


# ---------------------------------------------------------------------------
# Parser + main
# ---------------------------------------------------------------------------


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="liquid-org-rollback",
        description=(
            "Manage v1.3-m2 pre-mutation snapshots of the liquid-org "
            "SQLite DB. Subcommands: list, snapshot, to, prune."
        ),
    )
    sub = parser.add_subparsers(dest="command", required=True)

    list_p = sub.add_parser(
        "list", help="show all snapshots oldest-first"
    )
    list_p.add_argument(
        "--snapshot-dir", help="snapshot root (default: <db_parent>/.snapshots)"
    )
    list_p.add_argument(
        "--db", help="DB path used to derive default snapshot dir"
    )
    list_p.set_defaults(func=_cmd_list)

    snap_p = sub.add_parser("snapshot", help="capture a snapshot now")
    snap_p.add_argument(
        "--label",
        required=True,
        help=(
            "caller-supplied reason for the snapshot (e.g. "
            "'before m4 promoter run #42'). Prefix with 'protected:' "
            "to exempt from `prune`."
        ),
    )
    snap_p.add_argument(
        "--db", help="DB path to snapshot (default: ./liquid.db)"
    )
    snap_p.add_argument(
        "--snapshot-dir", help="snapshot root (default: <db_parent>/.snapshots)"
    )
    snap_p.set_defaults(func=_cmd_snapshot)

    to_p = sub.add_parser(
        "to", help="restore the DB to a given snapshot id"
    )
    to_p.add_argument(
        "snapshot_id", help="snapshot id from `list` output"
    )
    to_p.add_argument(
        "--db", required=True, help="target DB path to overwrite"
    )
    to_p.add_argument(
        "--snapshot-dir", help="snapshot root (default: <db_parent>/.snapshots)"
    )
    to_p.add_argument(
        "--force",
        action="store_true",
        help="skip the typed-'yes' confirmation prompt",
    )
    to_p.set_defaults(func=_cmd_to)

    prune_p = sub.add_parser(
        "prune", help="delete oldest snapshots beyond --keep"
    )
    prune_p.add_argument(
        "--keep",
        type=int,
        default=5,
        help="keep the N newest unpinned snapshots (default: 5)",
    )
    prune_p.add_argument(
        "--snapshot-dir", help="snapshot root (default: <db_parent>/.snapshots)"
    )
    prune_p.add_argument(
        "--db", help="DB path used to derive default snapshot dir"
    )
    prune_p.set_defaults(func=_cmd_prune)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
