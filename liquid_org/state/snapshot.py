"""v1.3-m2 — Pre-mutation snapshot + rollback engine.

Hermes's `agent/curator_backup.py:212-280` snapshots `~/.hermes/skills/`
to `~/.hermes/skills/.curator_backups/<utc-iso>/skills.tar.gz` before
every mutating curator pass. We mirror the pattern here: tar.gz the
SQLite DB (and any caller-supplied auxiliary files — template
registries, JSON manifests) into a timestamped directory before the
v1.3-m4 promoter writes candidate TalentProposals to live
SEED_TALENTS or TopologySuggestions to live org_graphs.

# Why eager-raise on snapshot failure

Per hermes_synthesis.md: the snapshot is the caller's safety net for
an irreversible downstream operation. Conservative-fail discipline
says any failure during snapshot must be loud — the caller's m4 path
will see the exception, abort, and the live DB remains untouched.
The alternative (return None on failure) would let the promoter
proceed into a write it can't undo.

# Why atomic rollback (write-to-tmp + os.replace)

If a crash interrupts the file copy mid-write, the live DB ends up
truncated and the operator has lost BOTH the recent state AND the
rollback target. The tmp-then-replace pattern means the live path
either contains the old contents or the fully-restored contents —
never a partial.

# Pinned snapshots

Labels prefixed with "protected:" survive `prune_snapshots`. Mirrors
hermes's pinned-snapshot affordance for snapshots tied to a known-
good release the operator wants to keep around for longer than the
default rolling window.
"""

from __future__ import annotations

import os
import re
import shutil
import tarfile
import tempfile
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# The single file inside every snapshot archive. Fixed name keeps the
# extraction code trivial — the archive itself is the unit of identity,
# not the file inside it.
_ARCHIVE_FILENAME = "state.tar.gz"

# Default rolling window. Matches hermes's `keep_last=5` from
# `curator_backup.py`. Operators tune via the CLI `--keep` flag.
# v1.3-m6 (Rollback reviewer S1.3): bumped from 5 → 50 per user
# strategy ζ. Default retains ~50 runs of history so a bug
# discovered well after the fact still has a recoverable pre-bug
# snapshot. Operators can override per-call or pin with
# "protected:" label prefix to opt out of pruning entirely.
_DEFAULT_KEEP_LAST = 50

# Pinned-snapshot prefix. Snapshots with a label starting with this
# string survive `prune_snapshots`. Choice of prefix matches the
# convention we use in our existing label/tag schemes (colon-separated
# namespace).
_PROTECTED_LABEL_PREFIX = "protected:"

# Snapshot-id shape: compact UTC ISO 8601 timestamp without
# punctuation (`YYYYMMDDTHHMMSSZ`). This is filesystem-safe on every
# OS (no colons), sorts lexicographically by creation time (so
# `sorted(...)` == chronological order — see `list_snapshots`), and
# round-trips through `datetime.strptime` without an additional
# index file.
_SNAPSHOT_ID_FMT = "%Y%m%dT%H%M%SZ"
_SNAPSHOT_ID_RE = re.compile(r"^\d{8}T\d{6}Z$")


class SnapshotError(RuntimeError):
    """Raised when a snapshot or rollback cannot be safely completed.

    Distinct from generic RuntimeError so callers (the v1.3-m4
    promoter, the rollback CLI) can catch only the failure mode they
    can reason about — and let truly-unexpected exceptions surface."""


# ---------------------------------------------------------------------------
# Snapshot dataclass
# ---------------------------------------------------------------------------


@dataclass(frozen=True, kw_only=True)
class Snapshot:
    """One snapshot's manifest.

    `paths` is the tuple of source files captured (DB + extras), in
    the order they were written into the archive. `archive_path` is
    the on-disk tar.gz. `size_bytes` is the archive size — used by
    the CLI table view and as the zero-byte tripwire.
    """

    snapshot_id: str
    created_at: datetime
    label: str
    paths: tuple[Path, ...]
    archive_path: Path
    size_bytes: int


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _default_snapshot_dir(db_path: Path) -> Path:
    """Sibling `.snapshots` directory next to the DB file. Hidden
    (leading dot) so operators don't accidentally commit it."""
    return db_path.parent / ".snapshots"


def _make_snapshot_id() -> str:
    return datetime.now(UTC).strftime(_SNAPSHOT_ID_FMT)


def _parse_snapshot_id(snapshot_id: str) -> datetime:
    """Parse an id back into a UTC-aware datetime. Raises ValueError
    if the id doesn't match the expected shape — caller-facing
    functions translate that into SnapshotError."""
    if not _SNAPSHOT_ID_RE.match(snapshot_id):
        raise ValueError(
            f"snapshot_id {snapshot_id!r} does not match expected "
            f"shape YYYYMMDDTHHMMSSZ"
        )
    return datetime.strptime(snapshot_id, _SNAPSHOT_ID_FMT).replace(tzinfo=UTC)


def _read_label(snapshot_subdir: Path) -> str:
    """Read the label sidecar. Snapshots created before a label
    sidecar existed (or with the file deleted by hand) return the
    empty string — a benign default, not an error."""
    label_path = snapshot_subdir / "label.txt"
    if not label_path.is_file():
        return ""
    try:
        return label_path.read_text(encoding="utf-8").strip()
    except OSError:
        return ""


def _read_paths_manifest(snapshot_subdir: Path) -> tuple[Path, ...]:
    """Read the captured-paths sidecar. Returns empty tuple on
    missing / unreadable — surfaces as "we don't know" rather than
    a hard failure during list operations."""
    manifest = snapshot_subdir / "paths.txt"
    if not manifest.is_file():
        return ()
    try:
        lines = manifest.read_text(encoding="utf-8").splitlines()
    except OSError:
        return ()
    return tuple(Path(line) for line in lines if line.strip())


def _checkpoint_wal(db_path: Path) -> None:
    """Drain the SQLite WAL into the main DB file + truncate WAL.

    Mandatory before tarring a WAL-mode SQLite DB (Compounding S1 +
    Rollback S1.1): otherwise the snapshot's main-file pages
    reference a WAL we may not capture, and rollback produces a
    silently-corrupt database. `wal_checkpoint(TRUNCATE)` is the
    standard SQLite affordance for this — it blocks readers
    briefly, drains all committed transactions, and resets the
    WAL to zero bytes.

    Opens a SHORT-LIVED dedicated connection (not the caller's
    engine) so we never have to worry about the engine's pool
    holding stale state. The connection is closed before tarring
    so the checkpoint is durable on disk.

    Non-WAL databases (e.g., in-memory test fixtures) raise on
    PRAGMA wal_checkpoint; we swallow only `sqlite3.OperationalError`
    + log nothing, because for those modes the WAL doesn't exist
    and the snapshot is already torn-free.
    """
    if not db_path.is_file():
        # Caller already raised in take_snapshot; defensive no-op.
        return
    import sqlite3

    try:
        conn = sqlite3.connect(str(db_path))
        try:
            conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
            conn.commit()
        finally:
            conn.close()
    except sqlite3.OperationalError:
        # Non-WAL DB or transient lock. The snapshot proceeds — for
        # non-WAL DBs the main file IS the durable state; for a
        # transient lock the caller's busy_timeout pushes the
        # snapshot back in line via normal SQLite semantics.
        pass


# ---------------------------------------------------------------------------
# take_snapshot
# ---------------------------------------------------------------------------


def take_snapshot(
    db_path: Path,
    *,
    label: str,
    snapshot_dir: Path | None = None,
    extra_paths: tuple[Path, ...] = (),
) -> Snapshot:
    """Capture `db_path` (and any `extra_paths`) into a tar.gz under
    `snapshot_dir/<snapshot_id>/state.tar.gz`.

    Raises SnapshotError on:
      - `db_path` doesn't exist
      - any `extra_paths` entry doesn't exist
      - the resulting archive is zero bytes (defense against silent
        tar failure — the archive existing isn't enough; it must
        contain something)

    The label is written to `label.txt` alongside the archive (sidecar)
    so it survives a future process restart without a manifest DB. We
    deliberately do NOT sanitize the label here; the snapshot_id is
    the directory name and is generated, not caller-supplied. The
    CLI's label handling is the layer that protects against malicious
    operator input ending up in a shell context.
    """
    db_path = Path(db_path)
    if not db_path.is_file():
        raise SnapshotError(
            f"cannot snapshot non-existent DB file {db_path!r}; "
            f"the caller's downstream mutation depends on this snapshot"
        )
    for extra in extra_paths:
        if not Path(extra).is_file():
            raise SnapshotError(
                f"extra_paths entry {str(extra)!r} does not exist; "
                f"refusing to snapshot a partial set"
            )

    if snapshot_dir is None:
        snapshot_dir = _default_snapshot_dir(db_path)
    snapshot_dir = Path(snapshot_dir)
    snapshot_dir.mkdir(parents=True, exist_ok=True)

    snapshot_id = _make_snapshot_id()
    base_snapshot_id = snapshot_id
    subdir = snapshot_dir / snapshot_id
    if subdir.exists():
        # Two snapshots within the same UTC second — extremely rare
        # in practice but possible under tight automated loops. Tack
        # a microsecond-suffix on so neither call clobbers the other.
        # `base_snapshot_id` is kept for created_at parsing — the
        # canonical (suffix-free) prefix is the chronological key.
        suffix = datetime.now(UTC).strftime("%f")
        snapshot_id = f"{snapshot_id[:-1]}{suffix}Z"
        subdir = snapshot_dir / snapshot_id
    subdir.mkdir(parents=True, exist_ok=False)

    archive_path = subdir / _ARCHIVE_FILENAME

    # v1.3-m6 Fix #1 (Compounding S1 + Rollback S1.1): WAL-safe
    # capture. The store enables WAL mode universally
    # (`store/db.py::_sqlite_on_connect`), so SQLite splits live
    # writes across `<db>`, `<db>-wal`, and `<db>-shm`. Capturing
    # only the main DB file is a TORN snapshot — rollback either
    # corrupts (wal+shm reference a different main file) or loses
    # every write that was still in the WAL. Two-step fix:
    #   (a) Checkpoint the WAL into the main file so we can take a
    #       clean snapshot. wal_checkpoint(TRUNCATE) drains WAL +
    #       resets it to zero bytes, leaving the main file
    #       self-contained.
    #   (b) Also capture `<db>-wal` and `<db>-shm` sidecars if
    #       they still exist after checkpoint — defence in depth
    #       against a concurrent writer that opens a new
    #       transaction mid-snapshot.
    _checkpoint_wal(db_path)
    captured: list[Path] = [db_path]
    for sidecar_suffix in ("-wal", "-shm"):
        sidecar = db_path.with_name(db_path.name + sidecar_suffix)
        if sidecar.is_file() and sidecar.stat().st_size > 0:
            captured.append(sidecar)
    captured.extend(Path(p) for p in extra_paths)

    # Build the archive into a sibling tmp file then os.replace so a
    # crash mid-write doesn't leave a half-built archive at the final
    # path. The directory itself stays — `list_snapshots` filters by
    # presence of the archive, so an empty subdir is benign.
    tmp_fd, tmp_name = tempfile.mkstemp(
        prefix=".state.tar.gz.", dir=str(subdir)
    )
    os.close(tmp_fd)
    tmp_path = Path(tmp_name)
    try:
        with tarfile.open(tmp_path, "w:gz") as tar:
            for src in captured:
                # arcname = basename so extraction doesn't recreate
                # absolute paths inside the archive (a security
                # consideration for tar specifically — see
                # `data_filter` use in rollback_to). We don't need
                # per-file metadata beyond the name.
                tar.add(str(src), arcname=src.name)
        # Verify non-empty BEFORE replacing — if the tar happened to
        # silently produce a zero-byte file (out of disk between open
        # and close, for instance) we want to refuse rather than
        # publish an empty snapshot.
        size = tmp_path.stat().st_size
        if size == 0:
            raise SnapshotError(
                f"snapshot archive {tmp_path!r} is zero bytes; refusing "
                f"to publish — the caller's safety net would be empty"
            )
        os.replace(tmp_path, archive_path)
    except SnapshotError:
        # Clean up the failed tmp before re-raising.
        tmp_path.unlink(missing_ok=True)
        raise
    except Exception as exc:
        tmp_path.unlink(missing_ok=True)
        raise SnapshotError(f"snapshot failed for {db_path!r}: {exc}") from exc

    # Write sidecars (label, paths manifest). These are non-critical
    # — the archive itself is the snapshot — so failures here log
    # via the dataclass having empty label/paths rather than raising.
    try:
        (subdir / "label.txt").write_text(label, encoding="utf-8")
        (subdir / "paths.txt").write_text(
            "\n".join(str(p) for p in captured), encoding="utf-8"
        )
    except OSError:
        # Don't fail the snapshot for a sidecar write failure; the
        # archive is what protects the rollback. Sidecars are
        # operator-facing metadata.
        pass

    return Snapshot(
        snapshot_id=snapshot_id,
        created_at=_parse_snapshot_id(base_snapshot_id),
        label=label,
        paths=tuple(captured),
        archive_path=archive_path,
        size_bytes=archive_path.stat().st_size,
    )


# ---------------------------------------------------------------------------
# list_snapshots
# ---------------------------------------------------------------------------


def list_snapshots(snapshot_dir: Path) -> list[Snapshot]:
    """Return Snapshot manifests for every valid subdir of
    `snapshot_dir`, sorted oldest-first (FIFO).

    A subdir is "valid" iff it has a recognizable snapshot_id name
    AND contains `state.tar.gz`. Subdirs that fail either check are
    silently skipped — manual operator inspection (mkdir test/
    inside .snapshots/) shouldn't break the CLI.
    """
    snapshot_dir = Path(snapshot_dir)
    if not snapshot_dir.is_dir():
        return []
    out: list[Snapshot] = []
    for entry in sorted(snapshot_dir.iterdir()):
        if not entry.is_dir():
            continue
        # Snapshot id may include the microsecond-suffix collision
        # branch from take_snapshot; that's a different shape. Accept
        # the canonical shape; for the suffixed form fall back to a
        # best-effort parse.
        archive = entry / _ARCHIVE_FILENAME
        if not archive.is_file():
            continue
        snapshot_id = entry.name
        try:
            created_at = _parse_snapshot_id(snapshot_id)
        except ValueError:
            # Suffixed id (collision case): shape is
            # `YYYYMMDDTHHMMSS<6digits>Z`. Strip the 6-digit
            # microsecond + trailing Z, re-append the Z, and parse.
            if (
                snapshot_id.endswith("Z")
                and len(snapshot_id) == len("YYYYMMDDTHHMMSS") + 6 + 1
            ):
                try:
                    canonical = snapshot_id[: len("YYYYMMDDTHHMMSS")] + "Z"
                    created_at = _parse_snapshot_id(canonical)
                except ValueError:
                    continue
            else:
                continue
        out.append(
            Snapshot(
                snapshot_id=snapshot_id,
                created_at=created_at,
                label=_read_label(entry),
                paths=_read_paths_manifest(entry),
                archive_path=archive,
                size_bytes=archive.stat().st_size,
            )
        )
    # `sorted(iterdir())` already gives lexicographic order which ==
    # chronological for the canonical id shape; sort by created_at
    # explicitly so suffixed-id collisions land in the right spot.
    out.sort(key=lambda s: s.created_at)
    return out


# ---------------------------------------------------------------------------
# prune_snapshots
# ---------------------------------------------------------------------------


def prune_snapshots(
    snapshot_dir: Path, keep_last: int = _DEFAULT_KEEP_LAST
) -> int:
    """Delete the oldest snapshots beyond `keep_last`, EXCEPT those
    with a `protected:` label prefix. Returns the count pruned.

    Pinned snapshots don't count against `keep_last` — i.e. if you
    have 10 snapshots, 3 of which are pinned, `prune_snapshots(dir,
    keep_last=5)` leaves you with 3 pinned + the 5 most recent
    unpinned = 8 total.
    """
    if keep_last < 0:
        raise ValueError(f"keep_last must be >= 0, got {keep_last}")
    snaps = list_snapshots(Path(snapshot_dir))
    # Split into pinned (always-keep) and unpinned. Unpinned get the
    # FIFO pruning treatment.
    unpinned = [s for s in snaps if not s.label.startswith(_PROTECTED_LABEL_PREFIX)]
    if len(unpinned) <= keep_last:
        return 0
    to_prune = unpinned[: len(unpinned) - keep_last]
    pruned = 0
    for snap in to_prune:
        try:
            shutil.rmtree(snap.archive_path.parent)
            pruned += 1
        except OSError:
            # Skip an entry we can't delete (permissions, in-use on
            # Windows) rather than failing the whole prune.
            continue
    return pruned


# ---------------------------------------------------------------------------
# rollback_to
# ---------------------------------------------------------------------------


def _is_db_locked(db_path: Path) -> bool:
    """Best-effort check that no live SQLite connection holds the DB.

    SQLite uses advisory locks on the DB file; the canonical way to
    probe is to try to open a new connection in EXCLUSIVE mode and
    issue a write — if it succeeds the DB was not held.

    We use a lighter check: presence of a SQLite WAL/SHM sidecar in
    use is fine (those exist whenever the DB has been opened in WAL
    mode and aren't a lock signal), but we DO try a sqlite3 BEGIN
    EXCLUSIVE on a short timeout. If that raises OperationalError
    we treat the DB as locked.

    This isn't bulletproof — a connection can grab the lock between
    our check and the os.replace — but it catches the obvious caller
    bug (forgot to close before rollback) loudly.
    """
    import sqlite3

    try:
        conn = sqlite3.connect(str(db_path), timeout=0.5, isolation_level=None)
    except sqlite3.OperationalError:
        return True
    try:
        try:
            conn.execute("BEGIN EXCLUSIVE")
        except sqlite3.OperationalError:
            return True
        finally:
            try:
                conn.execute("ROLLBACK")
            except sqlite3.OperationalError:
                pass
    finally:
        conn.close()
    return False


def rollback_to(
    snapshot_id: str,
    *,
    snapshot_dir: Path,
    target_db_path: Path,
) -> None:
    """Restore `target_db_path` from the snapshot identified by
    `snapshot_id`.

    Raises SnapshotError on:
      - snapshot_id not found under snapshot_dir
      - target_db_path is currently locked (caller must close all
        live engine connections first — see hermes synthesis: the
        m4 promoter will dispose of its engine before invoking
        rollback in the failure-recovery path)

    The replacement is atomic: the archive is extracted to a sibling
    tmp directory first, then `os.replace` swaps the target file
    into place. If extraction fails mid-stream the original
    target_db_path is untouched.

    Any `extra_paths` captured in the original snapshot are restored
    to their original absolute paths (read from the `paths.txt`
    sidecar). The DB file is identified by being the first entry in
    the sidecar — matching `take_snapshot`'s ordering.
    """
    snapshot_dir = Path(snapshot_dir)
    target_db_path = Path(target_db_path)

    subdir = snapshot_dir / snapshot_id
    archive_path = subdir / _ARCHIVE_FILENAME
    if not archive_path.is_file():
        raise SnapshotError(
            f"snapshot {snapshot_id!r} not found under {snapshot_dir!r}; "
            f"check `liquid-org-rollback list` for the available ids"
        )

    if target_db_path.exists() and _is_db_locked(target_db_path):
        raise SnapshotError(
            f"target DB {target_db_path!r} is currently locked; close "
            f"all live engine connections before rolling back so the "
            f"atomic file replace cannot race a writer"
        )

    # Original captured-paths manifest tells us where each archived
    # file should go. If sidecar is missing, fall back to "only the
    # DB" semantics.
    manifest = _read_paths_manifest(subdir)
    extract_root = Path(tempfile.mkdtemp(prefix="liquid-rollback-"))
    try:
        with tarfile.open(archive_path, "r:gz") as tar:
            # tarfile.data_filter (Python 3.12+) blocks absolute paths
            # and path-traversal members. Our snapshots only contain
            # basenames so the filter is a no-op in the happy path —
            # but defends against a malformed/attacker-edited archive.
            tar.extractall(path=str(extract_root), filter="data")

        # Build dest map from the manifest. Each archived member
        # lives at `extract_root / basename(source_path)` (see
        # take_snapshot's `arcname=src.name`).
        if manifest:
            sources = list(manifest)
        else:
            # No sidecar — assume the target_db_path is the single
            # member, identified by its basename inside the archive.
            sources = [target_db_path]

        # Pre-flight: every expected member must exist in the
        # extracted tree before we touch any live file. We never
        # want a half-applied rollback.
        extracted_files: dict[Path, Path] = {}
        for src in sources:
            extracted = extract_root / Path(src).name
            if not extracted.is_file():
                raise SnapshotError(
                    f"snapshot {snapshot_id!r} archive is missing "
                    f"expected member {src.name!r}; rollback aborted "
                    f"before any live file was touched"
                )
            extracted_files[Path(src)] = extracted

        # Apply each restore via os.replace. Order: DB first (most
        # important), extras after. os.replace is atomic on a single
        # filesystem; we make sure dest parent dirs exist.
        for dest, extracted in extracted_files.items():
            dest.parent.mkdir(parents=True, exist_ok=True)
            os.replace(str(extracted), str(dest))
    finally:
        shutil.rmtree(extract_root, ignore_errors=True)


__all__ = [
    "Snapshot",
    "SnapshotError",
    "list_snapshots",
    "prune_snapshots",
    "rollback_to",
    "take_snapshot",
]
