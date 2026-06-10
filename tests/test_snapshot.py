"""v1.3-m2 — Tests for snapshot + rollback engine + CLI."""

from __future__ import annotations

import sqlite3
import tarfile
from datetime import UTC, datetime
from pathlib import Path

import pytest

from liquid_org.cli import rollback as rollback_cli
from liquid_org.state.snapshot import (
    Snapshot,
    SnapshotError,
    list_snapshots,
    prune_snapshots,
    rollback_to,
    take_snapshot,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def db_with_row(tmp_path):
    """A real SQLite DB with one row so we can assert content
    survives round-tripping through the archive."""
    db = tmp_path / "live.db"
    conn = sqlite3.connect(str(db))
    try:
        conn.execute("CREATE TABLE t (id INTEGER PRIMARY KEY, v TEXT)")
        conn.execute("INSERT INTO t (v) VALUES ('original')")
        conn.commit()
    finally:
        conn.close()
    return db


def _read_v(db_path: Path) -> str | None:
    conn = sqlite3.connect(str(db_path))
    try:
        row = conn.execute("SELECT v FROM t ORDER BY id LIMIT 1").fetchone()
        return None if row is None else row[0]
    finally:
        conn.close()


def _mutate_v(db_path: Path, new_value: str) -> None:
    conn = sqlite3.connect(str(db_path))
    try:
        conn.execute("UPDATE t SET v = ? WHERE id = 1", (new_value,))
        conn.commit()
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# take_snapshot — happy path + dataclass shape
# ---------------------------------------------------------------------------


def test_take_snapshot_creates_archive_and_returns_dataclass(db_with_row, tmp_path):
    snap_dir = tmp_path / "snaps"
    snap = take_snapshot(db_with_row, label="m4 pre-promoter", snapshot_dir=snap_dir)
    assert isinstance(snap, Snapshot)
    assert snap.archive_path.is_file()
    assert snap.size_bytes > 0
    assert snap.label == "m4 pre-promoter"
    assert snap.paths == (db_with_row,)
    # snapshot_id round-trips to UTC
    assert isinstance(snap.created_at, datetime)
    assert snap.created_at.tzinfo is UTC


def test_take_snapshot_uses_default_snapshot_dir(db_with_row):
    snap = take_snapshot(db_with_row, label="default-dir")
    try:
        assert snap.archive_path.parent.parent == db_with_row.parent / ".snapshots"
    finally:
        # Clean up the snapshot dir we created next to the DB so we
        # don't leak between tests (tmp_path is auto-cleaned).
        import shutil
        shutil.rmtree(db_with_row.parent / ".snapshots", ignore_errors=True)


def test_take_snapshot_raises_on_missing_db(tmp_path):
    missing = tmp_path / "nope.db"
    with pytest.raises(SnapshotError, match="non-existent"):
        take_snapshot(missing, label="x", snapshot_dir=tmp_path / "snaps")


def test_take_snapshot_raises_on_missing_extra_path(db_with_row, tmp_path):
    missing = tmp_path / "registry.json"
    with pytest.raises(SnapshotError, match="extra_paths"):
        take_snapshot(
            db_with_row,
            label="x",
            snapshot_dir=tmp_path / "snaps",
            extra_paths=(missing,),
        )


def test_take_snapshot_raises_on_zero_byte_archive(
    db_with_row, tmp_path, monkeypatch
):
    """Simulate the silent-tar-failure case: monkeypatch tarfile.open
    to produce a zero-byte file. The snapshot must refuse to publish.
    """
    import liquid_org.state.snapshot as snap_mod

    real_open = snap_mod.tarfile.open

    class _EmptyTar:
        def __init__(self, *a, **kw):
            self._args = a
            # write a zero-byte file at the requested path
            Path(a[0]).write_bytes(b"")

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def add(self, *a, **kw):
            pass

    monkeypatch.setattr(
        snap_mod.tarfile,
        "open",
        lambda *a, **kw: _EmptyTar(*a, **kw) if "w" in (kw.get("mode", a[1] if len(a) > 1 else "")) or "w" in str(a) else real_open(*a, **kw),
    )
    with pytest.raises(SnapshotError, match="zero bytes"):
        take_snapshot(db_with_row, label="x", snapshot_dir=tmp_path / "snaps")


# ---------------------------------------------------------------------------
# list_snapshots
# ---------------------------------------------------------------------------


def test_list_snapshots_empty_when_dir_missing(tmp_path):
    assert list_snapshots(tmp_path / "does-not-exist") == []


def test_list_snapshots_returns_oldest_first(db_with_row, tmp_path, monkeypatch):
    snap_dir = tmp_path / "snaps"
    import liquid_org.state.snapshot as snap_mod

    ids = iter(["20260101T000000Z", "20260101T000005Z"])
    monkeypatch.setattr(snap_mod, "_make_snapshot_id", lambda: next(ids))
    s1 = take_snapshot(db_with_row, label="first", snapshot_dir=snap_dir)
    s2 = take_snapshot(db_with_row, label="second", snapshot_dir=snap_dir)
    snaps = list_snapshots(snap_dir)
    assert [s.snapshot_id for s in snaps] == [s1.snapshot_id, s2.snapshot_id]
    assert snaps[0].created_at <= snaps[-1].created_at


def test_list_snapshots_skips_subdirs_without_archive(db_with_row, tmp_path):
    snap_dir = tmp_path / "snaps"
    take_snapshot(db_with_row, label="real", snapshot_dir=snap_dir)
    # Manually create a junk subdir
    (snap_dir / "operator-mkdir").mkdir()
    (snap_dir / "20200101T000000Z").mkdir()  # well-shaped but no archive
    snaps = list_snapshots(snap_dir)
    assert len(snaps) == 1


# ---------------------------------------------------------------------------
# prune_snapshots
# ---------------------------------------------------------------------------


def test_prune_snapshots_deletes_oldest_beyond_keep(db_with_row, tmp_path, monkeypatch):
    snap_dir = tmp_path / "snaps"
    # Distinct, monotonic snapshot_ids via direct override of the
    # id-mint helper. Avoids monkeypatching the whole `datetime`
    # symbol (which would break strptime/replace inside the module).
    import liquid_org.state.snapshot as snap_mod

    ids = iter([f"2026010{1+i}T000000Z" for i in range(5)])
    monkeypatch.setattr(snap_mod, "_make_snapshot_id", lambda: next(ids))
    snaps = [
        take_snapshot(db_with_row, label=f"s{i}", snapshot_dir=snap_dir)
        for i in range(5)
    ]
    assert len(snaps) == 5
    pruned = prune_snapshots(snap_dir, keep_last=2)
    assert pruned == 3
    remaining = list_snapshots(snap_dir)
    assert len(remaining) == 2
    # Newest 2 survive
    assert [s.label for s in remaining] == ["s3", "s4"]


def test_prune_snapshots_protects_pinned(db_with_row, tmp_path, monkeypatch):
    snap_dir = tmp_path / "snaps"
    import liquid_org.state.snapshot as snap_mod

    ids = iter([f"2026010{1+i}T000000Z" for i in range(5)])
    monkeypatch.setattr(snap_mod, "_make_snapshot_id", lambda: next(ids))
    take_snapshot(db_with_row, label="protected:release-1.0", snapshot_dir=snap_dir)
    take_snapshot(db_with_row, label="s1", snapshot_dir=snap_dir)
    take_snapshot(db_with_row, label="s2", snapshot_dir=snap_dir)
    take_snapshot(db_with_row, label="s3", snapshot_dir=snap_dir)
    take_snapshot(db_with_row, label="s4", snapshot_dir=snap_dir)

    pruned = prune_snapshots(snap_dir, keep_last=2)
    # 4 unpinned, keep 2, prune 2.
    assert pruned == 2
    labels = sorted(s.label for s in list_snapshots(snap_dir))
    assert "protected:release-1.0" in labels
    assert "s3" in labels and "s4" in labels


def test_prune_noop_when_under_keep(db_with_row, tmp_path):
    snap_dir = tmp_path / "snaps"
    take_snapshot(db_with_row, label="solo", snapshot_dir=snap_dir)
    assert prune_snapshots(snap_dir, keep_last=5) == 0


def test_prune_rejects_negative_keep(tmp_path):
    with pytest.raises(ValueError):
        prune_snapshots(tmp_path, keep_last=-1)


# ---------------------------------------------------------------------------
# rollback_to — round trip + atomicity + error paths
# ---------------------------------------------------------------------------


def test_rollback_round_trips_db_content(db_with_row, tmp_path):
    snap_dir = tmp_path / "snaps"
    snap = take_snapshot(db_with_row, label="pre-mutation", snapshot_dir=snap_dir)
    assert _read_v(db_with_row) == "original"
    _mutate_v(db_with_row, "MUTATED")
    assert _read_v(db_with_row) == "MUTATED"
    rollback_to(
        snap.snapshot_id, snapshot_dir=snap_dir, target_db_path=db_with_row
    )
    assert _read_v(db_with_row) == "original"


def test_rollback_raises_on_unknown_snapshot_id(db_with_row, tmp_path):
    snap_dir = tmp_path / "snaps"
    snap_dir.mkdir()
    with pytest.raises(SnapshotError, match="not found"):
        rollback_to(
            "20990101T000000Z",
            snapshot_dir=snap_dir,
            target_db_path=db_with_row,
        )


def test_rollback_is_atomic_under_mid_replace_failure(
    db_with_row, tmp_path, monkeypatch
):
    """If os.replace raises mid-rollback, the original DB stays intact.

    We mutate the DB after the snapshot, then patch os.replace to raise
    on the FIRST call. The atomic-replace contract means the live DB
    must still contain the post-mutation contents (the rollback's
    failure was clean — no half-written DB).
    """
    snap_dir = tmp_path / "snaps"
    snap = take_snapshot(db_with_row, label="pre", snapshot_dir=snap_dir)
    _mutate_v(db_with_row, "POST")
    assert _read_v(db_with_row) == "POST"

    import liquid_org.state.snapshot as snap_mod

    real_replace = snap_mod.os.replace
    calls = {"n": 0}

    def boom(src, dst):
        # Allow the temp-dir cleanup `os.replace` calls (if any) but
        # raise on the first DB-target replace. The implementation
        # only calls os.replace for the actual restore here.
        if calls["n"] == 0 and str(dst) == str(db_with_row):
            calls["n"] += 1
            raise OSError("simulated mid-write failure")
        return real_replace(src, dst)

    monkeypatch.setattr(snap_mod.os, "replace", boom)
    with pytest.raises(OSError, match="simulated"):
        rollback_to(
            snap.snapshot_id, snapshot_dir=snap_dir, target_db_path=db_with_row
        )
    # Original DB still has post-mutation contents.
    assert _read_v(db_with_row) == "POST"


def test_rollback_restores_extra_paths(db_with_row, tmp_path):
    snap_dir = tmp_path / "snaps"
    registry = tmp_path / "registry.json"
    registry.write_text('{"version": 1}', encoding="utf-8")
    snap = take_snapshot(
        db_with_row,
        label="extras",
        snapshot_dir=snap_dir,
        extra_paths=(registry,),
    )
    # Mutate both DB and registry
    _mutate_v(db_with_row, "M")
    registry.write_text('{"version": 99}', encoding="utf-8")
    assert registry.read_text() == '{"version": 99}'
    rollback_to(
        snap.snapshot_id, snapshot_dir=snap_dir, target_db_path=db_with_row
    )
    assert _read_v(db_with_row) == "original"
    assert registry.read_text() == '{"version": 1}'
    # Snapshot manifest had both paths
    assert len(snap.paths) == 2


def test_rollback_archive_contains_basenames_only(db_with_row, tmp_path):
    """Defense: the archive must store entries by basename, not by
    absolute path. Otherwise rollback on a different operator's
    machine would try to recreate the original absolute path."""
    snap_dir = tmp_path / "snaps"
    snap = take_snapshot(db_with_row, label="basename", snapshot_dir=snap_dir)
    with tarfile.open(snap.archive_path, "r:gz") as tar:
        names = tar.getnames()
    assert names == [db_with_row.name]


# ---------------------------------------------------------------------------
# CLI — argparse subcommands
# ---------------------------------------------------------------------------


def test_cli_list_on_empty_dir(tmp_path, capsys):
    rc = rollback_cli.main(
        ["list", "--snapshot-dir", str(tmp_path / "empty-snaps")]
    )
    out = capsys.readouterr().out
    assert rc == 0
    assert "no snapshots" in out


def test_cli_snapshot_creates_file(db_with_row, tmp_path, capsys):
    snap_dir = tmp_path / "snaps"
    rc = rollback_cli.main([
        "snapshot",
        "--label", "via cli",
        "--db", str(db_with_row),
        "--snapshot-dir", str(snap_dir),
    ])
    out = capsys.readouterr().out
    assert rc == 0
    assert "snapshot created" in out
    assert list(snap_dir.iterdir())  # at least one snapshot subdir


def test_cli_list_shows_created_snapshot(db_with_row, tmp_path, capsys):
    snap_dir = tmp_path / "snaps"
    rollback_cli.main([
        "snapshot",
        "--label", "first",
        "--db", str(db_with_row),
        "--snapshot-dir", str(snap_dir),
    ])
    capsys.readouterr()  # discard
    rc = rollback_cli.main([
        "list",
        "--snapshot-dir", str(snap_dir),
    ])
    out = capsys.readouterr().out
    assert rc == 0
    assert "first" in out


def test_cli_to_prompts_for_yes_confirmation(db_with_row, tmp_path, capsys, monkeypatch):
    """Without --force the CLI MUST ask `type 'yes' to confirm:` and
    proceed only on `yes`. We feed `yes` via monkeypatched input()."""
    snap_dir = tmp_path / "snaps"
    rollback_cli.main([
        "snapshot",
        "--label", "pre",
        "--db", str(db_with_row),
        "--snapshot-dir", str(snap_dir),
    ])
    capsys.readouterr()
    _mutate_v(db_with_row, "MUTATED")
    assert _read_v(db_with_row) == "MUTATED"
    snap_id = list_snapshots(snap_dir)[0].snapshot_id
    monkeypatch.setattr("builtins.input", lambda _prompt="": "yes")
    rc = rollback_cli.main([
        "to", snap_id,
        "--db", str(db_with_row),
        "--snapshot-dir", str(snap_dir),
    ])
    out = capsys.readouterr().out
    assert rc == 0
    assert "rolled back" in out
    assert _read_v(db_with_row) == "original"


def test_cli_to_aborts_when_user_types_non_yes(
    db_with_row, tmp_path, capsys, monkeypatch
):
    snap_dir = tmp_path / "snaps"
    rollback_cli.main([
        "snapshot",
        "--label", "pre",
        "--db", str(db_with_row),
        "--snapshot-dir", str(snap_dir),
    ])
    capsys.readouterr()
    _mutate_v(db_with_row, "MUTATED")
    snap_id = list_snapshots(snap_dir)[0].snapshot_id
    monkeypatch.setattr("builtins.input", lambda _prompt="": "no")
    rc = rollback_cli.main([
        "to", snap_id,
        "--db", str(db_with_row),
        "--snapshot-dir", str(snap_dir),
    ])
    out = capsys.readouterr().out
    assert rc == 1
    assert "aborted" in out
    # DB untouched — still has the mutation.
    assert _read_v(db_with_row) == "MUTATED"


def test_cli_to_force_skips_confirmation(db_with_row, tmp_path, capsys):
    snap_dir = tmp_path / "snaps"
    rollback_cli.main([
        "snapshot",
        "--label", "pre",
        "--db", str(db_with_row),
        "--snapshot-dir", str(snap_dir),
    ])
    capsys.readouterr()
    _mutate_v(db_with_row, "MUTATED")
    snap_id = list_snapshots(snap_dir)[0].snapshot_id
    rc = rollback_cli.main([
        "to", snap_id,
        "--db", str(db_with_row),
        "--snapshot-dir", str(snap_dir),
        "--force",
    ])
    out = capsys.readouterr().out
    assert rc == 0
    assert "rolled back" in out
    assert _read_v(db_with_row) == "original"


def test_cli_prune_runs_without_error(db_with_row, tmp_path, capsys):
    snap_dir = tmp_path / "snaps"
    rollback_cli.main([
        "snapshot", "--label", "a",
        "--db", str(db_with_row), "--snapshot-dir", str(snap_dir),
    ])
    capsys.readouterr()
    rc = rollback_cli.main([
        "prune", "--keep", "5", "--snapshot-dir", str(snap_dir),
    ])
    out = capsys.readouterr().out
    assert rc == 0
    assert "pruned" in out


def test_cli_label_sanitization_strips_control_chars(
    db_with_row, tmp_path, capsys
):
    """An operator-supplied label containing ANSI escape bytes must be
    stripped before the label sidecar is written. Belt-and-suspenders
    against the `list` output rendering attacker-chosen ANSI."""
    snap_dir = tmp_path / "snaps"
    bad_label = "good\x1b[31mRED\x1b[0m\x00name"
    rc = rollback_cli.main([
        "snapshot",
        "--label", bad_label,
        "--db", str(db_with_row),
        "--snapshot-dir", str(snap_dir),
    ])
    assert rc == 0
    capsys.readouterr()
    snaps = list_snapshots(snap_dir)
    assert len(snaps) == 1
    assert "\x1b" not in snaps[0].label
    assert "\x00" not in snaps[0].label
    # Visible text preserved (control chars stripped, the rest intact).
    assert "good" in snaps[0].label
    assert "RED" in snaps[0].label
    assert "name" in snaps[0].label


def test_cli_unknown_snapshot_returns_nonzero(
    db_with_row, tmp_path, capsys
):
    snap_dir = tmp_path / "snaps"
    snap_dir.mkdir()
    rc = rollback_cli.main([
        "to", "20990101T000000Z",
        "--db", str(db_with_row),
        "--snapshot-dir", str(snap_dir),
        "--force",
    ])
    err = capsys.readouterr().err
    assert rc == 2
    assert "rollback failed" in err
