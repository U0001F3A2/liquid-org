"""v1.5 ROLLBACK-1 — self-mod-aware revert tool.

    python -m scripts.tools.self_mod_revert <sha|task_key|graph_id> [--dry-run]

Resolves a previously auto-merged self-mod from the rollback-grade JSONL
ledger (`references/self_mod_ledger.jsonl`, written by
`liquid_org.orchestration.self_mod._auto_merge_to_main`), then:

  1. `git revert --no-edit <post_merge_sha>` — undoes the merged commit
     on main. For a fast-forward self-mod merge the `post_merge_sha` IS
     the self-mod commit (the ff moved main directly onto it, no merge
     commit), so reverting that single SHA is the correct inverse. (A
     real merge commit would require `git revert -m 1`; the self-mod
     harness only ever fast-forwards — see `_auto_merge_to_main`'s
     `merge --ff-only` — so the single-commit revert is sound.)
  2. Sets `org_graphs.reverted = True` for the resolved `graph_id` so
     the matcher's `_fetch_candidates` pool never resurfaces the
     known-bad self-mod as a parent.

The ledger is the source of truth precisely because it survives a
`liquid.db` wipe: the revert still works (git history + ledger) even
when the DB row is gone — step 2 is then a no-op (0 rows updated),
which the tool reports rather than treating as an error.

`--dry-run` prints the resolved plan (which SHA would be reverted, which
graph_id would be flagged) and touches NEITHER git NOR the DB.

Mirrors the CLI conventions in `scripts/tools/` (argparse,
`make_engine(DEFAULT_DB_URL)`). The resolution + mutation logic is
factored into pure-ish functions (engine / repo_root / ledger_path
injected) so tests exercise it offline with a stubbed `subprocess`.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

from sqlalchemy.engine import Engine

from liquid_org.orchestration.self_mod import SELF_MOD_LEDGER_RELPATH
from liquid_org.orgs.schema import org_graphs
from liquid_org.store.db import DEFAULT_DB_URL, make_engine

REPO_ROOT = Path(__file__).parent.parent.parent.resolve()


def _read_ledger(ledger_path: Path) -> list[dict[str, Any]]:
    """Load all ledger lines (oldest-first). Empty list when the ledger
    doesn't exist yet. Skips blank / unparseable lines defensively — a
    single corrupt line must not block reverting a valid one."""
    if not ledger_path.exists():
        return []
    records: list[dict[str, Any]] = []
    for line in ledger_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return records


def resolve_target(
    target: str, ledger_path: Path
) -> dict[str, Any] | None:
    """Resolve `<sha|task_key|graph_id>` to the MOST RECENT matching
    ledger record (lines are append-only chronological; the last match
    wins so re-merges of the same task revert the latest landing).

    Match precedence per record: post_merge_sha (exact or prefix) →
    pre_merge_sha (exact or prefix) → graph_id (exact) → task_key
    (exact). Returns None when nothing matches."""
    records = _read_ledger(ledger_path)
    match: dict[str, Any] | None = None
    for rec in records:
        post = str(rec.get("post_merge_sha") or "")
        pre = str(rec.get("pre_merge_sha") or "")
        gid = str(rec.get("graph_id") or "")
        tkey = str(rec.get("task_key") or "")
        if (
            (post and (post == target or post.startswith(target)))
            or (pre and (pre == target or pre.startswith(target)))
            or (gid and gid == target)
            or (tkey and tkey == target)
        ):
            match = rec  # keep scanning → last (newest) match wins
    return match


def _git_revert(post_merge_sha: str, *, repo_root: Path) -> tuple[bool, str]:
    """`git revert --no-edit <sha>` on `repo_root`. Returns (ok, msg)."""
    result = subprocess.run(
        ["git", "revert", "--no-edit", post_merge_sha],
        cwd=repo_root, capture_output=True, text=True,
    )
    return result.returncode == 0, (result.stderr or result.stdout).strip()


def _flag_reverted(graph_id: str, *, engine: Engine) -> int:
    """Set `org_graphs.reverted = True` for `graph_id`. Returns the
    number of rows updated (0 when the row is absent — e.g. the DB was
    wiped after the merge; the git revert above is still authoritative)."""
    with engine.begin() as conn:
        result = conn.execute(
            org_graphs.update()
            .where(org_graphs.c.id == graph_id)
            .values(reverted=True)
        )
    return result.rowcount or 0


def revert_self_mod(
    target: str,
    *,
    engine: Engine,
    repo_root: Path,
    ledger_path: Path,
    dry_run: bool = False,
    json_output: bool = False,
) -> int:
    """Resolve + revert a self-mod by `target`. Returns a process exit
    code (0 = success / dry-run, non-zero = resolution or git failure).

    On `dry_run=True` the resolved plan is printed and NOTHING is
    mutated (no git revert, no DB write)."""
    rec = resolve_target(target, ledger_path)
    if rec is None:
        print(
            f"self_mod_revert: no ledger record matches {target!r} "
            f"in {ledger_path}",
            file=sys.stderr,
        )
        return 2

    graph_id = str(rec.get("graph_id") or "")
    post_sha = str(rec.get("post_merge_sha") or "")
    task_key = str(rec.get("task_key") or "")
    if not post_sha:
        print(
            f"self_mod_revert: matched record for {target!r} has no "
            f"post_merge_sha; cannot revert (record={rec})",
            file=sys.stderr,
        )
        return 3

    if dry_run and json_output:
        print(
            json.dumps(
                {
                    "target": target,
                    "task_key": task_key,
                    "graph_id": graph_id,
                    "pre_merge_sha": rec.get("pre_merge_sha"),
                    "post_merge_sha": post_sha,
                }
            )
        )
        return 0

    print("self_mod_revert plan:")
    print(f"  target arg:      {target}")
    print(f"  task_key:        {task_key}")
    print(f"  graph_id:        {graph_id}")
    print(f"  pre_merge_sha:   {rec.get('pre_merge_sha')}")
    print(f"  post_merge_sha:  {post_sha}  (git revert target)")
    print(f"  repo_root:       {repo_root}")

    if dry_run:
        print("  DRY RUN — no git revert, no DB write performed.")
        return 0

    ok, msg = _git_revert(post_sha, repo_root=repo_root)
    if not ok:
        print(
            f"self_mod_revert: git revert {post_sha} failed: {msg}",
            file=sys.stderr,
        )
        return 4
    print(f"  git revert: OK ({msg.splitlines()[0] if msg else 'reverted'})")

    n = _flag_reverted(graph_id, engine=engine)
    if n == 0:
        print(
            f"  org_graphs.reverted: 0 rows updated for graph_id="
            f"{graph_id} (row absent — DB may have been wiped; git "
            f"revert is authoritative)."
        )
    else:
        print(f"  org_graphs.reverted = True for graph_id={graph_id}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "target",
        help="sha | task_key | graph_id of the auto-merged self-mod to revert",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="print the resolved plan without touching git or the DB",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="with --dry-run, print the resolved plan as a single JSON object",
    )
    parser.add_argument(
        "--ledger",
        default=None,
        help=(
            "override the ledger path (default: "
            f"<repo>/{SELF_MOD_LEDGER_RELPATH})"
        ),
    )
    parser.add_argument(
        "--db-url",
        default=DEFAULT_DB_URL,
        help=f"SQLAlchemy DB URL (default: {DEFAULT_DB_URL})",
    )
    args = parser.parse_args(argv)

    ledger_path = (
        Path(args.ledger)
        if args.ledger
        else REPO_ROOT / SELF_MOD_LEDGER_RELPATH
    )
    engine = make_engine(args.db_url)
    return revert_self_mod(
        args.target,
        engine=engine,
        repo_root=REPO_ROOT,
        ledger_path=ledger_path,
        dry_run=args.dry_run,
        json_output=args.json,
    )


if __name__ == "__main__":
    sys.exit(main())
