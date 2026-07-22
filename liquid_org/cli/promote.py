"""v1.3-m4 — CLI for the promoter.

  liquid-org-promote run --db PATH [--snapshot-dir DIR]
                          [--limit-topology N] [--limit-talent N]
                          [--dry-run] [--skip-snapshot]
                          [--skip-lifecycle]

  liquid-org-promote inventor-pass --db PATH
                          [--lookback-days N] [--min-cluster-size N]
                          [--task-class CLS] [--dry-run]

  liquid-org-promote list-review --db PATH
                          [--kind topology|talent|all] [--limit N]

  liquid-org-promote approve --db PATH
                          --kind topology|talent --id N [--approver NAME]

  liquid-org-promote reject  --db PATH
                          --kind topology|talent --id N [--approver NAME]
                          [--reason TEXT]

Reports the promotion-pass results + lifecycle summary + snapshot id.
`--dry-run` runs the lifecycle pre-pass + reports what WOULD be
promoted without writing.

v1.3-m6.2: `inventor-pass` walks recent failed trials, clusters them
by proximate-cause talent, and asks the inventor for a candidate
talent for each cluster. Conservative-fail (per-cluster errors don't
poison the pass). Buffered candidates are then eligible for the
regular `run` promotion pass.

v1.3-m6.2.1: explicitly pins the inventor's LLM to
DEFAULT_INVENTOR_MODEL (Opus). The bare `AnthropicCaller()`
default is haiku, matching the promoter's gate default — same
checkpoint produces AND judges, violating both judge-independence
hygiene and the intended strong-model default for talent invention.
Also threads the live talent pool to the inventor's collision
check (was falling back to stale SEED_TALENTS — inventor-promoted
talents from prior passes were invisible, producing `t-X-v2`,
`-v3` clones).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from liquid_org.composition.llm import AnthropicCaller
from liquid_org.feedback.auto_evolve import (
    cluster_recent_failures,
    run_inventor_pass,
)
from liquid_org.feedback.candidate_buffer import (
    list_review_pending_talent_proposals,
    list_review_pending_topology_suggestions,
)
from liquid_org.feedback.promoter import (
    approve_review_pending_talent,
    approve_review_pending_topology,
    reject_review_pending_talent,
    reject_review_pending_topology,
    run_promotion_pass,
)
from liquid_org.orchestrator import _load_talent_pool
from liquid_org.store.db import create_all, make_engine
from liquid_org.talents.inventor import DEFAULT_INVENTOR_MODEL


def _print_run_report(run) -> None:
    print(f"Promoter run: {run.promoter_run_id}")
    print(f"  started_at : {run.started_at.isoformat()}")
    print(f"  ended_at   : {run.ended_at.isoformat()}")
    if run.aborted:
        print(f"  ABORTED    : {run.abort_reason}")
        return
    if run.lifecycle_summary is not None:
        print(f"  lifecycle  : total_inspected={run.lifecycle_summary.total_inspected}")
        if run.lifecycle_summary.counts:
            for (entity, transition), n in sorted(
                run.lifecycle_summary.counts.items()
            ):
                print(f"               {entity}:{transition} = {n}")
    if run.snapshot is not None:
        print(f"  snapshot   : {run.snapshot.snapshot_id} "
              f"({run.snapshot.size_bytes} bytes)")
    print(
        f"  topology   : promoted={run.n_topology_promoted()} "
        f"rejected={run.n_topology_rejected()} "
        f"deferred_to_review={run.n_topology_deferred()}"
    )
    print(
        f"  talent     : promoted={run.n_talent_promoted()} "
        f"rejected={run.n_talent_rejected()} "
        f"deferred_to_review={run.n_talent_deferred()}"
    )
    if run.topology_results:
        print()
        print("  topology details:")
        for r in run.topology_results:
            verdict = "PROMOTED" if r.decision else "rejected"
            print(f"    id={r.candidate_id} [{verdict}] {r.reason}")
    if run.talent_results:
        print()
        print("  talent details:")
        for r in run.talent_results:
            verdict = "PROMOTED" if r.decision else "rejected"
            print(f"    id={r.candidate_id} [{verdict}] {r.reason}")


def _print_inventor_report(result) -> None:
    print(f"Inventor pass: wall_time={result.wall_time_s:.2f}s")
    print(f"  clusters_found            : {result.clusters_found}")
    print(f"  clusters_passed_threshold : {result.clusters_passed_threshold}")
    print(f"  proposals_made            : {result.proposals_made}")
    print(f"  proposals_buffered        : {result.proposals_buffered}")
    print(f"  skipped_no_change         : {result.skipped_no_change}")
    print(f"  skipped_buffer_error      : {result.skipped_buffer_error}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="liquid-org-promote",
        description=(
            "Walk the v1.3-m1 candidate buffer; for each pending "
            "candidate, run the v0.9 judge stack as a gate; on "
            "pass, atomic-swap into live SEED_TALENTS / org_graphs. "
            "Wraps the pass in a v1.3-m2 snapshot for rollback "
            "safety and runs the v1.3-m3 lifecycle pre-pass first."
        ),
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    run = sub.add_parser("run", help="execute one promotion pass")
    run.add_argument(
        "--db", type=Path, required=True,
        help="path to the SQLite DB to read/promote against",
    )
    run.add_argument(
        "--snapshot-dir", type=Path, default=None,
        help="directory for pre-mutation snapshots "
             "(default: <db_path>.parent / '.snapshots')",
    )
    run.add_argument("--limit-topology", type=int, default=50)
    run.add_argument("--limit-talent", type=int, default=20)
    run.add_argument(
        "--dry-run", action="store_true",
        help="run lifecycle + report counts; skip snapshot + writes",
    )
    run.add_argument(
        "--skip-snapshot", action="store_true",
        help="skip the pre-mutation snapshot (NOT for production)",
    )
    run.add_argument(
        "--skip-lifecycle", action="store_true",
        help="skip the lifecycle pre-pass (caller already ran it)",
    )
    run.add_argument(
        "--require-review", action="store_true",
        help=(
            "v1.3-m6.3: route gate-passed candidates to STATUS_"
            "REVIEW_PENDING instead of merging into live state. A "
            "human reviewer then runs `approve --id N` / `reject "
            "--id N` to finalize. The auto-gate becomes advisory; "
            "the human is the load-bearing gate."
        ),
    )

    inventor = sub.add_parser(
        "inventor-pass",
        help="cluster recent failures + buffer inventor proposals",
    )
    inventor.add_argument(
        "--db", type=Path, required=True,
        help="path to the SQLite DB to read failures from",
    )
    inventor.add_argument(
        "--lookback-days", type=int, default=7,
        help="how far back to scan org_graphs for failed trials",
    )
    inventor.add_argument(
        "--min-cluster-size", type=int, default=3,
        help="minimum failure count for a cluster to seed a proposal",
    )
    inventor.add_argument(
        "--task-class", type=str, default=None,
        help=(
            "restrict the scan to one task_class (e.g., 'self_mod', "
            "'toy', 'real_repo'). Default: scan all classes. "
            "Per-class invocation is recommended — without it the "
            "highest-volume class dominates and the inventor's "
            "proposals get optimized for whichever distribution "
            "wins on count rather than signal quality."
        ),
    )
    inventor.add_argument(
        "--dry-run", action="store_true",
        help=(
            "scan + report cluster counts that WOULD be inspected, "
            "without running the inventor or writing to the buffer. "
            "Useful as a sanity check before paying inventor cost."
        ),
    )
    inventor.add_argument(
        "--include-inventor-promoted", action="store_true",
        help=(
            "v1.3-m6.3: by default, inventor-promoted talents are "
            "NOT chosen as cluster heads (recursion guard against "
            "t-X → t-X-v2 clone runaway). Pass this flag to disable "
            "the guard and let invented talents head clusters again."
        ),
    )

    list_review = sub.add_parser(
        "list-review",
        help="show candidates awaiting human approve/reject",
    )
    list_review.add_argument("--db", type=Path, required=True)
    list_review.add_argument(
        "--kind", choices=("topology", "talent", "all"), default="all",
        help="which buffer to list (default: all)",
    )
    list_review.add_argument(
        "--limit", type=int, default=50,
        help="max rows per kind (default: 50)",
    )

    approve = sub.add_parser(
        "approve",
        help="approve a review_pending candidate → merge into live",
    )
    approve.add_argument("--db", type=Path, required=True)
    approve.add_argument(
        "--kind", choices=("topology", "talent"), required=True,
    )
    approve.add_argument("--id", type=int, required=True)
    approve.add_argument(
        "--approver", type=str, default="human",
        help="identifier recorded as the human reviewer (default 'human')",
    )

    reject = sub.add_parser(
        "reject",
        help="reject a review_pending candidate → mark rejected",
    )
    reject.add_argument("--db", type=Path, required=True)
    reject.add_argument(
        "--kind", choices=("topology", "talent"), required=True,
    )
    reject.add_argument("--id", type=int, required=True)
    reject.add_argument(
        "--approver", type=str, default="human",
        help="identifier recorded as the human reviewer (default 'human')",
    )
    reject.add_argument(
        "--reason", type=str, default=None,
        help="optional free-text reason recorded in promotion_evidence",
    )

    args = parser.parse_args(argv)
    if not args.db.exists():
        print(f"DB not found: {args.db}", file=sys.stderr)
        return 1
    engine = make_engine(f"sqlite:///{args.db}")
    create_all(engine)

    if args.cmd == "run":
        run_result = run_promotion_pass(
            engine,
            db_path=args.db,
            snapshot_dir=args.snapshot_dir,
            limit_topology=args.limit_topology,
            limit_talent=args.limit_talent,
            dry_run=args.dry_run,
            skip_snapshot=args.skip_snapshot,
            skip_lifecycle=args.skip_lifecycle,
            human_review_required=args.require_review,
        )
        _print_run_report(run_result)
        return 0 if not run_result.aborted else 1

    if args.cmd == "list-review":
        if args.kind in ("topology", "all"):
            topo = list_review_pending_topology_suggestions(
                engine, limit=args.limit
            )
            print(f"Topology suggestions awaiting review: {len(topo)}")
            for r in topo:
                print(
                    f"  id={r.id} kind={r.kind} src={r.payload.get('src')} "
                    f"dst={r.payload.get('dst')} "
                    f"pattern={r.payload.get('pattern')} "
                    f"confidence={r.confidence}"
                )
        if args.kind in ("talent", "all"):
            tal = list_review_pending_talent_proposals(
                engine, limit=args.limit
            )
            print(f"Talent proposals awaiting review: {len(tal)}")
            for r in tal:
                # v1.3-m6.3.1 (Goodhart Sev-1): surface the AUTO-GATE
                # verdict (decision + reason), not just the inventor's
                # self-reported confidence. The human should see what
                # the gate concluded and why, then judge independently
                # — anchoring on the inventor's own self-score is the
                # exact metric-rubber-stamp the human gate must avoid.
                ev = r.promotion_evidence or {}
                gate_decision = ev.get("gate_verdict_decision")
                gate_reason = (ev.get("gate_verdict_reason") or "")[:160]
                gate_conf = ev.get("gate_verdict_confidence")
                print(
                    f"  id={r.id} proposed_id={r.proposed_talent_id_hint} "
                    f"proximate={r.proximate_talent_id}"
                )
                print(
                    f"      inventor_self_confidence={r.confidence} | "
                    f"GATE: decision={gate_decision} "
                    f"confidence={gate_conf}"
                )
                if gate_reason:
                    print(f"      gate_reason: {gate_reason}")
        return 0

    if args.cmd == "approve":
        if args.kind == "topology":
            # Topology approve is status-only (no live mutation), so
            # no snapshot is needed.
            result = approve_review_pending_topology(
                engine, args.id, approver=args.approver
            )
        else:
            # v1.3-m6.3.1: pass db_path so approve snapshots before
            # the live talent insert (the deferral-pass snapshot is
            # stale by now).
            result = approve_review_pending_talent(
                engine, args.id, approver=args.approver,
                db_path=args.db,
            )
        print(f"approve id={args.id} kind={args.kind}: {result.reason}")
        return 0 if result.decision else 1

    if args.cmd == "reject":
        if args.kind == "topology":
            result = reject_review_pending_topology(
                engine, args.id, approver=args.approver,
                reason=args.reason,
            )
        else:
            result = reject_review_pending_talent(
                engine, args.id, approver=args.approver,
                reason=args.reason,
            )
        print(f"reject id={args.id} kind={args.kind}: {result.reason}")
        # reject "succeeds" when it actually transitioned the row.
        # PromotionResult.decision is False for rejections by design;
        # we treat a "not found" or "wrong status" as failure (exit 1).
        if (
            "not found" in result.reason
            or "review_pending" in result.reason
        ):
            return 1
        return 0

    if args.cmd == "inventor-pass":
        exclude_invented = not args.include_inventor_promoted
        if args.dry_run:
            clusters = cluster_recent_failures(
                engine,
                lookback_days=args.lookback_days,
                min_cluster_size=args.min_cluster_size,
                task_class=args.task_class,
                exclude_inventor_promoted=exclude_invented,
            )
            print(
                f"Inventor pass DRY-RUN: would inspect "
                f"{len(clusters)} cluster(s)"
            )
            for c in clusters:
                print(
                    f"  proximate={c.proximate_talent_id} "
                    f"size={c.cluster_size}"
                )
            return 0
        # v1.3-m6.2.1: pin Opus explicitly (the bare AnthropicCaller()
        # default is haiku, which matches the promoter's gate default —
        # same checkpoint as judge). Also thread the live talent pool
        # so the inventor's collision check sees previously-promoted
        # talents and doesn't propose near-clones.
        client = AnthropicCaller(model=DEFAULT_INVENTOR_MODEL)
        existing_talents = _load_talent_pool(engine)
        result = run_inventor_pass(
            engine,
            lookback_days=args.lookback_days,
            min_cluster_size=args.min_cluster_size,
            task_class=args.task_class,
            exclude_inventor_promoted=exclude_invented,
            existing_talents=existing_talents,
            client=client,
        )
        _print_inventor_report(result)
        return 0

    parser.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
