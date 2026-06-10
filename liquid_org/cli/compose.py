"""Unified `liquid-org` umbrella CLI — the installable surface of the compose-org skill.

One command, three subcommands, consolidating the three bundled compose-org
helper scripts into a single source of truth:

  liquid-org plan    "<task>"  [--decision-depth ...] [--output-modality ...]
                               [--no-reuse] [--db URL] [--json]
      Model-free "compose-without-run": builds the OrgPlan JSON (topology +
      member roles + comm edges) and persists an UNGRADED org graph. Makes NO
      model/LLM call and needs NO API key — the *calling* Claude dispatches the
      talent roles itself. Mirrors plan_org.py.

  liquid-org compose "<task>"  [--transport auto|api|agent-sdk|claude-cli]
                               [--model ...] [--no-retrieval] [--db URL] [--json]
      Transport-aware compose + run for unattended/batch use: drives the model
      through an external backend. Transport taxonomy:
        api       = raw Messages API (clean, temperature-controlled, needs an
                    API key) — the MEASUREMENT transport.
        agent-sdk = the Claude Agent SDK (OAuth auth, no API key; TOOL-USING
                    talents) — the PRODUCTION transport (optional dep:
                    `uv sync --extra agent-sdk`).
        claude-cli = the `claude -p` bridge — DEPRECATED, superseded by
                    agent-sdk; kept working as an explicit choice.
      Mirrors compose_org.py.

  liquid-org record  <org_graph_id>  [--ruff-ok/--no-ruff-ok]
                               [--pytest-ok/--no-pytest-ok] [--ast-pass-rate X]
                               [--no-op] [--task-class CLS] [--db URL]
      Closes the loop: grades a composed org graph so high scorers become
      retrieval candidates for future similar tasks. Mirrors record_outcome.py.

  liquid-org           (no subcommand / -h)  →  prints help listing the subcommands.

Exit codes (per subcommand, matching the scripts): 0 ok · 2 usage · 1 runtime.

The three bundled skill scripts (skills/compose-org/scripts/{plan_org,compose_org,
record_outcome}.py) are thin shims onto this module, so there is ONE source of
truth and the skill stays self-contained.
"""

from __future__ import annotations

import argparse
import json
import sys


# ---------------------------------------------------------------------------
# Shared engine setup
# ---------------------------------------------------------------------------


def _make_seeded_engine(db_url: str | None):
    """Build a DB engine, create tables, and seed the talent pool if empty.

    Shared by `plan` and `compose`: both need a talent pool to compose from, and
    a fresh DB has none. Seeding is idempotent (only fires on an empty pool).
    Returns the SQLAlchemy engine.
    """
    import sqlalchemy as sa

    from liquid_org.store.db import DEFAULT_DB_URL, create_all, make_engine
    from liquid_org.talents.schema import talents
    from liquid_org.talents.seeds import seed_talents_into

    engine = make_engine(db_url or DEFAULT_DB_URL)
    create_all(engine)

    with engine.begin() as conn:
        n_talents = conn.execute(
            sa.select(sa.func.count()).select_from(talents)
        ).scalar_one()
    if not n_talents:
        seed_talents_into(engine)
    return engine


# ---------------------------------------------------------------------------
# `plan` — model-free OrgPlan (mirrors plan_org.py)
# ---------------------------------------------------------------------------


def _cmd_plan(args: argparse.Namespace) -> int:
    # Imports are deferred so --help works without the heavy dependency graph.
    from liquid_org.orchestrator import compose_plan

    engine = _make_seeded_engine(args.db)

    try:
        plan = compose_plan(
            args.task,
            engine=engine,
            decision_depth=args.decision_depth,
            output_modality=args.output_modality,
            prefer_reuse=not args.no_reuse,
        )
    except Exception as exc:  # pragma: no cover - environment dependent
        print(f"error: compose_plan failed: {exc}", file=sys.stderr)
        return 1

    print(json.dumps(plan, indent=2))
    return 0


# ---------------------------------------------------------------------------
# `compose` — transport-aware compose + run (mirrors compose_org.py)
# ---------------------------------------------------------------------------


def _wants_code_patch(output_modality: str | None) -> bool:
    """True for signature modalities whose deliverable is a code patch / diff.

    `extract_signature` emits `code-patch`; `plan` also accepts `diff+tests`.
    Match on substrings so any patch/diff-flavored modality routes to the
    proposer-selection path below.
    """
    m = (output_modality or "").lower()
    return "patch" in m or "diff" in m


def _is_proposer_message(msg: dict) -> bool:
    """True when `msg` was produced by the diff-PRODUCING proposer role.

    The deliverable of a code-patch org is the proposer's diff. Slot labels
    (`proposer`) and talent ids (`t-refactor-proposer`) both carry the role,
    so match either — robust to topologies that relabel the slot.
    """
    tid = str(msg.get("talent_id", "")).lower()
    label = str(msg.get("node_label", "")).lower()
    return "proposer" in tid or "proposer" in label


def _final_output(final_state: dict, *, output_modality: str | None = None) -> str:
    """Best-effort extraction of the org's work PRODUCT from the run state.

    The deliverable is selected by output modality + role, NOT by message
    position. In a LINEAR code-patch org the auditor runs LAST — so the naive
    `messages[-1]` surfaced the auditor's lint report and buried the
    proposer's diff (the actual product). For a code-patch / diff modality we
    therefore return the proposer's message; for every other modality
    (report / prose / analysis) the last message legitimately IS the product,
    so the original behavior is preserved. The last message is always the
    final fallback, so this never regresses to empty.

    Selection precedence for a code-patch / diff modality:
      1. the LAST proposer-role message that has non-empty content;
      2. else the LAST message carrying a ``` ```diff ``` fenced block;
      3. else the last message overall (the unchanged default contract).
    """
    msgs = final_state.get("messages") or []
    if msgs:
        if _wants_code_patch(output_modality):
            # Prefer the LAST proposer message (role match is the most
            # reliable signal — a later auditor might quote the diff, but
            # only the proposer authored it).
            for m in reversed(msgs):
                if isinstance(m, dict) and _is_proposer_message(m):
                    content = str(m.get("content", "")).strip()
                    if content:
                        return content
            # No proposer role in this topology — fall back to the last
            # message that actually carries a ```diff fenced block.
            for m in reversed(msgs):
                if isinstance(m, dict) and "```diff" in str(m.get("content", "")):
                    return str(m.get("content", "")).strip()
        # Default / final fallback: the last message (unchanged contract).
        last = msgs[-1]
        if isinstance(last, dict):
            return str(last.get("content", "")).strip()
        return str(last).strip()
    arts = final_state.get("artifacts") or {}
    if isinstance(arts, dict) and arts:
        # late-writer-wins blackboard; show the most informative value
        return "\n".join(f"[{k}]\n{v}" for k, v in arts.items()).strip()
    return ""


def _cmd_compose(args: argparse.Namespace) -> int:
    # Imports are deferred so --help works without the heavy dependency graph.
    import os

    import sqlalchemy as sa

    from liquid_org.orchestrator import compose_and_run
    from liquid_org.orgs.schema import org_graphs

    engine = _make_seeded_engine(args.db)

    # Resolve transport. Transport taxonomy:
    #   api       = AnthropicCaller (raw Messages API): clean completions, real
    #               temperature=0 determinism, metered cost. The MEASUREMENT
    #               path — needs ANTHROPIC_API_KEY (sk-ant-api...).
    #   agent-sdk = Claude Agent SDK (AgentSdkCaller): OAuth auth (no API key),
    #               TOOL-USING talents. The approved PRODUCTION transport that
    #               supersedes claude-cli.
    #   claude-cli = the `claude -p` bridge (DEPRECATED): each talent is a
    #               tool-less Claude Code session, no temperature/cost control.
    #               Kept working as an explicit choice; prefer agent-sdk.
    # `auto`: api if a real API key exists (measurement), else agent-sdk (the
    # OAuth/production default — was claude-cli before agent-sdk shipped).
    transport = args.transport
    if transport == "auto":
        transport = "api" if os.environ.get("ANTHROPIC_API_KEY") else "agent-sdk"

    compose_kwargs: dict = {"retrieval_enabled": not args.no_retrieval}
    if transport == "api":
        # llm_factory / signature_client / matcher_client default to the
        # AnthropicCaller path inside compose_and_run — pass nothing.
        if not os.environ.get("ANTHROPIC_API_KEY"):
            print(
                "error: --transport api needs ANTHROPIC_API_KEY (sk-ant-api...) "
                "in the environment. An OAuth token (sk-ant-oat...) 401s the raw "
                "API; use --transport claude-cli for the OAuth/CLI bridge.",
                file=sys.stderr,
            )
            return 1
    elif transport == "agent-sdk":
        # PRODUCTION transport — the Claude Agent SDK. A real agent loop with
        # tools, driven by the local `claude` CLI's OAuth token (NO API key).
        # Supplies its own seam factory (build_agent_sdk_seams) wiring each
        # talent to an AgentSdkCaller — tool-using talents, the gap the bridge
        # never closed. claude-agent-sdk is an OPTIONAL extra, so fail fast +
        # clean here when it's absent. build_agent_sdk_seams is deliberately
        # lazy-import-safe (it does NOT import the SDK, so the core works
        # without the dep) — therefore the availability gate must be an
        # EXPLICIT `import claude_agent_sdk` at this transport entry, not an
        # incidental side effect of building the seams. This yields the
        # install-hint + rc 1 BEFORE any compose_and_run (no partial run, no
        # spend), instead of a late generic failure from deep in a talent call.
        try:
            import claude_agent_sdk  # noqa: F401 — availability gate for the extra

            from liquid_org.composition.bridge import build_agent_sdk_seams
            seams = build_agent_sdk_seams(args.model)
        except ImportError:
            print(
                "error: --transport agent-sdk needs the Claude Agent SDK, "
                "which is an optional dependency. Install it with "
                "`uv sync --extra agent-sdk` (or `pip install claude-agent-sdk`).",
                file=sys.stderr,
            )
            return 1
        except Exception as exc:  # pragma: no cover - environment dependent
            print(
                f"error: could not build the agent-sdk seams ({exc}).\n"
                "The Agent SDK drives the local `claude` CLI; verify "
                "`claude --version`.",
                file=sys.stderr,
            )
            return 1
        compose_kwargs.update(
            llm_factory=seams["llm_factory"],
            signature_client=seams["signature_client"],
            matcher_client=seams["matcher_client"],
            signature_cache=seams["signature_cache"],
        )
    else:  # claude-cli (DEPRECATED)
        print(
            "warning: --transport claude-cli is deprecated; prefer agent-sdk "
            "(Claude Agent SDK — OAuth auth, tool-using talents).",
            file=sys.stderr,
        )
        try:
            from liquid_org.composition.bridge import build_claude_code_seams
            seams = build_claude_code_seams(args.model)
        except Exception as exc:  # pragma: no cover - environment dependent
            print(
                f"error: could not build the claude-code bridge ({exc}).\n"
                "It shells to the local `claude` CLI; verify `claude --version`.",
                file=sys.stderr,
            )
            return 1
        compose_kwargs.update(
            llm_factory=seams["llm_factory"],
            signature_client=seams["signature_client"],
            matcher_client=seams["matcher_client"],
            signature_cache=seams["signature_cache"],
        )

    _BANNERS = {
        "api": "raw Messages API — clean, temperature-controlled",
        "agent-sdk": "Claude Agent SDK — OAuth auth, tool-using talents",
        "claude-cli": "claude -p bridge — DEPRECATED: nested CC sessions, no temperature",
    }
    print(
        f"[transport: {transport}  ({_BANNERS.get(transport, transport)})]",
        file=sys.stderr,
    )

    try:
        org_graph_id, final_state, signature = compose_and_run(
            args.task, engine=engine, **compose_kwargs
        )
    except Exception as exc:  # pragma: no cover - environment dependent
        print(f"error: compose_and_run failed: {exc}", file=sys.stderr)
        return 1

    # Did retrieval reuse a past org? The new graph's parent_graph_id is set
    # when axis-2 reuse fired.
    with engine.begin() as conn:
        parent = conn.execute(
            sa.select(org_graphs.c.parent_graph_id).where(
                org_graphs.c.id == org_graph_id
            )
        ).scalar_one_or_none()
    reused = parent is not None

    # B (live-smoke follow-up): select the deliverable by the run's output
    # modality, not by message position. signature carries the inferred
    # output_modality; a code-patch org surfaces the proposer's diff rather
    # than a trailing auditor/test report.
    output = _final_output(
        final_state, output_modality=signature.get("output_modality")
    )

    if args.json:
        print(json.dumps({
            "org_graph_id": org_graph_id,
            "reused_past_org": reused,
            "parent_graph_id": parent,
            "decision_depth": signature.get("decision_depth"),
            "output_modality": signature.get("output_modality"),
            "output": output,
        }, indent=2))
        return 0

    print("=" * 64)
    print(f"org graph: {org_graph_id}")
    print(
        f"composition: {'REUSED past org ' + str(parent) if reused else 'assembled fresh'}"
        f"  |  signature: depth={signature.get('decision_depth')} "
        f"modality={signature.get('output_modality')}"
    )
    print("-" * 64)
    print(output or "(no textual output captured; inspect the org graph in the DB)")
    print("=" * 64)
    return 0


# ---------------------------------------------------------------------------
# `record` — grade a composed org graph (mirrors record_outcome.py)
# ---------------------------------------------------------------------------


def _cmd_record(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    if not args.no_op and (args.ruff_ok is None or args.pytest_ok is None):
        parser.error(
            "provide --ruff-ok/--no-ruff-ok AND --pytest-ok/--no-pytest-ok "
            "(or pass --no-op for a do-nothing org)"
        )

    from liquid_org.eval.grader import GraderResult
    from liquid_org.feedback.recorder import record_outcome_for_graph
    from liquid_org.store.db import DEFAULT_DB_URL, make_engine

    engine = make_engine(args.db or DEFAULT_DB_URL)

    # Build a real GraderResult from the checks the caller actually ran.
    ast_validation: dict[str, dict] = {}
    if args.ast_pass_rate is not None:
        # Encode the fraction as N synthetic per-function reports so _ast_score
        # (passed / total) reproduces it; clamp to [0,1].
        rate = max(0.0, min(1.0, args.ast_pass_rate))
        total = 10
        passed = round(rate * total)
        ast_validation = {
            "_reported": {
                f"fn{i}": {
                    "function_preserved": i < passed,
                    "signature_match": i < passed,
                    "node_count_delta": 0,
                }
                for i in range(total)
            }
        }

    grader_result = GraderResult(
        ruff_ok=bool(args.ruff_ok) if not args.no_op else False,
        pytest_ok=bool(args.pytest_ok) if not args.no_op else False,
        ast_validation=ast_validation,
        raw={},
    )

    try:
        normalized = record_outcome_for_graph(
            args.org_graph_id,
            grader_result,
            task_class=args.task_class,
            engine=engine,
            change_applied=not args.no_op,
            no_op_reason="org produced no usable change" if args.no_op else None,
        )
    except ValueError as exc:
        print(f"error: {exc} (is the org_graph_id correct?)", file=sys.stderr)
        return 1
    except Exception as exc:  # pragma: no cover - environment dependent
        print(f"error: record_outcome_for_graph failed: {exc}", file=sys.stderr)
        return 1

    composite_z = normalized.get("composite")
    print("=" * 64)
    print(f"recorded outcome for org graph: {args.org_graph_id}")
    print(f"task_class: {args.task_class}  |  change_applied: {not args.no_op}")
    print(
        f"normalized composite z-score: "
        f"{composite_z if composite_z is not None else 'None (insufficient priors yet)'}"
    )
    print("the org graph now carries a score; high scorers become retrieval "
          "candidates for future similar tasks.")
    print("=" * 64)
    return 0


# ---------------------------------------------------------------------------
# Parser + dispatch
# ---------------------------------------------------------------------------


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="liquid-org",
        description=(
            "Compose, run, and grade liquid-org agent orgs. The installable "
            "surface of the compose-org skill. Subcommands: plan (model-free "
            "OrgPlan), compose (transport-aware compose+run), record (grade an "
            "org graph so the pool learns)."
        ),
    )
    sub = parser.add_subparsers(dest="command")

    # --- plan -------------------------------------------------------------
    plan_p = sub.add_parser(
        "plan",
        help="compose (without running) a model-free org PLAN; emit OrgPlan JSON",
        description=(
            "Compose (without running) a liquid-org agent org plan for one "
            "task. Makes NO model/LLM call and needs NO API key — emits the "
            "OrgPlan JSON for the calling Claude to dispatch itself."
        ),
    )
    plan_p.add_argument("task", help="the task description to compose an org plan for")
    plan_p.add_argument(
        "--db", default=None,
        help="SQLAlchemy DB url (default: liquid-org's DEFAULT_DB_URL, ./liquid.db)",
    )
    plan_p.add_argument(
        "--decision-depth", default="multi-step",
        help="signature axis: one-shot|multi-step|debate (default multi-step)",
    )
    plan_p.add_argument(
        "--output-modality", default="code-patch",
        help="signature axis: code-patch|report|diff+tests (default code-patch)",
    )
    plan_p.add_argument(
        "--no-reuse", action="store_true",
        help="force fresh assembly (disable deterministic top-candidate reuse)",
    )
    plan_p.add_argument(
        "--json", dest="json", action="store_true", default=True,
        help="emit the OrgPlan as JSON (default; this is the only output form)",
    )
    plan_p.set_defaults(func=_cmd_plan)

    # --- compose ----------------------------------------------------------
    compose_p = sub.add_parser(
        "compose",
        help="compose + run an org for one task via an external model backend",
        description="Compose + run a liquid-org agent org for one task.",
    )
    compose_p.add_argument("task", help="the task description to compose an org for")
    compose_p.add_argument(
        "--db", default=None,
        help="SQLAlchemy DB url (default: liquid-org's DEFAULT_DB_URL, ./liquid.db)",
    )
    compose_p.add_argument(
        "--model", default="opus",
        help="model alias for the claude-code bridge: opus|sonnet|haiku (default opus)",
    )
    compose_p.add_argument(
        # The transport enum is EXTENSIBLE: a new backend = a new choice here +
        # a new branch in _cmd_compose that supplies its seam factory.
        "--transport", choices=("auto", "api", "agent-sdk", "claude-cli"),
        default="auto",
        help=(
            "model transport. 'api' = AnthropicCaller (raw Messages API; clean "
            "completions, temperature=0 determinism, metered cost) — the "
            "MEASUREMENT path; needs ANTHROPIC_API_KEY (sk-ant-api...). "
            "'agent-sdk' = the Claude Agent SDK (OAuth auth, no API key; "
            "TOOL-USING talents) — the PRODUCTION transport; needs the optional "
            "claude-agent-sdk dep (uv sync --extra agent-sdk). 'claude-cli' = "
            "the `claude -p` bridge (DEPRECATED; prefer agent-sdk): each talent "
            "is a tool-less Claude Code session, no temperature/cost control. "
            "'auto' (default) = api if ANTHROPIC_API_KEY is set, else agent-sdk."
        ),
    )
    compose_p.add_argument(
        "--no-retrieval", action="store_true",
        help="force fresh assembly (disable org-graph retrieval/reuse)",
    )
    compose_p.add_argument(
        "--json", action="store_true",
        help="emit a machine-readable JSON report instead of the text summary",
    )
    compose_p.set_defaults(func=_cmd_compose)

    # --- record -----------------------------------------------------------
    record_p = sub.add_parser(
        "record",
        help="record a graded outcome for a composed org graph (close the loop)",
        description="Record a graded outcome for a composed org graph.",
    )
    record_p.add_argument(
        "org_graph_id", help="the org graph id printed by `liquid-org compose`"
    )
    record_p.add_argument(
        "--db", default=None, help="DB url (default liquid-org's DEFAULT_DB_URL)"
    )
    record_p.add_argument(
        "--task-class", default="code_refactor",
        help="task class for per-class normalization (default code_refactor)",
    )
    # The two frozen v0.1 binary axes. argparse BooleanOptionalAction gives
    # --ruff-ok / --no-ruff-ok so the grade is explicit, never defaulted silently.
    record_p.add_argument(
        "--ruff-ok", action=argparse.BooleanOptionalAction, default=None,
        help="did `ruff check` pass on the org's change? (required unless --no-op)",
    )
    record_p.add_argument(
        "--pytest-ok", action=argparse.BooleanOptionalAction, default=None,
        help="did `pytest` pass on the org's change? (required unless --no-op)",
    )
    record_p.add_argument(
        "--ast-pass-rate", type=float, default=None,
        help="optional AST-preservation fraction in [0,1] (else vacuous-pass)",
    )
    record_p.add_argument(
        "--no-op", action="store_true",
        help="the org produced no usable change; zero the axes (no reward for do-nothing)",
    )
    record_p.set_defaults(func=_cmd_record)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    if getattr(args, "command", None) is None:
        # No subcommand: print help listing the subcommands (not an error path
        # the caller branches on, but exit 2 to match "usage" semantics).
        parser.print_help()
        return 2

    # `record`'s usage guard needs the parser (for parser.error → exit 2).
    if args.command == "record":
        return int(_cmd_record(args, parser))
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
