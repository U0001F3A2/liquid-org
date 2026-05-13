# liquid-org

Agent organizations as first-class persisted data: a Talent Pool, an Org
Graph Store, a Composition Layer, and a Feedback Loop. Personal 4-week
dogfood. See `proposal.md` for the full PRD and `contracts/` for the four
component contracts.

## Status — W1 (this directory is the W1 baseline)

| Layer | State |
|---|---|
| SQLite + SQLAlchemy Core schemas (talents, org_graphs, org_nodes, org_edges) | ✅ tested round-trip |
| Alembic migrations (batch mode for SQLite, Postgres-ready) | ✅ initial revision applied |
| LangGraph 1-node PoC + SqliteSaver checkpointer | ✅ smoke test passes |
| Eval harness: ruff + pytest + AST validator (LOC delta intentionally out) | ✅ known-good/bad refactors tested |
| 4 contract docs in `contracts/` | ✅ written |
| `pre_registration.md` skeleton | ✅ frozen at W3 Day 1 per the file's own rule |
| Seed talent personas (`liquid_org/talents/seeds.py`) | ✅ 7 personas, schema round-trip tested |
| `task_signature_v2` extraction prompt (`liquid_org/composition/signature.py`) | ✅ wired to Claude (Haiku), schema-validated |
| z-score formula (`liquid_org/feedback/normalize.py`) | ✅ sample-stddev with [-3,+3] clip |
| Composition matcher (Claude-as-matcher) | ✅ ranks all 4 axes in one Haiku call |
| Seed org topologies (linear / hub-and-spoke / debate) | ✅ declared, edges validated against slots |

Requires `ANTHROPIC_API_KEY` (`sk-ant-api...`) **or** `ANTHROPIC_AUTH_TOKEN`
(`sk-ant-oat...`, Claude Code OAuth token) in the environment to invoke the
matcher or signature extractor. Tests inject a fake `LLMCaller`; nothing
in `pytest -q` calls the network.

## Run

```bash
# Run all tests (schemas + LangGraph smoke + grader)
uv run pytest -q

# Re-apply migrations to a fresh DB
rm -f liquid.db && uv run alembic upgrade head
```

## Next

- Fill in the three user-contribution stubs (search `★ USER-CONTRIBUTION`).
- W2 starts on day 8 — see plan at
  `~/.claude/plans/this-is-the-plan-delegated-zephyr.md`.
