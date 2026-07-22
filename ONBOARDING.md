# Liquid Org onboarding

Liquid Org composes a team of model-backed talents, runs the selected topology,
grades the resulting change, and records reusable evidence.

## Quick start

```powershell
uv sync
uv run pytest -q
uv run ruff check .
```

The test suite is hermetic: it uses fake callers and local temporary repositories.
Live model transports are opt-in and are never required for ordinary development.

## Repository map

| Path | Purpose |
|---|---|
| `liquid_org/orchestrator.py` | Composition, retrieval, execution, and graph persistence. |
| `liquid_org/dogfood.py` | Toy-repository experiment harness and result reporting. |
| `liquid_org/composition/` | Signature extraction, matching, templates, prompts, and LLM transports. |
| `liquid_org/runtime/` | Topology compilation, execution state, patch application, and safety helpers. |
| `liquid_org/feedback/` | Outcome recording, promotion, lifecycle, and evolution support. |
| `liquid_org/eval/` | Grading, coverage, AST checks, and optional judge integrations. |
| `liquid_org/orgs/` | Graph schema, seed topologies, and company templates. |
| `liquid_org/talents/` | Talent schema and seed personas. |
| `scripts/` | Runnable demos, calibration drivers, and maintenance tools. |
| `tests/` | Pytest coverage for production behavior. |
| `references/` | Public methodology and implementation references. |

## Core flow

1. `compose_and_run()` derives a task signature and fetches eligible historical graphs.
2. A matcher either reuses a compatible graph or selects a fresh topology and talent assignment.
3. The runtime executes the topology and persists the new graph plus artifacts.
4. A grader records lint, test, AST, coverage, and optional judge evidence.
5. Later retrieval uses only evidence that passes its safety and quality gates.

Read [README.md](./README.md) for the project overview and
[references/INDEX.md](./references/INDEX.md) for the included reference material.

## Adding a talent

1. Add a `TalentSeed` entry in `liquid_org/talents/seeds.py` with an id prefixed by `t-`.
2. Reference the talent from a seed topology or a company-template role as appropriate.
3. Add behavior-focused tests when the talent changes selection or runtime behavior.
4. Run the focused test module and `uv run ruff check .`.

## Adding a company template

1. Add the template to `references/data/company_templates.yaml`.
2. Ensure every `talent_id_hint` points to an existing talent id.
3. Add extraction hints that make the intended task fit explicit.
4. Run `uv run pytest tests/test_company_templates.py`.

## Running a reproducible retrieval experiment

The multi-trial drivers use a seeded, paired ON/OFF schedule. Before starting,
provision and grade a named warmup corpus. Then pass its identifier explicitly:

```powershell
uv run python scripts/tools/run_multi_trial.py 2 --warmup-corpus-id <corpus-id>
```

The harness freezes the eligible warmup graph IDs before its first trial. The OFF
arm uses a seeded random topology and role-agnostic member assignment; the ON arm
uses the same frozen corpus through the normal quality and safety gates.

## Test conventions

- Keep tests hermetic and inject fake LLM callers.
- Use an in-memory or temporary SQLite engine for persistence tests.
- Exercise behavior, not only imports or branches.
- Run focused tests first, then the complete suite for cross-module changes.

## Documentation

Public reference documents intentionally cover the current implementation and
evaluation methods. Historical working material is not required to build, test,
or operate this repository.
