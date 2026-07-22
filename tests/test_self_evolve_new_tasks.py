"""v0.9.2 backlog batch — structural guards for the self-evolution tasks.

The 8 historical `SelfModTask`s in `scripts/self_evolve_loop.py` were all
predicate-true (their CLI flags already landed on main). This batch added
6 new tasks targeting REAL gaps in sibling CLIs — and as of the
in-session-subagent evolution run those 6 have ALSO landed (predicate-true),
so the gated backlog is once again exhausted. These tests pin the contract:

  - the registry actually grew (>= 12) and every task key is unique;
  - the v0.9.2 batch keys are present and have LANDED (predicate-true) —
    a regression guard that the merged flags stay on main. When fresh
    tasks are added to the backlog, assert THEY are predicate-False at
    addition time (genuine work) before relying on this guard;
  - every task (old and new) has a non-empty description + a callable
    predicate.

`scripts.self_evolve_loop` is importable directly (pyproject sets
`pythonpath = ["."]`), the same import style `tests/test_self_evolve_loop.py`
uses — no by-path module loading needed.
"""

from __future__ import annotations

from scripts.self_evolve_loop import REPO_ROOT, TASKS

# The 6 new task keys added in the v0.9.2 backlog batch. Kept explicit (not
# derived by slicing) so a future reorder of TASKS can't silently drop one
# from the "must currently be False" assertion below.
_NEW_TASK_KEYS = frozenset(
    {
        "self-mod-multitrial-quiet-flag",
        "self-mod-multitrial-list-tasks-flag",
        "self-mod-multitrial-seed-flag",
        "self-mod-revert-json-flag",
        "self-mod-calibrated-repos-dir-flag",
        "self-mod-calibrated-no-significance-flag",
    }
)


def test_registry_grew_to_at_least_twelve() -> None:
    assert len(TASKS) >= 12, (
        f"expected the registry to grow to >= 12 tasks, got {len(TASKS)}"
    )


def test_all_task_keys_unique() -> None:
    keys = [t.key for t in TASKS]
    dupes = sorted({k for k in keys if keys.count(k) > 1})
    assert not dupes, f"duplicate task keys in registry: {dupes}"


def test_new_task_keys_are_all_present() -> None:
    keys = {t.key for t in TASKS}
    missing = sorted(_NEW_TASK_KEYS - keys)
    assert not missing, f"expected new task keys not found in registry: {missing}"


def test_every_task_has_description_and_callable_predicate() -> None:
    for t in TASKS:
        assert t.description and t.description.strip(), (
            f"task {t.key!r} has an empty description"
        )
        assert callable(t.predicate), (
            f"task {t.key!r} predicate is not callable"
        )
        assert t.target_files, f"task {t.key!r} has no target_files"


def test_v092_batch_has_landed_predicate_true_today() -> None:
    """The v0.9.2 batch was genuine work when added (each needle absent), and
    the in-session-subagent evolution run merged all 6 — so every key's
    predicate is now True against the live repo. This is a regression guard
    that the merged flags stay on main; a False here means a landed flag was
    reverted. (When a NEW batch is added, gate it with the inverse assertion —
    predicate-False at addition time — so no-op tasks can't slip in.)"""
    by_key = {t.key: t for t in TASKS}
    not_landed = sorted(
        key for key in _NEW_TASK_KEYS if not by_key[key].predicate(REPO_ROOT)
    )
    assert not not_landed, (
        "these v0.9.2 flags were merged but their predicate is now False — "
        f"a landed self-mod flag appears to have been reverted: {not_landed}"
    )
