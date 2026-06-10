"""v0.9.2 backlog batch — pins the NEW self-evolution tasks as genuine work.

The 8 historical `SelfModTask`s in `scripts/self_evolve_loop.py` are all
predicate-true (their CLI flags already landed on main), so the gated
auto-merge loop had no work left. This batch adds 6 new tasks targeting
REAL gaps in sibling CLIs. These tests pin the contract that makes the
batch real work for the next run:

  - the registry actually grew (>= 12) and every task key is unique;
  - every NEW task's predicate currently returns False against the live
    REPO_ROOT — i.e. the needle is genuinely absent today, so there IS
    work to do (a predicate that's already True would be a no-op task);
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


def test_new_tasks_are_genuine_work_predicate_false_today() -> None:
    """Each NEW task's predicate must be False against the live repo: the
    needle isn't present yet, so the loop has real work to do. A True here
    means the improvement already landed and the task is a no-op — fix the
    task (pick a still-absent needle) rather than asserting around it."""
    by_key = {t.key: t for t in TASKS}
    already_done = []
    for key in sorted(_NEW_TASK_KEYS):
        task = by_key[key]
        if task.predicate(REPO_ROOT):
            already_done.append(key)
    assert not already_done, (
        "these NEW tasks are already predicate-true (no work left) — "
        f"pick a still-absent needle: {already_done}"
    )
