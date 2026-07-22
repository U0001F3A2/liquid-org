"""AST-based refactor validation.

For each top-level function in `before`, compare against `after`:
  - function_preserved: function with the same name still exists
  - signature_match: parameter names + default count match
  - node_count_delta: |after_body_nodes - before_body_nodes|

This is the RefactorBench-style replacement for raw LOC delta — less gameable
because deleting a function body still preserves LOC but produces a node_count
collapse. Used by grader.py as one of four axes.
"""

from __future__ import annotations

import ast
from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class FunctionReport:
    function_preserved: bool
    signature_match: bool
    node_count_before: int
    node_count_after: int
    node_count_delta: int


def _top_level_funcs(tree: ast.Module) -> dict[str, ast.FunctionDef]:
    return {
        node.name: node
        for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    }


def _signature_tuple(fn: ast.FunctionDef) -> tuple:
    args = fn.args
    return (
        tuple(a.arg for a in args.args),
        tuple(a.arg for a in args.kwonlyargs),
        len(args.defaults),
        len(args.kw_defaults),
        bool(args.vararg),
        bool(args.kwarg),
    )


def _body_node_count(fn: ast.FunctionDef) -> int:
    return sum(1 for _ in ast.walk(ast.Module(body=fn.body, type_ignores=[])))


def validate_refactor(
    before_src: str,
    after_src: str,
    *,
    target_functions: list[str] | None = None,
) -> dict[str, dict]:
    # If the proposer's patch landed but produced invalid Python, parsing
    # `after_src` raises SyntaxError. That's a real refactor failure — every
    # target function in `before` should be reported as not-preserved, not
    # propagated as an unhandled exception that kills a dogfood run.
    try:
        before_tree = ast.parse(before_src)
    except SyntaxError:
        # If `before` itself doesn't parse, we can't extract any targets;
        # report nothing rather than guess. This only happens if the test
        # setup is broken (the bootstrap source is always valid Python).
        return {}
    try:
        after_tree = ast.parse(after_src)
    except SyntaxError as e:
        before_funcs = _top_level_funcs(before_tree)
        targets = target_functions or list(before_funcs.keys())
        return {
            name: asdict(
                FunctionReport(
                    function_preserved=False,
                    signature_match=False,
                    node_count_before=_body_node_count(before_funcs[name]),
                    node_count_after=0,
                    node_count_delta=0,
                )
            )
            for name in targets
            if name in before_funcs
        } | {"_syntax_error": {"line": e.lineno, "msg": str(e)[:200]}}
    before_funcs = _top_level_funcs(before_tree)
    after_funcs = _top_level_funcs(after_tree)

    targets = target_functions or list(before_funcs.keys())
    report: dict[str, dict] = {}
    for name in targets:
        b = before_funcs.get(name)
        a = after_funcs.get(name)
        if b is None:
            # Nothing to compare; record as missing in before.
            report[name] = asdict(
                FunctionReport(
                    function_preserved=a is not None,
                    signature_match=False,
                    node_count_before=0,
                    node_count_after=_body_node_count(a) if a else 0,
                    node_count_delta=0,
                )
            )
            continue
        b_nodes = _body_node_count(b)
        a_nodes = _body_node_count(a) if a else 0
        report[name] = asdict(
            FunctionReport(
                function_preserved=a is not None,
                signature_match=(
                    a is not None and _signature_tuple(a) == _signature_tuple(b)
                ),
                node_count_before=b_nodes,
                node_count_after=a_nodes,
                node_count_delta=abs(a_nodes - b_nodes),
            )
        )
    return report
