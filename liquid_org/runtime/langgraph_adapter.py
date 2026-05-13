"""Minimal LangGraph PoC.

Single-node graph that proves the substrate works end-to-end on this machine:
compile -> invoke -> checkpoint persists -> state replayable.

Real org compilation (multi-talent topologies) lands in W2. This file is the
W1 kill-switch — if it ever breaks, that's the signal to revisit the runtime
choice BEFORE W2 contracts harden.
"""

from __future__ import annotations

import sqlite3
from typing import TypedDict

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph


class EchoState(TypedDict):
    messages: list[str]


def _echo_node(state: EchoState) -> dict:
    last = state["messages"][-1] if state["messages"] else ""
    return {"messages": state["messages"] + [f"echo: {last}"]}


def build_echo_graph(sqlite_conn: sqlite3.Connection):
    """Compile a 1-node echo graph with a SQLite checkpointer.

    Pass `sqlite3.connect(":memory:")` for ephemeral, or a file path for
    a persistent checkpoint store.
    """
    graph = StateGraph(EchoState)
    graph.add_node("echo", _echo_node)
    graph.add_edge(START, "echo")
    graph.add_edge("echo", END)
    return graph.compile(checkpointer=SqliteSaver(sqlite_conn))
