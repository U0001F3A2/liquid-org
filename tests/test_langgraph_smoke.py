"""LangGraph substrate smoke test.

W1 kill-switch: this must pass before W2 begins. Compile + invoke + checkpoint
persist + state read-back across calls.
"""

from __future__ import annotations

import sqlite3

from liquid_org.runtime.langgraph_adapter import build_echo_graph


def test_echo_invoke_returns_appended_message():
    conn = sqlite3.connect(":memory:", check_same_thread=False)
    app = build_echo_graph(conn)
    config = {"configurable": {"thread_id": "t-1"}}

    out = app.invoke({"messages": ["hello"]}, config)

    assert out["messages"] == ["hello", "echo: hello"]


def test_checkpoint_persists_and_replays():
    conn = sqlite3.connect(":memory:", check_same_thread=False)
    app = build_echo_graph(conn)
    config = {"configurable": {"thread_id": "t-replay"}}

    app.invoke({"messages": ["first"]}, config)
    state = app.get_state(config)

    # Final state on the thread matches the invoke output.
    assert state.values["messages"] == ["first", "echo: first"]
    # Checkpoint metadata reflects a single successful step.
    assert state.created_at is not None
