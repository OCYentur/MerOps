"""Prove the regression: old store windowing + old agent trimming = broken transcript.

The bug had two halves:
  1. the store windowed history by raw row count, so it could start in the
     middle of a tool exchange (a `tool` message whose `assistant` request
     was cut away);
  2. the agent only pruned orphans when *its own* limit was exceeded, so the
     orphan from (1) was sent to the model API verbatim.
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agent.config import PROJECT_ROOT, Settings  # noqa: E402
from agent.loop import Agent  # noqa: E402
from agent.llm import MockLLM  # noqa: E402
from agent.memory import SessionStore  # noqa: E402
from agent.registry import build_registry  # noqa: E402


def old_load_history(store: SessionStore, session_id: str, limit: int) -> list[dict]:
    """load_history before the fix: newest N rows, no boundary check."""
    rows = store._connect().execute(  # noqa: SLF001 - intentional
        "SELECT role, content, tool_calls, tool_call_id, name FROM messages "
        "WHERE session_id = ? ORDER BY id DESC LIMIT ?",
        (session_id, limit),
    ).fetchall()
    messages: list[dict] = []
    for row in reversed(rows):
        message: dict = {"role": row["role"], "content": row["content"] or ""}
        if row["tool_calls"]:
            import json

            message["tool_calls"] = json.loads(row["tool_calls"])
        if row["tool_call_id"]:
            message["tool_call_id"] = row["tool_call_id"]
        if row["name"]:
            message["name"] = row["name"]
        messages.append(message)
    return messages


def old_trim_history(self, history):
    """Agent._trim_history before the fix."""
    messages = [m for m in history if m.get("role") != "system"]
    limit = self.config.max_history_messages
    if len(messages) <= limit:
        return messages
    kept = messages[-limit:]
    while kept and kept[0].get("role") == "tool":
        kept.pop(0)
    return kept


def build_session(store: SessionStore) -> str:
    """A session whose tail is: assistant(tool_calls) -> tool -> assistant."""
    session_id = store.session_id_for("web", "u1")
    store.append(session_id, "user", "what espresso machines do you sell?")
    store.append(
        session_id,
        "assistant",
        "",
        tool_calls=[
            {
                "id": "call_parent",
                "type": "function",
                "function": {"name": "search_products", "arguments": "{}"},
            }
        ],
    )
    store.append(session_id, "tool", '{"ok": true}', tool_call_id="call_parent", name="search_products")
    store.append(session_id, "assistant", "We sell the E1 and the E2 Pro.")
    store.append(session_id, "user", "and the price?")
    return session_id


def report(label: str, sent: list[dict]) -> None:
    requested = {
        call["id"] for message in sent for call in (message.get("tool_calls") or [])
    }
    orphans = [
        m for m in sent
        if m.get("role") == "tool" and m.get("tool_call_id") not in requested
    ]
    verdict = (
        "BROKEN -> API rejects with 'tool result's tool id not found'"
        if orphans
        else "valid"
    )
    print(f"{label}: {len(sent)} messages, {len(orphans)} orphaned tool results  [{verdict}]")
    for orphan in orphans:
        print(f"      orphan tool result id={orphan['tool_call_id']!r}")


def main() -> int:
    settings = Settings()
    settings.project_root = PROJECT_ROOT
    settings.catalog_path = PROJECT_ROOT / "data" / "catalog.json"
    registry = build_registry(settings)

    with tempfile.TemporaryDirectory() as tmp:
        store = SessionStore(Path(tmp) / "s.sqlite")
        try:
            session_id = build_session(store)

            # Window of 3 cuts between the assistant request and its result.
            old_window = old_load_history(store, session_id, 3)
            print(f"old store window (limit 3) starts with '{old_window[0].get('role')}'")

            llm_old = MockLLM(["Done."])
            agent_old = Agent(llm_old, registry)
            agent_old._trim_history = old_trim_history.__get__(agent_old)  # noqa: SLF001
            agent_old.run("and the price?", old_window)
            report("OLD store + OLD agent", llm_old.calls[0])

            new_window = store.load_history(session_id, limit=3)
            print(f"new store window (limit 3) starts with '{new_window[0].get('role')}'")

            llm_new = MockLLM(["Done."])
            agent_new = Agent(llm_new, registry)
            agent_new.run("and the price?", new_window)
            report("NEW store + NEW agent", llm_new.calls[0])
        finally:
            store.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
