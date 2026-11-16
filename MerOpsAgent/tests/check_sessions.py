"""Check stored sessions for orphaned tool results (the bug that caused the 400)."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agent.config import load_settings  # noqa: E402
from agent.loop import Agent  # noqa: E402
from agent.memory import SessionStore  # noqa: E402


def _old_window(messages: list[dict], limit: int) -> list[dict]:
    """What load_history used to do: take the newest N rows, no boundary check."""
    return messages[-limit:] if len(messages) > limit else messages


def _orphans(messages: list[dict]) -> list[dict]:
    requested = {
        call.get("id")
        for message in messages
        for call in (message.get("tool_calls") or [])
        if isinstance(call, dict)
    }
    return [
        m for m in messages
        if m.get("role") == "tool" and m.get("tool_call_id") not in requested
    ]


def main() -> int:
    settings = load_settings()
    store = SessionStore(settings.db_path)
    try:
        sessions = store.list_sessions()
        if not sessions:
            print("no stored sessions")
            return 0
        for session in sessions:
            messages = store.load_history(session["id"], limit=1000)
            limit = settings.max_session_turns

            old_window = _old_window(messages, limit)
            old_orphans = _orphans(old_window)

            new_window = store.load_history(session["id"], limit=limit)
            new_orphans = _orphans(new_window)
            pruned = Agent._prune_orphans(list(new_window))

            print(f"session {session['id']}: {len(messages)} messages, window {limit}")
            print(f"  old window : starts with '{old_window[0].get('role')}'"
                  f" -> {len(old_orphans)} orphaned tool results")
            print(f"  new window : starts with '{new_window[0].get('role')}'"
                  f" -> {len(new_orphans)} orphaned tool results")
            print(f"  after prune: {len(pruned)} messages, {len(_orphans(pruned))} orphaned")
            if old_orphans:
                print(f"  OLD window would have failed with: "
                      f"tool id {old_orphans[0].get('tool_call_id')!r} not found")
    finally:
        store.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
