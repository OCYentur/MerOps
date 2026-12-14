"""Session + transcript storage (SQLite).

The agent is stateless between turns: every channel persists the transcript
here and hands it back on the next turn. That is what lets the same process
serve a web request, a Slack event and an email poll without any of them
holding state in memory - and it is what makes the eventual remote deployment
a non-event.
"""

from __future__ import annotations

import atexit
import json
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from . import db

MAX_OBSERVATION_CHARS = 4000


_SCHEMA = """CREATE TABLE IF NOT EXISTS sessions (
    id          TEXT PRIMARY KEY,
    channel     TEXT NOT NULL,
    user_id     TEXT NOT NULL,
    created_at  TEXT NOT NULL,
    updated_at  TEXT NOT NULL,
    metadata    TEXT
);
CREATE TABLE IF NOT EXISTS messages (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id   TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    role         TEXT NOT NULL,
    content      TEXT NOT NULL DEFAULT '',
    tool_calls   TEXT,
    tool_call_id TEXT,
    name         TEXT,
    created_at   TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_messages_session ON messages(session_id, id);
CREATE INDEX IF NOT EXISTS idx_sessions_user ON sessions(channel, user_id);
"""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


class SessionStore:
    """Thread-safe SQLite store for sessions and transcripts."""

    def __init__(self, db_path: Path | str) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._local = threading.local()
        self._init_lock = threading.RLock()  # reentrant: _connect() locks it too
        with self._init_lock:
            conn = self._connect()
            conn.executescript(_SCHEMA)
            conn.commit()
            self._migrate(conn)
        atexit.register(self.close)

    def _migrate(self, conn: sqlite3.Connection) -> None:
        """Add columns that later versions need, without breaking old databases."""
        columns = {
            row["name"]
            for row in conn.execute("PRAGMA table_info(sessions)").fetchall()
        }
        if "customer_id" not in columns:
            conn.execute("ALTER TABLE sessions ADD COLUMN customer_id TEXT")
            conn.commit()

    def _connect(self) -> sqlite3.Connection:
        return db.connect(self.db_path)

    # -- sessions --------------------------------------------------------
    def session_id_for(self, channel: str, user_id: str) -> str:
        """Return the deterministic session id for a (channel, user) pair."""
        conn = self._connect()
        row = conn.execute(
            "SELECT id FROM sessions WHERE channel = ? AND user_id = ?",
            (channel, user_id),
        ).fetchone()
        if row:
            return str(row["id"])
        session_id = f"{channel}:{user_id}"
        conn.execute(
            "INSERT INTO sessions (id, channel, user_id, created_at, updated_at) "
            "VALUES (?, ?, ?, ?, ?)",
            (session_id, channel, user_id, _now(), _now()),
        )
        return session_id

    def set_customer(self, session_id: str, customer_id: str) -> None:
        """Link a session to the customer record it belongs to."""
        self._connect().execute(
            "UPDATE sessions SET customer_id = ? WHERE id = ?", (customer_id, session_id)
        )

    def sessions_for_customer(self, customer_id: str) -> list[str]:
        rows = self._connect().execute(
            "SELECT id FROM sessions WHERE customer_id = ? ORDER BY updated_at DESC",
            (customer_id,),
        ).fetchall()
        return [str(row["id"]) for row in rows]

    def touch(self, session_id: str) -> None:
        self._connect().execute(
            "UPDATE sessions SET updated_at = ? WHERE id = ?", (_now(), session_id)
        )

    def clear(self, session_id: str) -> None:
        conn = self._connect()
        conn.execute("DELETE FROM messages WHERE session_id = ?", (session_id,))
        conn.execute("DELETE FROM sessions WHERE id = ?", (session_id,))

    def list_sessions(self) -> list[dict[str, Any]]:
        rows = self._connect().execute(
            "SELECT * FROM sessions ORDER BY updated_at DESC"
        ).fetchall()
        return [dict(row) for row in rows]

    # -- messages --------------------------------------------------------
    def append(
        self,
        session_id: str,
        role: str,
        content: str = "",
        *,
        tool_calls: Any = None,
        tool_call_id: str | None = None,
        name: str | None = None,
    ) -> None:
        conn = self._connect()
        conn.execute(
            "INSERT INTO messages (session_id, role, content, tool_calls, tool_call_id, name, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (
                session_id,
                role,
                content,
                json.dumps(tool_calls) if tool_calls is not None else None,
                tool_call_id,
                name,
                _now(),
            ),
        )
        conn.execute("UPDATE sessions SET updated_at = ? WHERE id = ?", (_now(), session_id))

    def load_history(self, session_id: str, limit: int = 40) -> list[dict[str, Any]]:
        """Most recent messages, oldest first, in wire format.

        The window is boundary-aware: if it would start in the middle of a
        tool exchange, it is widened to include the assistant message that
        asked for that result. A cut like that makes the transcript invalid
        for the model API.
        """
        rows = self._connect().execute(
            "SELECT role, content, tool_calls, tool_call_id, name FROM messages "
            "WHERE session_id = ? ORDER BY id DESC LIMIT ?",
            (session_id, limit * 2),
        ).fetchall()
        messages: list[dict[str, Any]] = []
        for row in reversed(rows):
            message: dict[str, Any] = {"role": row["role"], "content": row["content"] or ""}
            if row["tool_calls"]:
                try:
                    message["tool_calls"] = json.loads(row["tool_calls"])
                except json.JSONDecodeError:
                    message["tool_calls"] = None
            if row["tool_call_id"]:
                message["tool_call_id"] = row["tool_call_id"]
            if row["name"]:
                message["name"] = row["name"]
            messages.append(message)

        if len(messages) > limit:
            start = len(messages) - limit
            while start > 0 and messages[start].get("role") == "tool":
                start -= 1
            messages = messages[start:]
        return messages

    def close(self) -> None:
        """Close the shared connections (needed to release the file on Windows)."""
        db.close_all(self.db_path)

    def append_turn(self, session_id: str, user_message: str, result: Any) -> None:
        """Persist a user turn plus the assistant's reply and tool calls."""
        self.append(session_id, "user", user_message)
        for call in getattr(result, "tool_calls", []) or []:
            self.append(
                session_id,
                "assistant",
                "",
                tool_calls=[
                    {
                        "id": call.get("id"),
                        "type": "function",
                        "function": {
                            "name": call.get("name"),
                            "arguments": json.dumps(call.get("arguments", {})),
                        },
                    }
                ],
            )
            observation: dict[str, Any]
            if call.get("ok", True):
                observation = {"ok": True, "result": call.get("data")}
            else:
                observation = {"ok": False, "error": call.get("error")}
            self.append(
                session_id,
                "tool",
                json.dumps(observation, default=str)[:MAX_OBSERVATION_CHARS],
                tool_call_id=call.get("id"),
                name=call.get("name"),
            )
        self.append(session_id, "assistant", getattr(result, "output", "") or "")
