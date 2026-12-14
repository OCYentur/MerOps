"""Failure log.

When the agent cannot answer, the fact must not disappear. Every failed turn
is appended to a JSON Lines file with enough context to reproduce it:

    timestamp, agent_name, model, channel, session, user, input, error

JSON Lines because it is append-only, greppable, and needs no schema change
to add a field later.
"""

from __future__ import annotations

import json
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


class FailureLog:
    """Append-only record of turns that did not produce an answer."""

    def __init__(self, path: Path | str, *, agent_name: str = "", model: str = "", base_url: str = "") -> None:
        self.path = Path(path)
        self.agent_name = agent_name
        self.model = model
        self.base_url = base_url
        self._lock = threading.Lock()
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def record(
        self,
        *,
        user_input: str,
        error: str,
        reason: str = "",
        channel: str = "",
        session_id: str = "",
        user_id: str = "",
        stopped_reason: str = "",
        steps: int = 0,
        tools_used: list[str] | None = None,
        action: str = "",
        extra: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Write one failure record and return it."""
        entry: dict[str, Any] = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "agent_name": self.agent_name,
            "model": self.model,
            "base_url": self.base_url,
            "channel": channel,
            "session_id": session_id,
            "user_id": user_id,
            "input": user_input,
            "error": error,
            "reason": reason,
            "stopped_reason": stopped_reason,
            "steps": steps,
            "tools_used": tools_used or [],
            "action": action,
        }
        if extra:
            entry["extra"] = extra

        line = json.dumps(entry, ensure_ascii=False, default=str)
        with self._lock:
            with self.path.open("a", encoding="utf-8") as handle:
                handle.write(line + "\n")
        return entry

    # -- reading ---------------------------------------------------------
    def read(self, limit: int = 20) -> list[dict[str, Any]]:
        """Most recent failures, newest first."""
        if not self.path.exists():
            return []
        entries: list[dict[str, Any]] = []
        try:
            with self.path.open("r", encoding="utf-8") as handle:
                for line in handle:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        entries.append(json.loads(line))
                    except json.JSONDecodeError:
                        continue
        except OSError:
            return []
        return list(reversed(entries))[:limit]

    def count(self) -> int:
        return len(self.read(limit=10**9))
