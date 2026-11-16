"""Human approval for tools that change the outside world.

Booking a meeting or sending an email is not something the agent should do
unattended by default. Three policies:

- ``auto``   : run the tool (default for local development)
- ``prompt`` : ask the operator on the terminal
- ``chat``   : ask the user in the conversation - the tool call is refused
                until the user replies with an explicit confirmation

The broker never lets model output approve itself: the confirmation has to
come from a human turn.
"""

from __future__ import annotations

import re
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable

CONFIRM_WORDS = (
    "yes",
    "yep",
    "yeah",
    "confirm",
    "confirmed",
    "go ahead",
    "do it",
    "please do",
    "proceed",
    "approved",
    "approve",
    "book it",
    "send it",
)

REFUSE_WORDS = ("no", "nope", "cancel", "stop", "don't", "do not", "abort")


@dataclass
class PendingApproval:
    id: str
    tool: str
    arguments: dict[str, Any]
    created_at: str
    decided: bool = False
    approved: bool = False
    consumed: bool = False
    reason: str = ""
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "tool": self.tool,
            "arguments": self.arguments,
            "created_at": self.created_at,
            "decided": self.decided,
            "approved": self.approved,
            "reason": self.reason,
        }


@dataclass
class Decision:
    approved: bool
    reason: str = ""
    request_id: str = ""


def _mentions_confirmation(text: str) -> bool:
    lowered = (text or "").strip().lower()
    if not lowered:
        return False
    if any(word in lowered for word in REFUSE_WORDS):
        return False
    return any(re.search(rf"\b{re.escape(word)}\b", lowered) for word in CONFIRM_WORDS)


class ApprovalBroker:
    """Decides whether a dangerous tool may run."""

    def __init__(self, mode: str = "auto") -> None:
        self.mode = mode
        self.pending: dict[str, PendingApproval] = {}

    # -- policy ----------------------------------------------------------
    def decide(
        self,
        tool_name: str,
        arguments: dict[str, Any],
        *,
        prompt: Callable[[str, dict[str, Any]], bool] | None = None,
        user_text: str = "",
    ) -> Decision:
        if self.mode == "auto":
            return Decision(approved=True)

        if self.mode == "prompt":
            if prompt is None:
                return Decision(approved=False, reason="no interactive approval handler available")
            try:
                approved = prompt(tool_name, arguments)
            except Exception as exc:  # noqa: BLE001
                return Decision(approved=False, reason=f"approval handler failed: {exc}")
            return Decision(approved=approved, reason="" if approved else "the operator declined")

        if self.mode == "chat":
            return self._decide_chat(tool_name, arguments, user_text)

        return Decision(approved=False, reason=f"unknown approval mode '{self.mode}'")

    def _decide_chat(
        self, tool_name: str, arguments: dict[str, Any], user_text: str
    ) -> Decision:
        # 1. An approval already granted for this exact call.
        for pending in self.pending.values():
            if pending.tool == tool_name and pending.approved and pending.arguments == arguments:
                pending.consumed = True
                return Decision(approved=True, request_id=pending.id)

        # 2. The human said "yes" in this very turn.
        if _mentions_confirmation(user_text):
            for pending in reversed(list(self.pending.values())):
                if pending.tool == tool_name and not pending.approved and not pending.consumed:
                    pending.approved = True
                    pending.decided = True
                    return Decision(approved=True, request_id=pending.id)

        # 3. Otherwise ask the user.
        request = PendingApproval(
            id=f"apr_{uuid.uuid4().hex[:10]}",
            tool=tool_name,
            arguments=arguments,
            created_at=datetime.now(timezone.utc).isoformat(),
        )
        self.pending[request.id] = request
        return Decision(
            approved=False,
            reason=(
                f"'{tool_name}' needs the user's confirmation before it runs. "
                "Ask the user to confirm, then repeat the call once they have."
            ),
            request_id=request.id,
        )

    # -- deferred decisions ----------------------------------------------
    def approve(self, request_id: str) -> bool:
        pending = self.pending.get(request_id)
        if pending is None or pending.approved:
            return False
        pending.decided = True
        pending.approved = True
        return True

    def deny(self, request_id: str, reason: str = "denied") -> bool:
        pending = self.pending.get(request_id)
        if pending is None:
            return False
        pending.decided = True
        pending.approved = False
        pending.reason = reason
        return True

    def get(self, request_id: str) -> PendingApproval | None:
        return self.pending.get(request_id)

    def list_pending(self) -> list[PendingApproval]:
        return [p for p in self.pending.values() if not p.decided and not p.consumed]
