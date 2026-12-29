"""Human approval for tools that change the outside world.

Booking a meeting or sending an email is not something the agent should do
unattended by default. Four policies:

- ``auto``   : run the tool (default for local development)
- ``prompt`` : ask the operator on the terminal
- ``chat``   : ask the user in the conversation - the tool call is refused
                until the user replies with an explicit confirmation
- ``request``: the customer asked for it - the tool runs when their own
                message asks for that action (used by the email channel,
                where there is no operator to ask)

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

# What a customer has to say for a dangerous tool to run in ``request`` mode.
# These are matched against the customer's own words only - never against a
# quoted part of the thread, where the agent's own words could otherwise
# authorise the next action.
REQUEST_INTENTS: dict[str, tuple[str, ...]] = {
    "create_booking": (
        r"\bbook\b",
        r"\bbooking\b",
        r"\bschedul(?:e|ed|ing)\b",
        r"\bappointment\b",
        r"\breserv(?:e|ed|ation)\b",
        r"\bset (?:up|me up)\b",
        r"\bdemo\b.*\b(?:time|date|slot)\b",
    ),
    "cancel_booking": (
        r"\bcancel\b",
    ),
    "send_email": (
        r"\bsend\b[^\n.]{0,40}\b(?:e-?mail|message|quote|list|details|it|them)\b",
        r"\b(?:e-?mail|message)\b[^\n.]{0,40}\bto\b",
        r"\bforward\b",
        r"\bwrite to\b",
        r"\breply to\b",
    ),
}


def _word_pattern(words: tuple[str, ...]) -> re.Pattern[str]:
    """Match one of the words as a whole word.

    Substring matching is wrong here: "no" appears inside "notes",
    "noted" and "know", so a refusal word would veto every confirmation
    in a real email thread.
    """
    parts = []
    for word in words:
        escaped = re.escape(word).replace(r"\ ", r"\s+")
        parts.append(escaped)
    return re.compile(r"\b(?:" + "|".join(parts) + r")\b", re.IGNORECASE)


_CONFIRM_RE = _word_pattern(CONFIRM_WORDS)
_REFUSE_RE = _word_pattern(REFUSE_WORDS)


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
    if _REFUSE_RE.search(lowered):
        return False
    return bool(_CONFIRM_RE.search(lowered))


def _mentions_request(tool_name: str, text: str) -> bool:
    """True when the customer asked for this action in their own words."""
    patterns = REQUEST_INTENTS.get(tool_name)
    if not patterns:
        return False
    return any(re.search(pattern, text or "", re.IGNORECASE) for pattern in patterns)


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

        if self.mode == "request":
            return self._decide_request(tool_name, arguments, user_text)

        return Decision(approved=False, reason=f"unknown approval mode '{self.mode}'")

    def _decide_request(
        self, tool_name: str, arguments: dict[str, Any], user_text: str
    ) -> Decision:
        """Approve when the customer asked for the action in their own words.

        This is the mode for channels where there is no operator to ask: an
        email from a customer asking to be booked is the authorisation. The
        text is the customer's *own* words - the channel strips the quoted
        thread before it gets here - so a forwarded old instruction cannot
        authorise anything.
        """
        # 1. An approval already granted for this exact call.
        for pending in self.pending.values():
            if pending.tool == tool_name and pending.approved and pending.arguments == arguments:
                pending.consumed = True
                return Decision(approved=True, request_id=pending.id)

        # 2. The customer asked for this.
        if _mentions_request(tool_name, user_text):
            request = self._record(tool_name, arguments)
            request.approved = True
            request.decided = True
            return Decision(approved=True, request_id=request.id)

        # 3. The customer confirmed a request that was pending.
        if _mentions_confirmation(user_text):
            for pending in reversed(list(self.pending.values())):
                if pending.tool == tool_name and not pending.approved and not pending.consumed:
                    pending.approved = True
                    pending.decided = True
                    return Decision(approved=True, request_id=pending.id)

        # 4. Otherwise the call does not happen.
        request = self._record(tool_name, arguments)
        return Decision(
            approved=False,
            reason=(
                f"'{tool_name}' was not requested by the customer in this message, "
                "so it was not carried out. Do not call it again; answer without it."
            ),
            request_id=request.id,
        )

    def _record(self, tool_name: str, arguments: dict[str, Any]) -> PendingApproval:
        """Remember the call so an operator can approve it later."""
        request = PendingApproval(
            id=f"apr_{uuid.uuid4().hex[:10]}",
            tool=tool_name,
            arguments=arguments,
            created_at=datetime.now(timezone.utc).isoformat(),
        )
        self.pending[request.id] = request
        return request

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
