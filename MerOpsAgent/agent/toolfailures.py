"""Classify a failed tool call: whose problem is it?

A tool that fails is not the same thing as a tool that answers "no". The
difference decides what the customer is told:

- **repairable** - the model called the tool wrong (bad arguments, unknown
  tool). The model can fix it on the next step, so the turn continues.
- **business** - the request itself cannot be satisfied (the slot is taken,
  the product does not exist). The model can explain that to the customer
  without exposing anything about the agent itself.
- **pending** - a human still has to say yes. In a chat this is the normal
  flow: the person is asked to confirm. Nothing is broken, nobody is told.
- **declined** - a human said no. A decision, not a fault. Nothing is broken,
  nobody is told.
- **internal** - the agent's own side failed: the call was refused by the
  approval policy, the API was unreachable, the credentials are missing,
  the backend is not connected, the tool raised. The customer must never
  hear about this. The turn is stopped, nothing is sent, and the support
  address is told instead.

The rule is deliberately strict: everything that is not clearly repairable
or clearly business is internal. A customer never learns that a permission,
an approval or an API call failed.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

# The kinds of failed tool call.
REPAIRABLE = "repairable"
BUSINESS = "business"
PENDING = "pending"
DECLINED = "declined"
INTERNAL = "internal"

# What went wrong, in the words the support report uses.
APPROVAL = "approval"
BACKEND = "backend"
PERMISSION = "permission"
API = "api"
FUNCTIONALITY = "functionality"

# The model called the tool wrong. It can try again, so the turn goes on.
_REPAIRABLE_MARKERS = (
    "invalid arguments for",
    "unknown tool",
    "could not call '",
)

# The request cannot be satisfied, and that is the customer's business.
_BUSINESS_MARKERS = (
    "slot_conflict",
    "not found",
    "no such",
    "does not exist",
    "unknown product",
    "no results",
    "already booked",
    "already busy",
)

# These win over the business markers. "the credential file was not found"
# contains "not found", but it is our problem, not the customer's - and the
# customer must never be told that a credential file is missing.
_INTERNAL_FIRST_MARKERS = (
    "not connected",
    "not linked",
    "credential",
    "oauth",
    "refresh token",
    "token expired",
    "expired token",
    "backend",
    "permission",
    "forbidden",
    "unauthorized",
    "unauthorised",
    "access denied",
    "insufficient scope",
    "http 4",
    "http 5",
    "timed out",
    "timeout",
    "unreachable",
    "quota",
    "rate limit",
    "declined",
    "approval",
    "not approved",
    "refused",
)

# Nobody asked for this action. The agent overreached; the model may carry
# on and answer without it. Nothing is broken, so nobody is told.
_NOT_REQUESTED_MARKERS = (
    "not requested by the customer",
)

# The action is waiting for a human to say yes. In a chat that is the
# normal flow - the person is asked to confirm - so it is not a failure and
# nobody is told.
_PENDING_MARKERS = (
    "needs the user's confirmation",
    "confirmation before it runs",
)

# A human said no, and said so plainly. The request is not going to happen;
# that is a decision, not a fault, and nothing is broken.
#
# Note that an unexplained refusal ("the user declined this action", what an
# approval handler returns when it says no without a reason) is NOT here: we
# cannot tell a decision from a broken matcher, so it is treated as ours.
_REFUSED_MARKERS = (
    "the operator declined",
)

# The agent's own side failed.
_APPROVAL_MARKERS = (
    "declined",
    "approval",
    "confirmation before it runs",
    "not approved",
    "refused",
)

_BACKEND_MARKERS = (
    "not connected",
    "not linked",
    "no google credentials",
    "credentials",
    "token",
    "oauth",
    "refresh",
    "stub backend",
    "backend",
)

_PERMISSION_MARKERS = (
    "permission",
    "forbidden",
    "unauthorized",
    "unauthorised",
    "access denied",
    "insufficient scope",
    "scope",
    "401",
    "403",
)

_API_MARKERS = (
    "http 4",
    "http 5",
    "timeout",
    "timed out",
    "connection",
    "unreachable",
    "quota",
    "rate limit",
    "429",
    "500",
    "502",
    "503",
    "504",
    "api",
)


@dataclass
class ToolFailure:
    """One failed tool call, sorted out by whose fault it is."""

    tool: str
    kind: str
    category: str
    error: str

    @property
    def internal(self) -> bool:
        """True when the customer must not be told about this."""
        return self.kind == INTERNAL

    def as_dict(self) -> dict[str, Any]:
        return {
            "tool": self.tool,
            "kind": self.kind,
            "category": self.category,
            "error": self.error,
        }

    def describe(self) -> str:
        return f"{self.tool}: {self.error}"


def _category(error: str) -> str:
    """Which kind of internal problem this is, for the support report."""
    lowered = error.lower()
    if any(marker in lowered for marker in _APPROVAL_MARKERS):
        return APPROVAL
    if any(marker in lowered for marker in _BACKEND_MARKERS):
        return BACKEND
    if any(marker in lowered for marker in _PERMISSION_MARKERS):
        return PERMISSION
    if any(marker in lowered for marker in _API_MARKERS):
        return API
    return FUNCTIONALITY


def classify(tool_name: str, error: str | None) -> ToolFailure | None:
    """Sort a failed tool call out.

    Returns ``None`` when there was no failure, and a :class:`ToolFailure`
    otherwise. The ``kind`` says what may happen next:

    - ``repairable``: the model may try again.
    - ``business``: the model may tell the customer it cannot be done.
    - ``pending``: a human has to say yes; the turn waits.
    - ``declined``: a human said no; the turn ends quietly.
    - ``internal``: the turn is stopped, nothing is sent, support is told.
    """
    if not error:
        return None

    lowered = error.lower()
    if any(marker in lowered for marker in _REPAIRABLE_MARKERS):
        return ToolFailure(tool=tool_name, kind=REPAIRABLE, category=FUNCTIONALITY, error=error)
    if any(marker in lowered for marker in _NOT_REQUESTED_MARKERS):
        return ToolFailure(tool=tool_name, kind=REPAIRABLE, category=FUNCTIONALITY, error=error)
    if any(marker in lowered for marker in _PENDING_MARKERS):
        # Waiting for a human. A normal step in a chat, not a fault.
        return ToolFailure(tool=tool_name, kind=PENDING, category=APPROVAL, error=error)
    if any(marker in lowered for marker in _REFUSED_MARKERS):
        # A human said no. A decision, not a fault.
        return ToolFailure(tool=tool_name, kind=DECLINED, category=APPROVAL, error=error)
    if any(marker in lowered for marker in _INTERNAL_FIRST_MARKERS):
        # Our problem, whatever else the message says.
        return ToolFailure(
            tool=tool_name,
            kind=INTERNAL,
            category=_category(error),
            error=error,
        )
    if any(marker in lowered for marker in _BUSINESS_MARKERS):
        return ToolFailure(tool=tool_name, kind=BUSINESS, category=FUNCTIONALITY, error=error)

    return ToolFailure(
        tool=tool_name,
        kind=INTERNAL,
        category=_category(error),
        error=error,
    )


def is_internal_error(text: str) -> bool:
    """True when a raw error message reads like one of ours.

    Used by the channel layer for failures that never went through a tool
    envelope (a channel that could not reach the mailbox, for instance).
    """
    if not text:
        return False
    lowered = text.lower()
    if any(marker in lowered for marker in _REPAIRABLE_MARKERS):
        return False
    if any(marker in lowered for marker in _NOT_REQUESTED_MARKERS):
        return False
    if any(marker in lowered for marker in _BUSINESS_MARKERS):
        return False
    return True


_WORD = re.compile(r"[a-z]+")


def summarise(error: str, limit: int = 300) -> str:
    """A short, single-line version of an error for a report."""
    collapsed = " ".join(str(error or "").split())
    return collapsed[:limit]
