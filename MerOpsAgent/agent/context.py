"""Turn context: who the agent is talking to right now.

Tools need to know which customer they are acting for, but the registry is
built once and shared by every channel and every request thread. The current
identity therefore lives in a :class:`contextvars.ContextVar`, which is
isolated per thread and per async task.
"""

from __future__ import annotations

from contextvars import ContextVar, Token
from dataclasses import dataclass, field
from typing import Any


@dataclass
class TurnContext:
    """The customer identity for the turn in progress."""

    channel: str = ""
    external_id: str = ""
    display_name: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def is_known(self) -> bool:
        return bool(self.channel and self.external_id)


_CURRENT: ContextVar[TurnContext] = ContextVar("merops_turn_context", default=TurnContext())


def set_turn_context(context: TurnContext) -> Token:
    """Make ``context`` current for this thread; returns a token for reset."""
    return _CURRENT.set(context)


def get_turn_context() -> TurnContext:
    """The identity of the customer currently being served."""
    return _CURRENT.get()


def reset_turn_context(token: Token) -> None:
    try:
        _CURRENT.reset(token)
    except ValueError:
        pass
