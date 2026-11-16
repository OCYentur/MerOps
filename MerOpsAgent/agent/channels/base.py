"""Channel base class."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from ..approval import ApprovalBroker
from ..config import Settings
from ..loop import Agent
from ..memory import SessionStore
from ..tools import Tool


@dataclass
class Inbound:
    """A message from a user, however it arrived."""

    text: str
    user_id: str
    channel: str = ""
    session_id: str = ""
    metadata: dict[str, Any] | None = None


class Channel:
    """Shared behaviour for every channel."""

    name = "base"

    def __init__(
        self,
        agent: Agent,
        store: SessionStore,
        settings: Settings,
        approvals: ApprovalBroker | None = None,
    ) -> None:
        self.agent = agent
        self.store = store
        self.settings = settings
        self.approvals = approvals or ApprovalBroker("auto")
        self._session_id = ""
        self._user_text = ""
        # The channel owns the approval policy: it knows how to ask a human.
        self.agent.confirm_fn = self.confirm_fn

    # -- helpers ---------------------------------------------------------
    def session_for(self, user_id: str) -> str:
        return self.store.session_id_for(self.name, user_id)

    def history_for(self, session_id: str) -> list[dict[str, Any]]:
        return self.store.load_history(session_id, limit=self.settings.max_session_turns)

    # -- approval --------------------------------------------------------
    def prompt_operator(self, tool_name: str, arguments: dict[str, Any]) -> bool:
        """Override in channels that can ask a human directly."""
        return False

    def confirm_fn(self, tool: Tool, arguments: dict[str, Any], user_text: str) -> bool:
        decision = self.approvals.decide(
            tool.name,
            arguments,
            prompt=self.prompt_operator,
            user_text=user_text,
        )
        if not decision.approved and decision.request_id:
            pending = self.approvals.get(decision.request_id)
            if pending is not None:
                pending.extra["request_text"] = user_text
                pending.extra["session_id"] = self._session_id
        return decision.approved

    # -- main entry point -------------------------------------------------
    def dispatch(self, inbound: Inbound) -> str:
        """Run one turn and persist it. Returns the agent's reply text."""
        session_id = inbound.session_id or self.session_for(inbound.user_id)
        self._session_id = session_id
        self._user_text = inbound.text
        history = self.history_for(session_id)
        result = self.agent.run(inbound.text, history)
        self.store.append_turn(session_id, inbound.text, result)
        return result.output

    def replay(self, session_id: str, text: str) -> str:
        """Re-run a turn in a session (used after an out-of-band approval)."""
        self._session_id = session_id
        self._user_text = text
        history = self.history_for(session_id)
        result = self.agent.run(text, history)
        self.store.append_turn(session_id, text, result)
        return result.output
