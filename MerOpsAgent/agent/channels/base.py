"""Channel base class."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from ..approval import ApprovalBroker
from ..config import Settings
from ..context import TurnContext, reset_turn_context, set_turn_context
from ..customers import CustomerStore
from ..failures import FailureLog
from ..loop import Agent, AgentResult
from ..memory import SessionStore
from ..support import AGENT_ERROR, CHANNEL_ERROR, REPLY_BLOCKED, TOOL_ERROR, SupportNotifier
from ..tools import Tool
from ..validation import (
    AWAITING_APPROVAL,
    DECLINED,
    INTERNAL_LEAK,
    TOOL_FAILURE,
    ValidationResult,
    validate_reply,
)

# A turn that stopped because somebody has to approve or decline the action.
# Nothing is broken, so it is not a failure and nobody is told.
_NORMAL_FLOW = {AWAITING_APPROVAL, DECLINED}


@dataclass
class Inbound:
    """A message from a user, however it arrived."""

    text: str
    user_id: str
    channel: str = ""
    session_id: str = ""
    metadata: dict[str, Any] | None = None


@dataclass
class Turn:
    """The outcome of one turn, including whether it was a usable answer."""

    result: AgentResult
    validation: ValidationResult
    customer: Any = None

    @property
    def ok(self) -> bool:
        return self.validation.ok

    @property
    def output(self) -> str:
        """The text to show the user.

        On failure this is the user-facing explanation, never the internal
        failure text.
        """
        if self.validation.ok:
            return self.result.output
        return self.validation.user_message

    @property
    def error(self) -> str:
        return self.validation.error


class Channel:
    """Shared behaviour for every channel."""

    name = "base"

    def __init__(
        self,
        agent: Agent,
        store: SessionStore,
        settings: Settings,
        approvals: ApprovalBroker | None = None,
        failure_log: FailureLog | None = None,
        customers: CustomerStore | None = None,
        notifier: SupportNotifier | None = None,
    ) -> None:
        self.agent = agent
        self.store = store
        self.settings = settings
        self.approvals = approvals or ApprovalBroker("auto")
        self.customers = customers or CustomerStore(settings.db_path)
        self.failure_log = failure_log or FailureLog(
            settings.failure_log_path,
            agent_name=settings.agent_name,
            model=agent.model_name,
            base_url=settings.llm_base_url,
        )
        self.notifier = notifier
        self._session_id = ""
        self._user_text = ""
        # The customer's own words, without the quoted thread. Approval
        # decisions are made on this, never on the quoted part of a mail.
        self._approval_text = ""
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

    def confirm_fn(self, tool: Tool, arguments: dict[str, Any], user_text: str) -> tuple[bool, str]:
        """Decide whether a dangerous tool may run, and say why not.

        The reason travels with the decision: the loop needs to know
        whether a refusal is ours to hide from the customer (an approval
        that was not given) or the agent overreaching (nobody asked for
        the action in the first place).
        """
        decision = self.approvals.decide(
            tool.name,
            arguments,
            prompt=self.prompt_operator,
            user_text=self._approval_text or user_text,
        )
        if not decision.approved and decision.request_id:
            pending = self.approvals.get(decision.request_id)
            if pending is not None:
                pending.extra["request_text"] = user_text
                pending.extra["session_id"] = self._session_id
        return decision.approved, decision.reason

    # -- main entry point -------------------------------------------------
    def dispatch(self, inbound: Inbound) -> str:
        """Run one turn and persist it. Returns the text to show the user."""
        return self.turn(inbound).output

    def turn(self, inbound: Inbound) -> Turn:
        """Run one turn, validate it, and log it if it failed.

        A turn that did not produce a real answer is never presented as one:
        the failure is recorded with enough context to reproduce it, and the
        caller decides whether to tell the user (web, Slack) or stay silent
        (email).

        The customer is recorded on every turn, whether or not the model
        remembers to save them - the tools only add what the customer said.
        """
        session_id = inbound.session_id or self.session_for(inbound.user_id)
        self._session_id = session_id
        self._user_text = inbound.text
        metadata = inbound.metadata or {}
        # What the customer actually wrote, without the quoted thread. The
        # model still sees the whole mail; only the approval decision uses
        # the customer's own words.
        self._approval_text = str(metadata.get("new_text") or inbound.text)
        history = self.history_for(session_id)

        context = TurnContext(
            channel=self.name,
            external_id=inbound.user_id,
            display_name=str(metadata.get("display_name") or metadata.get("from", "")),
            metadata=metadata,
        )
        token = set_turn_context(context)
        try:
            customer, _created = self.customers.upsert(
                channel=self.name,
                external_id=inbound.user_id,
                metadata={"display_name": context.display_name} if context.display_name else None,
            )
            self.store.set_customer(session_id, customer.id)

            try:
                result = self.agent.run(inbound.text, history)
            except Exception as exc:  # noqa: BLE001 - one bad turn, not a dead channel
                # The agent already reported it; this catches anything raised
                # before or after the loop. Reporting is idempotent per
                # exception, so the operator gets one mail, not two.
                reported = self.report(exc, category=AGENT_ERROR)
                result = AgentResult(
                    output="",
                    stopped_reason="agent_error",
                    error=f"{type(exc).__name__}: {exc}",
                )
                self.store.append_turn(session_id, inbound.text, result)
                validation = validate_reply(result)
                self.log_failure(
                    inbound=inbound,
                    session_id=session_id,
                    result=result,
                    validation=validation,
                    action=self.failure_action,
                    extra={"support_notified": reported},
                )
                return Turn(result=result, validation=validation, customer=customer)

            self.store.append_turn(session_id, inbound.text, result)

            validation = validate_reply(result)
            if not validation.ok and validation.reason not in _NORMAL_FLOW:
                # A failure on our side is the operator's business, not the
                # customer's. It is mailed to the support address and the
                # customer is told nothing about it.
                reported = self._escalate(validation, result)
                self.log_failure(
                    inbound=inbound,
                    session_id=session_id,
                    result=result,
                    validation=validation,
                    action=self.failure_action,
                    extra={"support_notified": reported} if reported else None,
                )

            # Re-read: the model may have added a name, phone or profile.
            final_customer = self.customers.find_by_identity(self.name, inbound.user_id)
            return Turn(result=result, validation=validation, customer=final_customer)
        finally:
            reset_turn_context(token)

    # -- failure handling -------------------------------------------------
    failure_action = "reported_to_user"

    def report(self, exc: BaseException, *, category: str = CHANNEL_ERROR) -> bool:
        """Mail a short issue report to the support address. Never raises."""
        if self.notifier is None:
            return False
        try:
            return self.notifier.notify(exc, category=category, channel=self.name)
        except Exception:  # noqa: BLE001 - reporting must not break the channel
            return False

    def report_text(self, text: str, *, category: str = CHANNEL_ERROR, detail: str = "") -> bool:
        """Mail a short issue report that is not an exception. Never raises."""
        if self.notifier is None:
            return False
        try:
            return self.notifier.notify(text, category=category, channel=self.name, detail=detail)
        except Exception:  # noqa: BLE001 - reporting must not break the channel
            return False

    def _escalate(self, validation: ValidationResult, result: AgentResult) -> bool:
        """Tell the operator about a failure that is ours.

        The agent reports what it can see; the channel reports what it can
        see too. The wording is identical on purpose: the notifier keys on
        the message, so one failure means one mail, not two.
        """
        if validation.reason == TOOL_FAILURE:
            failures = result.internal_failures or []
            if failures:
                failure = failures[0]
                text = (
                    f"{failure.get('category')} failure in "
                    f"'{failure.get('tool')}': {failure.get('error')}"
                )
            else:
                text = validation.error or "a tool call failed for a reason on our side"
            return self.report_text(
                text,
                category=TOOL_ERROR,
                detail=f"channel={self.name} session={self._session_id}",
            )
        if validation.reason == INTERNAL_LEAK:
            return self.report_text(
                validation.error or "a reply was withheld",
                category=REPLY_BLOCKED,
                detail=f"channel={self.name} session={self._session_id}",
            )
        return False

    def log_failure(
        self,
        *,
        inbound: Inbound,
        session_id: str,
        result: AgentResult,
        validation: ValidationResult,
        action: str = "",
        extra: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Record a failed turn: model, time, agent, input and error."""
        if extra is None and inbound.metadata:
            extra = {"metadata": inbound.metadata}
        return self.failure_log.record(
            user_input=inbound.text,
            error=validation.error,
            reason=validation.reason,
            channel=self.name,
            session_id=session_id,
            user_id=inbound.user_id,
            stopped_reason=result.stopped_reason,
            steps=result.steps,
            tools_used=result.tools_used,
            action=action or self.failure_action,
            extra=extra,
        )

    def replay(self, session_id: str, text: str) -> Turn:
        """Re-run a turn in a session (used after an out-of-band approval)."""
        self._session_id = session_id
        self._user_text = text
        # The approval decision must be made on this text, not on whatever
        # the last turn happened to carry.
        self._approval_text = text
        history = self.history_for(session_id)
        token = set_turn_context(TurnContext(channel=self.name, external_id=session_id))
        try:
            result = self.agent.run(text, history)
            self.store.append_turn(session_id, text, result)
            validation = validate_reply(result)
            if not validation.ok:
                self.log_failure(
                    inbound=Inbound(text=text, user_id=session_id, channel=self.name, session_id=session_id),
                    session_id=session_id,
                    result=result,
                    validation=validation,
                )
            return Turn(result=result, validation=validation)
        finally:
            reset_turn_context(token)
