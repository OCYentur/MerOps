"""The agent loop: think -> act -> observe, until the model stops asking for tools.

The control flow is intentionally explicit. If you cannot read the loop, you
cannot debug the loop.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

from .context import get_turn_context
from .llm import LLMError, LLMReply
from .prompts import build_system_prompt
from .support import AGENT_ERROR, MODEL_ERROR, REPLY_BLOCKED, TOOL_ERROR, SupportNotifier
from .toolfailures import (
    BUSINESS,
    DECLINED,
    INTERNAL,
    PENDING,
    REPAIRABLE,
    ToolFailure,
    classify,
)
from .tools import Tool, ToolCall, ToolEnvelope, ToolRegistry
from .validation import find_leak

Tracer = Callable[[str, dict[str, Any]], None]


@dataclass
class AgentConfig:
    """Budgets and gates. These are part of the contract, not a safety net."""

    max_steps: int = 12
    max_tool_output_chars: int = 4000
    max_history_messages: int = 40
    require_approval: bool = False


@dataclass
class AgentResult:
    """Everything a caller (channel, CLI, test) needs after one turn."""

    output: str
    steps: int = 0
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    history: list[dict[str, Any]] = field(default_factory=list)
    stopped_reason: str = "completed"
    error: str = ""
    usage: dict[str, Any] = field(default_factory=dict)
    # Failures that were our fault, not the customer's. When this list is
    # not empty the reply is withheld and support has been notified.
    internal_failures: list[dict[str, Any]] = field(default_factory=list)

    @property
    def tools_used(self) -> list[str]:
        return [c["name"] for c in self.tool_calls]

    @property
    def ok(self) -> bool:
        """True when the model finished the turn and produced an answer."""
        return self.stopped_reason == "completed" and bool(self.output.strip())


def _truncate(text: str, limit: int) -> str:
    """Keep the head and the tail, mark the middle as omitted.

    Head carries the shape of the result, tail carries the row the model
    actually needs. Everything in between is context we refuse to re-pay for.
    """
    if limit <= 0 or len(text) <= limit:
        return text
    marker = "\n...[truncated]...\n"
    keep = limit - len(marker)
    head = keep // 2
    tail = keep - head
    return text[:head] + marker + (text[-tail:] if tail else "")


def _stringify(value: Any) -> str:
    if isinstance(value, str):
        return value
    try:
        return json.dumps(value, ensure_ascii=False, default=str)
    except (TypeError, ValueError):
        return str(value)


def _as_message_dict(message: dict[str, Any]) -> dict[str, Any]:
    """Normalise a stored message into the wire format."""
    out: dict[str, Any] = {k: v for k, v in message.items() if k != "extra"}
    return out


class Agent:
    """A single-agent loop over a tool registry."""

    def __init__(
        self,
        llm: Any,
        registry: ToolRegistry,
        *,
        system_prompt: str | None = None,
        config: AgentConfig | None = None,
        confirm_fn: Callable[[Tool, dict[str, Any], str], Any] | None = None,
        tracer: Tracer | None = None,
        notifier: SupportNotifier | None = None,
    ) -> None:
        self.llm = llm
        self.registry = registry
        self.system_prompt = system_prompt or build_system_prompt()
        self.config = config or AgentConfig()
        self.confirm_fn = confirm_fn
        self.tracer = tracer
        self.notifier = notifier
        self._current_user_text = ""

    # -- tracing ---------------------------------------------------------
    def _trace(self, event: str, payload: dict[str, Any]) -> None:
        if self.tracer is None:
            return
        try:
            self.tracer(event, payload)
        except Exception:  # noqa: BLE001 - a broken tracer must not break the run
            pass

    # -- history ---------------------------------------------------------
    def _trim_history(self, history: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
        """Bound the transcript and keep it structurally valid.

        The transcript is the memory and every message is re-paid on every
        later turn, so it is a budget, not a bucket.

        Trimming can cut a turn in half: an assistant message with tool calls
        whose results were dropped, or a tool result whose request was
        dropped. The model API rejects both ("tool result's tool id not
        found"), so orphans are pruned on every path - not only when the
        limit is hit.
        """
        messages = [m for m in history if m.get("role") != "system"]
        limit = self.config.max_history_messages
        if len(messages) > limit:
            messages = messages[-limit:]
        return self._prune_orphans(messages)

    @staticmethod
    def _prune_orphans(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Drop tool results with no request and requests with no results."""
        answered = {
            m.get("tool_call_id")
            for m in messages
            if m.get("role") == "tool" and m.get("tool_call_id")
        }

        kept: list[dict[str, Any]] = []
        for message in messages:
            calls = message.get("tool_calls") or []
            if message.get("role") == "assistant" and calls:
                ids = {call.get("id") for call in calls if isinstance(call, dict)}
                if not ids or not ids.issubset(answered):
                    # The request lost its results (or never had any).
                    continue
            kept.append(message)

        requested = {
            call.get("id")
            for message in kept
            for call in (message.get("tool_calls") or [])
            if isinstance(call, dict)
        }
        return [
            message
            for message in kept
            if message.get("role") != "tool" or message.get("tool_call_id") in requested
        ]

    # -- approval --------------------------------------------------------
    def _approved(self, tool: Tool, args: dict[str, Any]) -> tuple[bool, str]:
        if not tool.dangerous:
            return True, ""
        if self.confirm_fn is not None:
            try:
                outcome = self.confirm_fn(tool, args, self._current_user_text)
            except Exception as exc:  # noqa: BLE001
                return False, f"approval handler failed: {exc}"
            # The handler may return a plain bool or a (approved, reason)
            # pair. The reason matters: it decides whether the refusal is
            # ours to hide (an approval) or the agent overreaching.
            if isinstance(outcome, tuple):
                approved = bool(outcome[0])
                reason = str(outcome[1]) if len(outcome) > 1 else ""
            else:
                approved = bool(outcome)
                reason = ""
            if approved:
                return True, ""
            return False, reason or "the user declined this action"
        if self.config.require_approval:
            return (
                False,
                f"'{tool.name}' requires human approval but no approval handler "
                "is configured for this channel. Ask an operator to approve it.",
            )
        return True, ""

    # -- main loop -------------------------------------------------------
    def run(self, user_input: str, history: Sequence[dict[str, Any]] | None = None) -> AgentResult:
        """Run one user turn to completion.

        A model that cannot be reached (an expired token plan, a prompt the
        provider refuses) and an unexpected crash are both reported to the
        support address. The report is sent from here rather than from the
        channel so that it happens even when the agent is driven directly.
        """
        self._current_user_text = user_input
        messages: list[dict[str, Any]] = [{"role": "system", "content": self.system_prompt}]
        messages.extend(_as_message_dict(m) for m in self._trim_history(history or []))
        messages.append({"role": "user", "content": user_input})

        result = AgentResult(output="")
        usage: dict[str, Any] = {}

        try:
            for step in range(1, self.config.max_steps + 1):
                result.steps = step
                self._trace("llm_request", {"step": step, "messages": len(messages)})

                try:
                    reply: LLMReply = self.llm.chat(messages, self.registry.schemas())
                except LLMError as exc:
                    result.output = ""
                    result.error = str(exc)
                    result.stopped_reason = "llm_error"
                    self._trace("llm_error", {"step": step, "error": str(exc)})
                    self._report(exc, category=MODEL_ERROR)
                    break

                usage = reply.usage or usage
                self._trace(
                    "llm_reply",
                    {
                        "step": step,
                        "output": reply.output,
                        "tool_calls": [c.name for c in reply.tool_calls],
                        "finish_reason": reply.finish_reason,
                    },
                )

                if not reply.tool_calls:
                    result.output = reply.output.strip()
                    result.stopped_reason = "completed"
                    if not result.output:
                        result.error = "the model returned an empty answer"
                    else:
                        # The model may describe our own machinery in a reply
                        # the customer would read. It never gets that far.
                        leak = find_leak(result.output)
                        if leak:
                            result.output = ""
                            result.stopped_reason = "blocked_reply"
                            result.error = (
                                f"the reply mentioned {leak!r} and was withheld"
                            )
                            # The same wording as the channel's report, so
                            # one failure means one mail.
                            self._report_text(
                                result.error,
                                category=REPLY_BLOCKED,
                                detail=self._where(),
                            )
                    messages.append({"role": "assistant", "content": reply.output})
                    break

                assistant_message: dict[str, Any] = {"role": "assistant", "content": reply.output or ""}
                assistant_message["tool_calls"] = [
                    {
                        "id": call.id,
                        "type": "function",
                        "function": {"name": call.name, "arguments": call.raw_arguments or "{}"},
                    }
                    for call in reply.tool_calls
                ]
                messages.append(assistant_message)

                blocked: ToolFailure | None = None
                for call in reply.tool_calls:
                    envelope = self._execute(call, step)
                    result.tool_calls.append(
                        {
                            "id": call.id,
                            "name": call.name,
                            "arguments": call.arguments,
                            "ok": envelope.ok,
                            "error": envelope.error,
                            "data": envelope.data if envelope.ok else None,
                        }
                    )
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": call.id,
                            "name": call.name,
                            "content": _stringify(envelope.to_observation()),
                        }
                    )

                    if envelope.ok:
                        continue

                    failure = classify(call.name, envelope.error)
                    if failure is None or failure.kind == REPAIRABLE or failure.kind == BUSINESS:
                        # Repairable or the customer's business: the model
                        # sees the error and carries on.
                        continue

                    # Ours, or waiting for a human. Either way the turn stops
                    # here: no further side effects and no reply.
                    blocked = failure
                    if failure.kind == INTERNAL:
                        result.internal_failures.append(failure.as_dict())
                    break

                if blocked is not None:
                    result.output = ""
                    result.error = blocked.describe()
                    if blocked.kind == PENDING:
                        # A human has to say yes. Nothing is broken, so
                        # nobody is told - the channel shows the request.
                        result.stopped_reason = "awaiting_approval"
                    elif blocked.kind == DECLINED:
                        # A human said no. A decision, not a fault.
                        result.stopped_reason = "declined"
                    else:
                        result.stopped_reason = "tool_error"
                        self._report_text(
                            f"{blocked.category} failure in '{blocked.tool}': {blocked.error}",
                            category=TOOL_ERROR,
                            detail=self._where(),
                        )
                    break
            else:
                result.stopped_reason = "max_steps"
                result.error = (
                    f"the assistant used its whole step budget of {self.config.max_steps} "
                    "without producing an answer"
                )
                result.output = ""
        except Exception as exc:  # noqa: BLE001 - report, then let it out
            result.error = f"{type(exc).__name__}: {exc}"
            result.stopped_reason = "agent_error"
            self._report(exc, category=AGENT_ERROR)
            result.usage = usage
            result.history = [m for m in messages if m.get("role") != "system"]
            raise

        result.usage = usage
        result.history = [m for m in messages if m.get("role") != "system"]
        self._trace("run_complete", {"steps": result.steps, "reason": result.stopped_reason})
        return result

    # -- support ----------------------------------------------------------
    def _report(self, exc: BaseException, *, category: str) -> bool:
        """Tell the operator something broke. Never raises."""
        if self.notifier is None:
            return False
        try:
            return self.notifier.notify(
                exc,
                category=category,
                channel=get_turn_context().channel,
            )
        except Exception:  # noqa: BLE001 - reporting must not break the run
            return False

    def _report_text(self, text: str, *, category: str, detail: str = "") -> bool:
        """Report a failure that is not an exception object. Never raises."""
        if self.notifier is None:
            return False
        try:
            return self.notifier.notify(
                text,
                category=category,
                channel=get_turn_context().channel,
                detail=detail,
            )
        except Exception:  # noqa: BLE001 - reporting must not break the run
            return False

    @staticmethod
    def _where() -> str:
        """Where the turn came from, for the support report."""
        context = get_turn_context()
        if not context.channel:
            return ""
        return f"channel={context.channel} customer={context.external_id}"

    # -- tool execution --------------------------------------------------
    def _execute(self, call: ToolCall, step: int) -> ToolEnvelope:
        tool = self.registry.get(call.name)
        if tool is None:
            envelope = self.registry.dispatch(call)
            self._trace(
                "tool_error",
                {"step": step, "tool": call.name, "error": envelope.error},
            )
            return envelope

        approved, reason = self._approved(tool, call.arguments)
        if not approved:
            envelope = ToolEnvelope(
                ok=False,
                error=reason,
                tool=call.name,
                call_id=call.id,
            )
            self._trace(
                "tool_declined",
                {"step": step, "tool": call.name, "arguments": call.arguments, "error": reason},
            )
            return envelope

        self._trace(
            "tool_call",
            {"step": step, "tool": call.name, "arguments": call.arguments},
        )
        envelope = self.registry.dispatch(call)
        self._trace(
            "tool_result",
            {
                "step": step,
                "tool": call.name,
                "ok": envelope.ok,
                "error": envelope.error,
                "result": _truncate(_stringify(envelope.data), self.config.max_tool_output_chars)
                if envelope.ok
                else None,
            },
        )
        return envelope

    # -- convenience -----------------------------------------------------
    @property
    def model_name(self) -> str:
        """The id of the model behind this agent (for logs and diagnostics)."""
        return getattr(self.llm, "model", None) or type(self.llm).__name__

    def answer(self, user_input: str, history: Sequence[dict[str, Any]] | None = None) -> str:
        return self.run(user_input, history).output
