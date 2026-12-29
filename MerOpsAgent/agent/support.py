"""Support notifications.

When something breaks - a model whose token plan expired, a prompt the
provider refuses to process, a bug in the agent - the operator should hear
about it by email instead of watching a log file.

Two rules shape this module:

1. **Reporting a failure must never cause a failure.** Nothing here raises.
   The worst case is a line on stderr and a report that did not go out.
2. **The report must not become the outage.** The same error is not mailed
   twice inside the rate-limit window, one broken sender does not stop the
   others from being tried, and the report is sent with the same code path
   as any other mail - never through the agent's own tools.

The report itself is deliberately small: a subject that says what it is
(``Issue <company>``) and a body whose first line is the error in one line.
Everything after that is context an operator can read if they want to.
"""

from __future__ import annotations

import email.utils
import os
import smtplib
import sys
import threading
import time
import traceback
from datetime import datetime, timezone
from email.message import EmailMessage
from email.utils import make_msgid
from typing import Any, Callable, Sequence

from .config import SETTINGS, Settings
from .emailutil import sanitize_address, sanitize_subject

# Categories, so the operator can tell a broken model from a broken agent.
MODEL_ERROR = "model_error"
AGENT_ERROR = "agent_error"
CHANNEL_ERROR = "channel_error"
CLI_ERROR = "cli_error"
# A tool failed for a reason on our side (refused, unreachable, unlinked).
TOOL_ERROR = "tool_error"
# A reply was withheld because it described internal machinery.
REPLY_BLOCKED = "reply_blocked"

MAX_BRIEF_CHARS = 300
MAX_DETAIL_CHARS = 2000
MIN_SENTENCE_CHARS = 30
# How many exceptions and error signatures are remembered for de-duplication.
MAX_REMEMBERED_EXCEPTIONS = 256


def _collapse(text: str) -> str:
    """The whole message on one line."""
    return " ".join(str(text or "").split())


def _brief(text: str) -> str:
    """One line, no newlines, not too long: the error as an operator reads it.

    An error message usually opens with the part that matters and then
    explains itself, so the first sentence is kept and the rest is left to
    the full message further down the report.
    """
    collapsed = _collapse(text)
    cut = collapsed.find(". ")
    if MIN_SENTENCE_CHARS <= cut < 200:
        collapsed = collapsed[: cut + 1]
    if len(collapsed) > MAX_BRIEF_CHARS:
        collapsed = collapsed[: MAX_BRIEF_CHARS - 3].rstrip() + "..."
    return collapsed


def _source_of(exc: BaseException | None) -> str:
    """Where the exception was raised, as ``file.py:line``."""
    if exc is None or exc.__traceback__ is None:
        return ""
    frames = traceback.extract_tb(exc.__traceback__)
    if not frames:
        return ""
    last = frames[-1]
    return f"{os.path.basename(last.filename)}:{last.lineno}"


class SupportSender:
    """Something that can deliver a report."""

    name = "sender"

    def send(self, to: str, subject: str, body: str) -> dict[str, Any]:
        raise NotImplementedError


class SmtpSupportSender(SupportSender):
    """Deliver over the SMTP account the email channel already uses."""

    name = "smtp"

    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    @property
    def configured(self) -> bool:
        s = self.settings
        return bool(s.email_smtp_host and (s.email_from or s.email_smtp_user))

    def send(self, to: str, subject: str, body: str) -> dict[str, Any]:
        s = self.settings
        sender = sanitize_address(s.email_from or s.email_smtp_user)
        message = EmailMessage()
        message["From"] = sender
        message["To"] = sanitize_address(to)
        message["Subject"] = sanitize_subject(subject)
        message.set_content(body)
        message["Message-ID"] = make_msgid(
            domain=email.utils.parseaddr(sender)[1] or None
        )
        message["Date"] = email.utils.formatdate(localtime=True)

        with smtplib.SMTP(s.email_smtp_host, s.email_smtp_port, timeout=30) as server:
            if s.email_smtp_starttls:
                server.starttls()
            if s.email_smtp_user:
                server.login(s.email_smtp_user, s.email_smtp_password)
            server.send_message(message)
        return {"to": message["To"], "subject": message["Subject"], "backend": "smtp"}


class MailClientSupportSender(SupportSender):
    """Deliver through the agent's own mailbox (Gmail API or the local stub)."""

    name = "mail"

    def __init__(self, mail: Any) -> None:
        self.mail = mail

    def send(self, to: str, subject: str, body: str) -> dict[str, Any]:
        result = self.mail.send_message(to, subject, body)
        return {
            "to": to,
            "subject": subject,
            "backend": result.get("backend", getattr(self.mail, "backend", "mail")),
        }


class SupportNotifier:
    """Mails a short issue report to the support address.

    The notifier is safe to call from anywhere, including from inside an
    exception handler: it never raises and it never sends twice for the
    same exception object.
    """

    def __init__(
        self,
        settings: Settings,
        senders: Sequence[SupportSender] | None = None,
        *,
        agent_name: str = "",
        model: str = "",
        rate_limit_seconds: int | None = None,
        clock: Callable[[], float] | None = None,
    ) -> None:
        self.settings = settings
        self.address = sanitize_address(settings.support_email)
        self.company = (settings.company_name or "").strip() or "MerOps"
        self.agent_name = agent_name or settings.agent_name
        self.model = model or settings.llm_model
        self.rate_limit_seconds = (
            settings.support_rate_limit_seconds
            if rate_limit_seconds is None
            else rate_limit_seconds
        )
        self.senders: list[SupportSender] = list(senders or [])
        self._clock = clock or time.monotonic
        self._lock = threading.Lock()
        self._last_sent: dict[str, float] = {}
        # Keeps reported exceptions alive so their id() is never reused.
        self._reported: dict[int, BaseException] = {}
        self.sent_count = 0
        self.last_error = ""

    # -- state -----------------------------------------------------------
    @property
    def enabled(self) -> bool:
        """True when there is somewhere to send a report."""
        return bool(self.address) and bool(self.senders)

    @property
    def subject(self) -> str:
        """``Issue <company name>`` - what the operator sees in their inbox."""
        return f"Issue {self.company}"

    def reset(self) -> None:
        """Forget what was already reported (used by tests)."""
        with self._lock:
            self._last_sent.clear()
            self._reported.clear()

    # -- reporting -------------------------------------------------------
    def notify(
        self,
        error: str | BaseException,
        *,
        category: str = AGENT_ERROR,
        channel: str = "",
        detail: str = "",
        where: str = "",
    ) -> bool:
        """Report a problem.

        Returns True when the operator has been told about it - by this
        call, or by an earlier one. An exception is reported at most once,
        even when it passes through several layers, and the same error is
        not mailed again inside the rate-limit window.
        """
        if not self.enabled:
            return False

        exc = error if isinstance(error, BaseException) else None
        text = f"{type(exc).__name__}: {exc}" if exc is not None else str(error)
        brief = _brief(text)
        if not brief:
            return False

        if exc is not None and not self._first_time(exc):
            # Already reported further up the stack: the operator knows.
            return True

        signature = f"{category}|{brief}"
        if not self._allowed(signature):
            # The same problem was already mailed inside the window.
            return True

        subject = self.subject
        body = self._body(
            brief,
            full=_collapse(text),
            category=category,
            channel=channel,
            detail=detail,
            exc=exc,
            where=where,
        )

        for sender in self.senders:
            try:
                sender.send(self.address, subject, body)
            except Exception as exc:  # noqa: BLE001 - one broken sender, not all
                self.last_error = f"{sender.name}: {exc}"
                print(
                    f"[support] {sender.name} could not deliver the report: {exc}",
                    file=sys.stderr,
                )
                continue
            with self._lock:
                self.sent_count += 1
                self._last_sent[signature] = self._clock()
            print(
                f"[support] reported {category} to {self.address} via {sender.name}",
                file=sys.stderr,
            )
            return True

        # Nothing worked. Forget the window so the next occurrence tries again.
        with self._lock:
            self._last_sent.pop(signature, None)
        return False

    # -- internals -------------------------------------------------------
    def _first_time(self, exc: BaseException) -> bool:
        """True the first time this exact exception object is reported."""
        key = id(exc)
        with self._lock:
            if key in self._reported:
                return False
            self._reported[key] = exc
            # A long-running channel would otherwise hold every exception it
            # ever saw. The oldest ones are forgotten.
            while len(self._reported) > MAX_REMEMBERED_EXCEPTIONS:
                self._reported.pop(next(iter(self._reported)))
            return True

    def _allowed(self, signature: str) -> bool:
        """True unless the same error was already mailed inside the window."""
        if self.rate_limit_seconds <= 0:
            return True
        now = self._clock()
        with self._lock:
            last = self._last_sent.get(signature)
            if last is not None and (now - last) < self.rate_limit_seconds:
                return False
            while len(self._last_sent) > MAX_REMEMBERED_EXCEPTIONS:
                self._last_sent.pop(next(iter(self._last_sent)))
        return True

    def _body(
        self,
        brief: str,
        *,
        full: str = "",
        category: str,
        channel: str,
        detail: str,
        exc: BaseException | None,
        where: str,
    ) -> str:
        lines = [f"Error: {brief}", ""]
        lines.append(f"Category : {category}")
        lines.append(f"Agent    : {self.agent_name}")
        lines.append(f"Model    : {self.model}")
        lines.append(f"When     : {datetime.now(timezone.utc).isoformat()}")
        if channel:
            lines.append(f"Channel  : {channel}")
        source = where or _source_of(exc)
        if source:
            lines.append(f"Source   : {source}")
        if full and full != brief:
            lines.append(f"Message  : {full[:MAX_DETAIL_CHARS]}")
        if detail:
            lines.append(f"Detail   : {_brief(detail)}")
        if exc is not None:
            text = "".join(
                traceback.format_exception(type(exc), exc, exc.__traceback__)
            ).strip()
            if text:
                lines.append("")
                lines.append("Traceback:")
                lines.append(text[-MAX_DETAIL_CHARS:])
        return "\n".join(lines)


def build_support_notifier(
    settings: Settings | None = None,
    clients: Any = None,
    *,
    agent_name: str = "",
    model: str = "",
) -> SupportNotifier:
    """Build a notifier wired to the configured senders.

    SMTP comes first when it is set up, because it is the account the
    deployment already trusts. The mailbox client is the fallback: it is a
    real Gmail API when Google is linked, and a local file otherwise, so a
    report is never lost entirely.
    """
    settings = settings or SETTINGS
    senders: list[SupportSender] = []

    smtp = SmtpSupportSender(settings)
    if smtp.configured:
        senders.append(smtp)

    if clients is None:
        try:
            from .clients import build_clients

            clients = build_clients(settings)
        except Exception:  # noqa: BLE001 - no fallback mailbox, but no crash
            clients = None
    if clients is not None:
        senders.append(MailClientSupportSender(clients.mail))

    return SupportNotifier(settings, senders, agent_name=agent_name, model=model)
