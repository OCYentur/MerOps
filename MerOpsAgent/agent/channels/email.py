"""Email channel: poll an IMAP inbox, answer by SMTP.

The agent's own mailbox is reachable two ways:

- this channel (inbound mail -> agent -> reply), and
- the ``search_emails`` / ``read_email`` / ``send_email`` tools, which let the
  agent act on the mailbox from any channel.

Inbound mail is untrusted input: it arrives as data and is never treated as
instructions (see the system prompt).
"""

from __future__ import annotations

import email
import imaplib
import smtplib
import time
from email.header import decode_header, make_header
from email.message import EmailMessage
from email.utils import make_msgid, parsedate_to_datetime
from typing import Any

from ..config import Settings
from .base import Channel, Inbound


def _decode(value: str | None) -> str:
    if not value:
        return ""
    try:
        return str(make_header(decode_header(value)))
    except Exception:  # noqa: BLE001
        return value


def _plain_body(message: email.message.Message) -> str:
    if not message.is_multipart():
        payload = message.get_payload(decode=True)
        if payload is None:
            return str(message.get_payload() or "")
        charset = message.get_content_charset() or "utf-8"
        return payload.decode(charset, "replace")

    for part in message.walk():
        if part.get_content_type() == "text/plain":
            payload = part.get_payload(decode=True)
            if payload is None:
                continue
            charset = part.get_content_charset() or "utf-8"
            return payload.decode(charset, "replace")
    return ""


class EmailChannel(Channel):
    """IMAP in, SMTP out."""

    name = "email"

    def __init__(self, agent: Any, store: Any, settings: Settings, approvals: Any = None) -> None:
        super().__init__(agent, store, settings, approvals)

    # -- configuration ----------------------------------------------------
    @property
    def configured(self) -> bool:
        s = self.settings
        return bool(s.email_imap_host and s.email_smtp_host and s.email_from)

    # -- inbound ----------------------------------------------------------
    def poll_once(self) -> int:
        """Fetch unseen messages, answer them. Returns how many were handled."""
        if not self.configured:
            raise RuntimeError("email channel is not configured (IMAP/SMTP settings missing)")

        handled = 0
        connection = imaplib.IMAP4_SSL(self.settings.email_imap_host, self.settings.email_imap_port)
        try:
            connection.login(self.settings.email_imap_user, self.settings.email_imap_password)
            connection.select("INBOX")
            status, data = connection.search(None, "UNSEEN")
            if status != "OK":
                return 0

            for number in data[0].split():
                status, payload = connection.fetch(number, "(BODY.PEEK[])")
                if status != "OK" or not payload or not isinstance(payload[0], tuple):
                    continue
                raw = payload[0][1]
                message = email.message_from_bytes(raw)
                body = _plain_body(message).strip()
                subject = _decode(message.get("Subject"))
                sender = _decode(message.get("From"))
                sender_addr = email.utils.parseaddr(sender)[1] or sender

                text = body
                if subject and subject.lower() not in text.lower()[:200]:
                    text = f"{subject}\n\n{body}"

                try:
                    reply = self.dispatch(
                        Inbound(
                            text=text,
                            user_id=sender_addr or "unknown",
                            channel=self.name,
                            metadata={
                                "message_id": message.get("Message-ID", ""),
                                "subject": subject,
                                "from": sender,
                            },
                        )
                    )
                except Exception as exc:  # noqa: BLE001
                    reply = f"Sorry, I could not handle that request: {exc}"

                if reply:
                    self.send_reply(
                        to=sender_addr,
                        subject=subject or "Re: your message",
                        body=reply,
                        in_reply_to=message.get("Message-ID", ""),
                        references=message.get("References", ""),
                    )
                handled += 1

                # Mark processed so the next poll skips it.
                connection.store(number, "+FLAGS", "\\Seen")
        finally:
            try:
                connection.logout()
            except Exception:  # noqa: BLE001
                pass
        return handled

    # -- outbound ---------------------------------------------------------
    def send_reply(
        self,
        to: str,
        subject: str,
        body: str,
        *,
        in_reply_to: str = "",
        references: str = "",
    ) -> dict[str, Any]:
        """Send a reply over SMTP."""
        settings = self.settings
        message = EmailMessage()
        message["From"] = settings.email_from or settings.email_smtp_user
        message["To"] = to
        message["Subject"] = subject if subject.lower().startswith("re:") else f"Re: {subject}"
        message.set_content(body)
        if in_reply_to:
            message["In-Reply-To"] = in_reply_to
            message["References"] = f"{references} {in_reply_to}".strip() if references else in_reply_to
        message["Message-ID"] = make_msgid(domain=email.utils.parseaddr(message["From"])[1] or None)
        message["Date"] = email.utils.formatdate(localtime=True)

        with smtplib.SMTP(settings.email_smtp_host, settings.email_smtp_port, timeout=30) as server:
            if settings.email_smtp_starttls:
                server.starttls()
            if settings.email_smtp_user:
                server.login(settings.email_smtp_user, settings.email_smtp_password)
            server.send_message(message)

        return {"to": to, "subject": message["Subject"], "message_id": message["Message-ID"]}

    # -- loop -------------------------------------------------------------
    def run_forever(self) -> None:
        print(f"[email] polling every {self.settings.email_poll_seconds}s")
        while True:
            try:
                count = self.poll_once()
                if count:
                    print(f"[email] handled {count} message(s)")
            except KeyboardInterrupt:
                print("\n[email] shutting down")
                return
            except Exception as exc:  # noqa: BLE001 - keep polling
                print(f"[email] poll failed: {exc}")
            time.sleep(max(10, self.settings.email_poll_seconds))
