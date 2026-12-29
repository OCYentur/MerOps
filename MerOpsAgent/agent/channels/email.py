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
from ..customers import split_display_name
from ..emailutil import sanitize_address, sanitize_header, sanitize_subject, unfold
from ..support import CHANNEL_ERROR
from .base import Channel, Inbound


def _decode(value: str | None) -> str:
    """Decode an RFC 2047 header and unfold it.

    Long headers are folded across lines; the folding has to go before the
    value is used as a header or shown to the model.
    """
    if not value:
        return ""
    try:
        decoded = str(make_header(decode_header(value)))
    except Exception:  # noqa: BLE001
        decoded = value
    return unfold(decoded)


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


# Senders that cannot receive a reply.
NO_REPLY_SENDERS = (
    "noreply",
    "no-reply",
    "no_reply",
    "donotreply",
    "do-not-reply",
    "mailer-daemon",
    "postmaster",
    "bounces",
)


def _first_address(value: str) -> str:
    """The first address in a (possibly folded, possibly multi) From header.

    ``parseaddr`` does not split comma-separated lists, so use
    ``getaddresses`` and take the first one - a reply goes to the sender,
    not to everyone the header happens to mention.
    """
    if not value:
        return ""
    try:
        addresses = email.utils.getaddresses([value])
    except Exception:  # noqa: BLE001
        addresses = []
    for _, address in addresses:
        if address:
            return address
    return email.utils.parseaddr(value)[1] or value


def _no_reply_reason(sender: str, subject: str, body: str) -> str:
    """Return why this mail must not be answered, or an empty string.

    Only clear automated senders are skipped. A person who happens to be
    named "noreply" is far less likely than a mail robot, but this is still a
    judgement call - so it is logged, never silent.
    """
    address = (sender or "").lower()
    if not address:
        return ""
    local = address.split("@")[0]
    for marker in NO_REPLY_SENDERS:
        if marker in local:
            return f"'{sender}' is an automated sender and cannot receive a reply"
    return ""


def _display_name(from_header: str) -> str:
    """The name part of a From header.

    ``"Ada Lovelace <ada@example.com>"`` -> ``"Ada Lovelace"``.
    """
    try:
        name = email.utils.parseaddr(from_header or "")[0]
    except Exception:  # noqa: BLE001 - a broken header is not a name
        name = ""
    return " ".join(name.split())


# Lines that start the quoted part of a reply.
_QUOTE_SEPARATORS = (
    "-----original message-----",
    "________________________________",
)


def _new_text(body: str) -> str:
    """The part of the mail the customer wrote, without the quoted thread.

    A reply carries the previous exchange below a separator. That quoted
    part contains the agent's own words - including, sometimes, "yes, book
    it" - so it must never be used to decide whether a dangerous action
    was requested. Only the lines above the quote are the customer's.
    """
    text = body or ""
    lines = text.splitlines()
    kept: list[str] = []

    for index, line in enumerate(lines):
        stripped = line.strip()
        if stripped.startswith(">"):
            continue
        lowered = stripped.lower()
        if any(lowered.startswith(marker) for marker in _QUOTE_SEPARATORS):
            break
        if lowered.startswith("on ") and lowered.endswith(" wrote:"):
            break
        if lowered.startswith("from:"):
            # Outlook starts its quote with a From:/Sent:/To: block. Look
            # ahead so a line that merely starts with "From:" is not cut.
            following = [
                (lines[offset] or "").strip().lower()
                for offset in range(index + 1, min(index + 4, len(lines)))
            ]
            if any(item.startswith(("sent:", "to:", "subject:")) for item in following):
                break
        kept.append(line)

    new_text = "\n".join(kept).strip()
    # Never throw the whole message away: an unusual quoting style must not
    # make the customer's request invisible.
    return new_text or text.strip()


class EmailChannel(Channel):
    """IMAP in, SMTP out."""

    name = "email"
    # A failed turn is logged, never emailed.
    failure_action = "email_not_sent"

    def __init__(
        self,
        agent: Any,
        store: Any,
        settings: Settings,
        approvals: Any = None,
        failure_log: Any = None,
        customers: Any = None,
        notifier: Any = None,
    ) -> None:
        super().__init__(agent, store, settings, approvals, failure_log, customers, notifier)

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
                # One poisonous message must never stop the poll: every other
                # unseen mail still deserves an answer, and the bad one is
                # recorded instead of retried forever.
                try:
                    handled += self._handle_message(connection, number)
                except Exception as exc:  # noqa: BLE001
                    print(f"[email] could not process message {number}: {exc}")
                    reported = self.report(exc, category=CHANNEL_ERROR)
                    self.failure_log.record(
                        user_input=f"<message {number.decode()}>",
                        error=f"{type(exc).__name__}: {exc}",
                        reason="processing_error",
                        channel=self.name,
                        session_id="",
                        user_id="",
                        action="email_not_sent",
                        extra={"support_notified": reported},
                    )
                    self._mark_seen(connection, number)
                    # It was processed (and will not be retried), so it counts.
                    handled += 1
        finally:
            try:
                connection.logout()
            except Exception:  # noqa: BLE001
                pass
        return handled

    # -- one message -------------------------------------------------------
    def _handle_message(self, connection: imaplib.IMAP4_SSL, number: bytes) -> int:
        """Process a single message. Returns 1 if it was handled."""
        status, payload = connection.fetch(number, "(BODY.PEEK[])")
        if status != "OK" or not payload or not isinstance(payload[0], tuple):
            return 0

        raw = payload[0][1]
        message = email.message_from_bytes(raw)
        body = _plain_body(message).strip()
        subject = _decode(message.get("Subject"))
        sender = _decode(message.get("From"))
        sender_addr = _first_address(sender)
        message_id = sanitize_header(message.get("Message-ID", ""))
        references = sanitize_header(message.get("References", ""))

        text = body
        if subject and subject.lower() not in text.lower()[:200]:
            text = f"{subject}\n\n{body}"

        # What the customer wrote in this mail, without the quoted thread.
        # The model sees the whole mail; the approval decision uses this.
        new_text = _new_text(body)

        # Automated senders cannot receive a reply. Answering a no-reply
        # address is noise, so do not even try.
        skip_reason = _no_reply_reason(sender_addr, subject, body)
        if not skip_reason:
            skip_reason = self._self_report_reason(sender_addr)
        if skip_reason:
            self.failure_log.record(
                user_input=text,
                error=skip_reason,
                reason="no_reply_required",
                channel=self.name,
                session_id=self.session_for(sender_addr or "unknown"),
                user_id=sender_addr or "unknown",
                action="email_not_sent_no_reply_address",
            )
            print(f"[email] skipped {sender_addr}: {skip_reason}")
            self._mark_seen(connection, number)
            return 1

        # The customer stated their name in the From header. That is as much a
        # statement as anything in the body, so it goes on the record even
        # when the model forgets to call save_customer. The model still wins:
        # save_customer overwrites a known name with what the body said.
        self._capture_display_name(sender_addr, sender)

        try:
            turn = self.turn(
                Inbound(
                    text=text,
                    user_id=sender_addr or "unknown",
                    channel=self.name,
                    metadata={
                        "message_id": message_id,
                        "subject": subject,
                        "from": sender,
                        "display_name": _display_name(sender),
                        "new_text": new_text,
                    },
                )
            )
        except Exception as exc:  # noqa: BLE001
            self.failure_log.record(
                user_input=text,
                error=f"{type(exc).__name__}: {exc}",
                reason="channel_error",
                channel=self.name,
                session_id=self.session_for(sender_addr or "unknown"),
                user_id=sender_addr or "unknown",
                action="email_not_sent",
            )
            self._mark_seen(connection, number)
            return 1

        if not turn.ok:
            # The model did not produce an answer. Do not reply with the
            # failure text - the failure is in the log instead.
            print(f"[email] not replying to {sender_addr}: {turn.error}")
            self._mark_seen(connection, number)
            return 1

        if turn.output:
            self.send_reply(
                to=sender_addr,
                subject=subject or "Re: your message",
                body=turn.output,
                in_reply_to=message_id,
                references=references,
            )

        self._mark_seen(connection, number)
        return 1

    @staticmethod
    def _mark_seen(connection: imaplib.IMAP4_SSL, number: bytes) -> None:
        """Mark processed so the next poll skips it. Never raises."""
        try:
            connection.store(number, "+FLAGS", "\\Seen")
        except Exception:  # noqa: BLE001
            pass

    def _self_report_reason(self, sender: str) -> str:
        """Why a message from the support address must not be answered.

        The support address is where the agent reports its own failures. If
        it is also the mailbox being polled, answering the report would
        make the agent talk to itself - so those messages are left alone.
        """
        support = (self.settings.support_email or "").strip().lower()
        if not support or not sender:
            return ""
        if sender.strip().lower() == support:
            return f"'{sender}' is the support address; issue reports are not answered"
        return ""

    def _capture_display_name(self, sender_addr: str, sender: str) -> None:
        """Record the name the customer sends their mail under.

        A mail client puts the sender's name in the From header; that is
        the customer stating who they are, exactly like the address in the
        same header. It is captured here so the record survives a model
        that forgets to call save_customer.
        """
        if not sender_addr:
            return
        first, last = split_display_name(_display_name(sender))
        if not (first or last):
            return
        try:
            self.customers.upsert(
                channel=self.name,
                external_id=sender_addr,
                first_name=first,
                last_name=last,
            )
        except Exception as exc:  # noqa: BLE001 - a name never costs a turn
            print(f"[email] could not record the name of {sender_addr}: {exc}")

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

        # Every header value is sanitised: a folded or model-supplied value
        # would otherwise raise "Header values may not contain linefeed or
        # carriage return characters".
        sender = sanitize_address(settings.email_from or settings.email_smtp_user)
        recipient = sanitize_address(to)
        clean_subject = sanitize_subject(subject)
        if clean_subject and not clean_subject.lower().startswith("re:"):
            clean_subject = f"Re: {clean_subject}"
        clean_in_reply_to = sanitize_header(in_reply_to)
        clean_references = sanitize_header(references)

        message["From"] = sender
        message["To"] = recipient
        message["Subject"] = clean_subject
        message.set_content(body)
        if clean_in_reply_to:
            message["In-Reply-To"] = clean_in_reply_to
            message["References"] = (
                f"{clean_references} {clean_in_reply_to}".strip()
                if clean_references
                else clean_in_reply_to
            )
        message["Message-ID"] = make_msgid(domain=email.utils.parseaddr(sender)[1] or None)
        message["Date"] = email.utils.formatdate(localtime=True)

        with smtplib.SMTP(settings.email_smtp_host, settings.email_smtp_port, timeout=30) as server:
            if settings.email_smtp_starttls:
                server.starttls()
            if settings.email_smtp_user:
                server.login(settings.email_smtp_user, settings.email_smtp_password)
            server.send_message(message)

        return {
            "to": recipient,
            "subject": clean_subject,
            "message_id": message["Message-ID"],
        }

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
                self.report(exc, category=CHANNEL_ERROR)
            time.sleep(max(10, self.settings.email_poll_seconds))
