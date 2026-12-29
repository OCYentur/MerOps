"""Gmail tools: search, read, send."""

from __future__ import annotations

from typing import Any

from ..clients import Clients, require_live_backend
from ..config import Settings
from ..tools import ToolRegistry


def register_gmail_tools(registry: ToolRegistry, clients: Clients, settings: Settings) -> ToolRegistry:
    mail = clients.mail
    signature = settings.gmail_signature or ""

    def search_emails(query: str = "", max_results: int = 5) -> dict[str, Any]:
        """Search the agent's mailbox and list matching emails.

        Use it to find an email the user refers to. `query` matches subject,
        sender and body text. Returns a list with id, subject, sender, date
        and a short snippet - not the full body.
        """
        require_live_backend(
            clients,
            settings,
            kind="Gmail",
            backend=clients.mail_backend,
        )
        results = mail.list_messages(query=query, max_results=max_results)
        return {"query": query, "count": len(results), "messages": results}

    def read_email(message_id: str) -> dict[str, Any]:
        """Read the full contents of one email by its message id.

        Use the id returned by search_emails. Returns subject, sender,
        recipient, date and the body text.
        """
        require_live_backend(
            clients,
            settings,
            kind="Gmail",
            backend=clients.mail_backend,
        )
        message = mail.get_message(message_id)
        if not message:
            return {"found": False, "message_id": message_id}
        return {"found": True, "message": message}

    def send_email(
        to: str,
        subject: str,
        body: str,
        cc: str = "",
        in_reply_to: str = "",
    ) -> dict[str, Any]:
        """Send an email from the agent's own mailbox.

        Use it to send a booking confirmation, a quote or a reply. `to` is a
        comma-separated list of addresses. `cc` is optional. `in_reply_to` is
        the message id being replied to, which keeps the reply in the same
        thread. Sending is irreversible - confirm the recipient and content
        with the user first.
        """
        require_live_backend(
            clients,
            settings,
            kind="Gmail",
            backend=clients.mail_backend,
        )
        recipients = [address.strip() for address in to.split(",") if address.strip()]
        if not recipients:
            raise ValueError("at least one recipient is required")
        cc_list = [address.strip() for address in cc.split(",") if address.strip()]

        content = body if body.endswith("\n") else body + "\n"
        if signature and signature not in content:
            content = f"{content}\n{signature}\n"

        thread_id = ""
        if in_reply_to:
            try:
                original = mail.get_message(in_reply_to)
                thread_id = original.get("thread_id") or ""
            except Exception:  # noqa: BLE001 - replying without a thread is still valid
                thread_id = ""

        result = mail.send_message(
            recipients[0] if len(recipients) == 1 else ", ".join(recipients),
            subject,
            content,
            cc=cc_list,
            in_reply_to=in_reply_to,
            thread_id=thread_id,
        )
        return {
            "ok": True,
            "message_id": result.get("id"),
            "thread_id": result.get("thread_id"),
            "to": recipients,
            "cc": cc_list,
            "subject": subject,
            "backend": result.get("backend", mail.backend),
        }

    registry.add(
        "search_emails",
        "Search the agent's mailbox and list matching emails (id, subject, "
        "sender, date, snippet). Use it to find the email a user refers to.",
        {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Text to match against subject, sender and body. Empty lists the most recent emails.",
                    "default": "",
                    "maxLength": 200,
                },
                "max_results": {
                    "type": "integer",
                    "description": "How many emails to return.",
                    "minimum": 1,
                    "maximum": 25,
                    "default": 5,
                },
            },
            "required": [],
            "additionalProperties": False,
        },
        search_emails,
        tags=("email",),
    )

    registry.add(
        "read_email",
        "Read the full content of one email by its message id.",
        {
            "type": "object",
            "properties": {
                "message_id": {
                    "type": "string",
                    "description": "The message id returned by search_emails.",
                    "minLength": 1,
                    "maxLength": 128,
                }
            },
            "required": ["message_id"],
            "additionalProperties": False,
        },
        read_email,
        tags=("email",),
    )

    registry.add(
        "send_email",
        "Send an email from the agent's own mailbox (booking confirmation, "
        "quote or reply). Sending is irreversible: confirm recipient and "
        "content with the user first.",
        {
            "type": "object",
            "properties": {
                "to": {
                    "type": "string",
                    "description": "Recipient address(es), comma separated.",
                    "minLength": 3,
                    "maxLength": 320,
                },
                "subject": {"type": "string", "description": "Subject line.", "minLength": 1, "maxLength": 200},
                "body": {"type": "string", "description": "The plain-text body of the email.", "minLength": 1, "maxLength": 20000},
                "cc": {"type": "string", "description": "Optional cc address(es), comma separated.", "default": "", "maxLength": 320},
                "in_reply_to": {
                    "type": "string",
                    "description": "Message id of the email being replied to, to keep it in one thread.",
                    "default": "",
                    "maxLength": 128,
                },
            },
            "required": ["to", "subject", "body"],
            "additionalProperties": False,
        },
        send_email,
        dangerous=True,
        tags=("email",),
    )
    return registry
