"""Gmail client: read, search and send.

- ``RealGmailClient`` talks to the Gmail REST API.
- ``StubGmailClient`` keeps a local inbox/outbox so the agent can answer and
  reply end-to-end without Google credentials.
"""

from __future__ import annotations

import base64
import binascii
import json
import threading
import uuid
from datetime import datetime, timezone
from email.message import EmailMessage
from email.utils import format_datetime, parsedate_to_datetime
from pathlib import Path
from typing import Any

from ..emailutil import sanitize_address, sanitize_header, sanitize_subject
from .google_oauth import GoogleAuth
from .http import request_json


class MailError(RuntimeError):
    """Raised when Gmail rejects a request."""


def _header(headers: list[dict[str, str]], name: str) -> str:
    for header in headers:
        if header.get("name", "").lower() == name.lower():
            return header.get("value", "")
    return ""


def _decode_body(payload: dict[str, Any]) -> str:
    """Prefer text/plain, fall back to text/html, skip attachments."""
    if payload.get("mimeType") == "text/plain" and payload.get("body", {}).get("data"):
        data = payload["body"]["data"]
        return _b64_decode(data)
    for part in payload.get("parts", []) or []:
        if part.get("mimeType") == "text/plain" and part.get("body", {}).get("data"):
            return _b64_decode(part["body"]["data"])
    for part in payload.get("parts", []) or []:
        if part.get("mimeType") == "text/html" and part.get("body", {}).get("data"):
            return _b64_decode(part["body"]["data"])
    return ""


def _b64_decode(data: str) -> str:
    try:
        return base64.urlsafe_b64decode(data + "=" * (-len(data) % 4)).decode("utf-8", "replace")
    except (binascii.Error, ValueError):
        return ""


class MailClient:
    """Interface shared by the real and stub mail clients."""

    backend = "unknown"

    def list_messages(self, query: str = "", max_results: int = 5) -> list[dict[str, Any]]:
        raise NotImplementedError

    def get_message(self, message_id: str) -> dict[str, Any]:
        raise NotImplementedError

    def send_message(
        self,
        to: str,
        subject: str,
        body: str,
        *,
        cc: list[str] | None = None,
        in_reply_to: str = "",
        thread_id: str = "",
    ) -> dict[str, Any]:
        raise NotImplementedError


class RealGmailClient(MailClient):
    """Gmail REST API."""

    BASE = "https://gmail.googleapis.com/gmail/v1/users/me"
    backend = "gmail"

    def __init__(self, auth: GoogleAuth, send_as: str = "me") -> None:
        self.auth = auth
        self.send_as = send_as or "me"

    def _headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self.auth.access_token()}"}

    def list_messages(self, query: str = "", max_results: int = 5) -> list[dict[str, Any]]:
        import urllib.parse

        params = {"maxResults": str(max(1, max_results))}
        if query:
            params["q"] = query
        url = f"{self.BASE}/messages?{urllib.parse.urlencode(params)}"
        response = request_json("GET", url, headers=self._headers())
        results: list[dict[str, Any]] = []
        for item in response.get("messages", [])[:max_results]:
            summary = self._metadata(item["id"])
            results.append(summary)
        return results

    def _metadata(self, message_id: str) -> dict[str, Any]:
        import urllib.parse

        params = urllib.parse.urlencode(
            {
                "format": "metadata",
                "metadataHeaders": "Subject",
                "metadataHeaders": "From",
                "metadataHeaders": "Date",
            }
        )
        url = f"{self.BASE}/messages/{message_id}?{params}"
        try:
            response = request_json("GET", url, headers=self._headers())
        except Exception:  # noqa: BLE001 - a single failure must not break the list
            return {"id": message_id, "subject": "", "from": "", "date": "", "snippet": ""}
        payload = response.get("payload", {}) or {}
        headers = payload.get("headers", []) or []
        return {
            "id": response.get("id"),
            "thread_id": response.get("threadId"),
            "subject": _header(headers, "Subject"),
            "from": _header(headers, "From"),
            "date": _header(headers, "Date"),
            "snippet": response.get("snippet", ""),
        }

    def get_message(self, message_id: str) -> dict[str, Any]:
        url = f"{self.BASE}/messages/{message_id}"
        response = request_json("GET", url, headers=self._headers())
        payload = response.get("payload", {}) or {}
        headers = payload.get("headers", []) or []
        return {
            "id": response.get("id"),
            "thread_id": response.get("threadId"),
            "subject": _header(headers, "Subject"),
            "from": _header(headers, "From"),
            "to": _header(headers, "To"),
            "date": _header(headers, "Date"),
            "body": _decode_body(payload),
        }

    def send_message(
        self,
        to: str,
        subject: str,
        body: str,
        *,
        cc: list[str] | None = None,
        in_reply_to: str = "",
        thread_id: str = "",
    ) -> dict[str, Any]:
        # The model supplies these values, so they are untrusted: a newline in
        # a subject or address would make the mail library raise.
        recipients = [address.strip() for address in to.split(",") if address.strip()]
        if not recipients:
            raise ValueError("at least one recipient is required")
        cc_list = [address.strip() for address in cc.split(",") if address.strip()]

        clean_to = sanitize_address(", ".join(recipients))
        clean_cc = sanitize_address(", ".join(cc_list))
        clean_subject = sanitize_subject(subject)
        clean_in_reply_to = sanitize_header(in_reply_to)
        if not clean_to:
            raise ValueError("at least one valid recipient is required")
        if not clean_subject:
            raise ValueError("subject is required")

        message = EmailMessage()
        message["To"] = clean_to
        if clean_cc:
            message["Cc"] = clean_cc
        message["Subject"] = clean_subject
        message.set_content(body)
        if clean_in_reply_to:
            message["In-Reply-To"] = clean_in_reply_to
            message["References"] = clean_in_reply_to
        message["Date"] = format_datetime(datetime.now(timezone.utc))

        raw = base64.urlsafe_b64encode(message.as_bytes()).decode("ascii")
        payload: dict[str, Any] = {"raw": raw}
        if thread_id:
            payload["threadId"] = thread_id

        url = f"{self.BASE}/messages/send"
        response = request_json("POST", url, headers=self._headers(), payload=payload)
        return {
            "id": response.get("id"),
            "thread_id": response.get("threadId"),
            "to": clean_to,
            "subject": clean_subject,
            "backend": self.backend,
        }


class StubGmailClient(MailClient):
    """Local inbox/outbox used when no Google credentials are configured."""

    backend = "stub"

    def __init__(self, path: Path | str, seed_path: Path | str | None = None) -> None:
        self.path = Path(path)
        self.seed_path = Path(seed_path) if seed_path else self.path.with_name("gmail_seed.json")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self.inbox: list[dict[str, Any]] = []
        self.sent: list[dict[str, Any]] = []
        self._load()

    def _seed(self) -> None:
        """Copy the bundled seed mailbox in on first use."""
        if self.seed_path.exists() and not self.path.exists():
            try:
                self.path.write_text(self.seed_path.read_text(encoding="utf-8"), encoding="utf-8")
            except OSError:
                pass

    def _load(self) -> None:
        self._seed()
        if not self.path.exists():
            self.inbox, self.sent = [], []
            return
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            self.inbox = list(data.get("inbox", []))
            self.sent = list(data.get("sent", []))
        except (OSError, json.JSONDecodeError):
            self.inbox, self.sent = [], []

    def _save(self) -> None:
        self.path.write_text(
            json.dumps({"inbox": self.inbox, "sent": self.sent}, indent=2), encoding="utf-8"
        )

    @staticmethod
    def _matches(message: dict[str, Any], query: str) -> bool:
        if not query:
            return True
        haystack = " ".join(
            str(message.get(field, ""))
            for field in ("subject", "from", "to", "body", "snippet")
        ).lower()
        for term in query.lower().split():
            if term in haystack:
                return True
        return False

    def list_messages(self, query: str = "", max_results: int = 5) -> list[dict[str, Any]]:
        with self._lock:
            self._load()
            # A mailbox search covers received *and* sent mail, like Gmail's q=.
            matching = [m for m in (self.inbox + self.sent) if self._matches(m, query)]
        results = []
        for message in matching[-max_results:]:
            results.append(
                {
                    "id": message.get("id"),
                    "thread_id": message.get("thread_id"),
                    "subject": message.get("subject", ""),
                    "from": message.get("from", ""),
                    "date": message.get("date", ""),
                    "snippet": (message.get("body") or message.get("snippet") or "")[:180],
                }
            )
        return results

    def get_message(self, message_id: str) -> dict[str, Any]:
        with self._lock:
            self._load()
            for message in self.inbox + self.sent:
                if message.get("id") == message_id:
                    return dict(message)
        raise MailError(f"message not found: {message_id}")

    def send_message(
        self,
        to: str,
        subject: str,
        body: str,
        *,
        cc: list[str] | None = None,
        in_reply_to: str = "",
        thread_id: str = "",
    ) -> dict[str, Any]:
        # Same sanitising as the real client, so local and live behave alike.
        clean_to = sanitize_address(to)
        clean_subject = sanitize_subject(subject)
        clean_cc = sanitize_address(", ".join(cc or []))
        clean_in_reply_to = sanitize_header(in_reply_to)

        record = {
            "id": f"stub_{uuid.uuid4().hex[:12]}",
            "thread_id": thread_id or f"stub_thread_{uuid.uuid4().hex[:8]}",
            "to": clean_to,
            "cc": clean_cc,
            "subject": clean_subject,
            "body": body,
            "in_reply_to": clean_in_reply_to,
            "date": datetime.now(timezone.utc).isoformat(),
        }
        with self._lock:
            self._load()
            self.sent.append(record)
            self._save()
        return {k: v for k, v in record.items() if k != "body"} | {"backend": self.backend}
