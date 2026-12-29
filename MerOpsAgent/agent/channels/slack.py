"""Slack channel (Events API webhook).

Slack posts events to a URL; the agent answers in the same thread. Signatures
are verified before anything is parsed, because a webhook that trusts its
payload is an open door.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import time
import urllib.error
import urllib.request
from typing import Any

from ..config import Settings
from .base import Channel, Inbound
from .httpserver import Request, Response, Router

SLACK_API = "https://slack.com/api"


def verify_signature(signing_secret: str, timestamp: str, body: bytes, signature: str) -> bool:
    """Slack request signing (v0)."""
    if not signing_secret or not timestamp or not signature:
        return False
    try:
        age = abs(time.time() - float(timestamp))
    except ValueError:
        return False
    if age > 60 * 5:
        return False
    basestring = b"v0:" + timestamp.encode("utf-8") + b":" + body
    digest = hmac.new(signing_secret.encode("utf-8"), basestring, hashlib.sha256).hexdigest()
    return hmac.compare_digest(f"v0={digest}", signature)


class SlackChannel(Channel):
    """Slack Events API integration."""

    name = "slack"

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
        self.router = Router()
        self._register_routes()

    # -- API -------------------------------------------------------------
    def post_message(self, channel: str, text: str, thread_ts: str = "") -> dict[str, Any]:
        if not self.settings.slack_bot_token:
            return {"ok": False, "error": "SLACK_BOT_TOKEN is not set"}
        payload: dict[str, Any] = {"channel": channel, "text": text}
        if thread_ts:
            payload["thread_ts"] = thread_ts
        request = urllib.request.Request(
            f"{SLACK_API}/chat.postMessage",
            data=json.dumps(payload).encode("utf-8"),
            method="POST",
            headers={
                "Content-Type": "application/json; charset=utf-8",
                "Authorization": f"Bearer {self.settings.slack_bot_token}",
            },
        )
        try:
            with urllib.request.urlopen(request, timeout=20) as response:
                return json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            return {"ok": False, "error": exc.read().decode("utf-8", "replace")[:300]}
        except urllib.error.URLError as exc:
            return {"ok": False, "error": str(exc)}

    # -- routes ----------------------------------------------------------
    def _register_routes(self) -> None:
        router = self.router

        @router.route("GET", "/slack/events")
        def verify(request: Request) -> Response:
            challenge = (request.query.get("challenge") or [""])[0]
            return Response(status=200, body=challenge)

        @router.route("POST", "/slack/events")
        def events(request: Request) -> Response:
            body = request.body
            timestamp = request.header("x-slack-request-timestamp")
            signature = request.header("x-slack-signature")
            if self.settings.slack_signing_secret:
                if not verify_signature(
                    self.settings.slack_signing_secret, timestamp, body, signature
                ):
                    return Response(status=401, body={"error": "invalid signature"})

            try:
                payload = json.loads(body.decode("utf-8")) if body else {}
            except (UnicodeDecodeError, json.JSONDecodeError):
                return Response(status=400, body={"error": "invalid payload"})

            if payload.get("type") == "url_verification":
                return Response(status=200, body={"challenge": payload.get("challenge", "")})

            # Ack immediately; Slack retries on slow responses.
            threading_response = Response(status=200, body={"ok": True})
            event = payload.get("event") or {}
            if event:
                self._handle_event(event)
            return threading_response

    # -- event handling ---------------------------------------------------
    def _handle_event(self, event: dict[str, Any]) -> None:
        if event.get("bot_id"):
            return
        event_type = event.get("type")
        text = (event.get("text") or "").strip()
        user = event.get("user")
        channel = event.get("channel")

        if event_type == "app_mention":
            text = self._strip_mention(text)
        elif event_type == "message":
            if self.settings.slack_bot_user_id and user == self.settings.slack_bot_user_id:
                return
            if event.get("subtype"):
                return
        else:
            return

        if not text or not user:
            return

        thread_ts = event.get("thread_ts") or event.get("ts") or ""
        user_id = f"slack:{user}"
        try:
            reply = self.dispatch(
                Inbound(
                    text=text,
                    user_id=user_id,
                    channel=self.name,
                    metadata={"slack_channel": channel, "thread_ts": thread_ts},
                )
            )
        except Exception as exc:  # noqa: BLE001
            # The error text stays on our side: it goes to the support
            # address, not to the channel.
            self.report(exc)
            reply = "I could not complete that just now. Our team has been notified."

        if channel:
            self.post_message(channel, reply or "(no reply)", thread_ts)

    @staticmethod
    def _strip_mention(text: str) -> str:
        parts = text.split()
        if parts and parts[0].startswith("<@"):
            parts = parts[1:]
        return " ".join(parts).strip()

    # -- server ----------------------------------------------------------
    def serve_forever(self, host: str = "0.0.0.0", port: int = 8080) -> None:
        from .httpserver import serve

        server = serve(self.router, host, port)
        print(f"[slack] listening on http://{host}:{port}/slack/events")
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            print("\n[slack] shutting down")
        finally:
            server.server_close()
