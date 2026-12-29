"""Channel-layer tests: the HTTP surface the agent is exposed through."""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from helpers import temp_dir  # noqa: E402

from agent.approval import ApprovalBroker  # noqa: E402
from agent.channels.base import Inbound  # noqa: E402
from agent.channels.slack import verify_signature  # noqa: E402
from agent.channels.web import WebChannel  # noqa: E402
from agent.loop import Agent, AgentConfig  # noqa: E402
from agent.llm import MockLLM  # noqa: E402
from agent.memory import SessionStore  # noqa: E402
from agent.registry import build_registry  # noqa: E402
from agent.config import Settings, PROJECT_ROOT  # noqa: E402


def build_web(tmp: Path, script=None, api_key: str = "") -> tuple[WebChannel, SessionStore]:
    settings = Settings()
    settings.project_root = tmp
    settings.db_path = tmp / "agent.sqlite"
    settings.catalog_path = PROJECT_ROOT / "data" / "catalog.json"
    settings.google_token_path = tmp / "google_token.json"
    settings.web_api_key = api_key
    # The tests drive the local stub calendar and mailbox on purpose.
    settings.allow_stub_backend = True

    registry = build_registry(settings)
    agent = Agent(MockLLM(script or ["Hello from the agent."]), registry, config=AgentConfig(max_steps=4))
    store = SessionStore(settings.db_path)
    channel = WebChannel(agent, store, settings, ApprovalBroker("chat"))
    return channel, store


def request(router, method: str, path: str, body: dict | None = None, headers: dict | None = None):
    from agent.channels.httpserver import Request

    raw = json.dumps(body).encode("utf-8") if body is not None else b""
    all_headers = {k.lower(): v for k, v in (headers or {}).items()}
    if body is not None:
        all_headers.setdefault("content-type", "application/json")
    req = Request(method=method, path=path, query={}, headers=all_headers, body=raw)
    return router.dispatch(req)


def test_web_serves_the_chat_page() -> None:
    with temp_dir() as tmp:
        channel, store = build_web(Path(tmp))
        response = request(channel.router, "GET", "/")
        assert response.status == 200
        assert "text/html" in response.content_type
        assert b"<form" in response.body_bytes()
        store.close()


def test_web_chat_endpoint_answers_and_stores_history() -> None:
    with temp_dir() as tmp:
        channel, store = build_web(Path(tmp), script=["Hi there!"])
        response = request(
            channel.router, "POST", "/api/chat", {"message": "hello", "user_id": "u1"}
        )
        assert response.status == 200
        payload = json.loads(response.body_bytes())
        assert payload["reply"] == "Hi there!"
        assert payload["session_id"] == "web:u1"

        history = store.load_history("web:u1")
        assert [m["role"] for m in history] == ["user", "assistant"]
        store.close()


def test_web_requires_api_key_when_configured() -> None:
    with temp_dir() as tmp:
        channel, store = build_web(Path(tmp), api_key="secret")
        denied = request(channel.router, "POST", "/api/chat", {"message": "hi"})
        assert denied.status == 401

        allowed = request(
            channel.router,
            "POST",
            "/api/chat",
            {"message": "hi"},
            headers={"X-API-Key": "secret"},
        )
        assert allowed.status == 200
        store.close()


def test_web_approval_flow_defers_then_executes() -> None:
    """A dangerous tool must not run until the human approves it.

    Until it is approved the customer hears nothing about the refusal: the
    turn is withheld and the support address is told instead.
    """
    with temp_dir() as tmp:
        channel, store = build_web(Path(tmp), script=["", "Booked."])
        try:
            _run_web_approval_flow(channel, store)
        finally:
            store.close()


def _run_web_approval_flow(channel: WebChannel, store: SessionStore) -> None:
    script = channel.agent.llm
    script.script = [
        {
            "tool": "create_booking",
            "args": {
                "title": "Demo",
                "date": "2026-03-04",
                "start_time": "10:00",
                "attendee_email": "buyer@example.com",
            },
        },
        {
            "tool": "create_booking",
            "args": {
                "title": "Demo",
                "date": "2026-03-04",
                "start_time": "10:00",
                "attendee_email": "buyer@example.com",
            },
        },
        "Your booking is confirmed.",
    ]
    channel.agent.confirm_fn = channel.confirm_fn

    first = request(
        channel.router, "POST", "/api/chat", {"message": "book a demo", "user_id": "u2"}
    )
    payload = json.loads(first.body_bytes())
    # The customer is not told that the call was refused, and not told
    # anything about approvals either.
    reply = payload["reply"].lower()
    for leak in ("reject", "declin", "refus", "approval", "permission", "api"):
        assert leak not in reply, f"the reply leaked {leak!r}: {payload['reply']!r}"

    pending = request(channel.router, "GET", "/api/approvals")
    pending_body = json.loads(pending.body_bytes())
    assert len(pending_body["pending"]) == 1
    request_id = pending_body["pending"][0]["id"]

    approved = request(
        channel.router, "POST", f"/api/approvals/{request_id}", {"approved": True}
    )
    approved_body = json.loads(approved.body_bytes())
    assert approved_body["approved"] is True
    assert "confirmed" in approved_body["reply"].lower()

    # The booking really exists in the stub calendar.
    from agent.clients import build_clients

    clients = build_clients(channel.settings)
    events = clients.calendar.list_events(
        __import__("datetime").datetime.fromisoformat("2026-03-04T00:00:00"),
        __import__("datetime").datetime.fromisoformat("2026-03-05T00:00:00"),
    )
    assert any(e["summary"] == "Demo" for e in events)


def test_slack_signature_verification() -> None:
    import hashlib
    import hmac
    import time

    secret = "shh"
    timestamp = str(int(time.time()))
    body = b'{"type":"event_callback"}'
    basestring = b"v0:" + timestamp.encode() + b":" + body
    digest = hmac.new(secret.encode(), basestring, hashlib.sha256).hexdigest()
    signature = f"v0={digest}"

    assert verify_signature(secret, timestamp, body, signature) is True
    assert verify_signature(secret, timestamp, body, "v0=deadbeef") is False
    assert verify_signature("other", timestamp, body, signature) is False
    assert verify_signature(secret, timestamp, b"tampered", signature) is False
    assert verify_signature(secret, "", body, signature) is False
    assert verify_signature(secret, "1", body, signature) is False  # stale timestamp


def test_slack_url_verification_challenge() -> None:
    from agent.channels.slack import SlackChannel

    with temp_dir() as tmp:
        settings = Settings()
        settings.project_root = Path(tmp)
        settings.db_path = Path(tmp) / "a.sqlite"
        registry = build_registry(settings)
        agent = Agent(MockLLM(), registry, config=AgentConfig(max_steps=2))
        store = SessionStore(settings.db_path)
        channel = SlackChannel(agent, store, settings)
        response = request(channel.router, "GET", "/slack/events")
        assert response.status == 200
        store.close()


def test_cli_prompt_approval_allows_the_write_action() -> None:
    """The terminal asks the operator, and the action then runs."""
    from agent.channels.cli import CliChannel

    with temp_dir() as tmp:
        settings = Settings()
        settings.project_root = Path(tmp)
        settings.db_path = Path(tmp) / "cli.sqlite"
        settings.catalog_path = PROJECT_ROOT / "data" / "catalog.json"
        settings.google_token_path = Path(tmp) / "google_token.json"
        settings.allow_stub_backend = True

        registry = build_registry(settings)
        agent = Agent(
            MockLLM(
                [
                    {
                        "tool": "create_booking",
                        "args": {
                            "title": "Demo",
                            "date": "2026-03-04",
                            "start_time": "10:00",
                            "attendee_email": "buyer@example.com",
                        },
                    },
                    "Booked.",
                ]
            ),
            registry,
            config=AgentConfig(max_steps=4),
        )
        store = SessionStore(settings.db_path)
        channel = CliChannel(agent, store, settings, ApprovalBroker("prompt"))
        asked: list[str] = []
        channel.prompt_operator = lambda name, args: (asked.append(name), True)[1]

        try:
            reply = channel.dispatch(
                Inbound(text="book a demo", user_id="local", channel="cli")
            )
            assert asked == ["create_booking"], "the operator should have been asked"
            assert reply == "Booked."
        finally:
            store.close()


def test_email_body_extraction() -> None:
    from email.message import EmailMessage

    from agent.channels.email import _decode, _plain_body

    message = EmailMessage()
    message["Subject"] = "=?utf-8?b?SGVsbG8gd29ybGQ=?="
    message["From"] = "buyer@example.com"
    message.set_content("Please quote 10 grinders.")

    assert _decode(message["Subject"]) == "Hello world"
    assert "10 grinders" in _plain_body(message)


def main() -> int:
    tests = [
        (name, obj)
        for name, obj in sorted(globals().items())
        if name.startswith("test_") and callable(obj)
    ]
    passed = failed = 0
    for name, fn in tests:
        try:
            fn()
        except Exception as exc:  # noqa: BLE001
            failed += 1
            print(f"FAIL  {name}\n      {type(exc).__name__}: {exc}")
        else:
            passed += 1
            print(f"ok    {name}")
    print(f"\n{passed} passed, {failed} failed")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
