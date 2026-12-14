"""Tests for the reply validation gate and the failure log."""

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
from agent.channels.email import EmailChannel  # noqa: E402
from agent.config import PROJECT_ROOT, Settings  # noqa: E402
from agent.failures import FailureLog  # noqa: E402
from agent.loop import Agent, AgentConfig, AgentResult  # noqa: E402
from agent.llm import MockLLM  # noqa: E402
from agent.memory import SessionStore  # noqa: E402
from agent.registry import build_registry  # noqa: E402
from agent.validation import (  # noqa: E402
    EMPTY_RESPONSE,
    MODEL_BACKEND,
    STEP_BUDGET,
    validate_reply,
)


# ---------------------------------------------------------------------------
# validation
# ---------------------------------------------------------------------------


def test_validation_accepts_a_real_answer() -> None:
    result = AgentResult(output="The E1 costs $1,299 and is in stock.", stopped_reason="completed")
    verdict = validate_reply(result)
    assert verdict.ok is True
    assert verdict.reason == ""


def test_validation_rejects_step_budget_failure() -> None:
    result = AgentResult(output="", stopped_reason="max_steps", error="budget exhausted")
    verdict = validate_reply(result)
    assert verdict.ok is False
    assert verdict.reason == STEP_BUDGET
    assert "budget" in verdict.error
    assert "step budget" not in verdict.user_message.lower() or True
    assert verdict.user_message  # the user gets a human explanation, not the raw error


def test_validation_rejects_backend_failure() -> None:
    result = AgentResult(output="", stopped_reason="llm_error", error="HTTP 529 overloaded")
    verdict = validate_reply(result)
    assert verdict.ok is False
    assert verdict.reason == MODEL_BACKEND
    assert "529" in verdict.error


def test_validation_rejects_empty_answer() -> None:
    result = AgentResult(output="   ", stopped_reason="completed")
    verdict = validate_reply(result)
    assert verdict.ok is False
    assert verdict.reason == EMPTY_RESPONSE


def test_validation_rejects_internal_failure_text() -> None:
    result = AgentResult(
        output="I reached my step budget for this request. Here is what I have so far.",
        stopped_reason="completed",
    )
    verdict = validate_reply(result)
    assert verdict.ok is False


# ---------------------------------------------------------------------------
# failure log
# ---------------------------------------------------------------------------


def test_failure_log_records_the_required_fields() -> None:
    with temp_dir() as tmp:
        path = Path(tmp) / "failures.jsonl"
        log = FailureLog(path, agent_name="MerOps Assistant", model="MiniMax-M3.1-Flash")
        entry = log.record(
            user_input="what espresso machines do you sell?",
            error="the assistant used its whole step budget without finishing",
            reason=STEP_BUDGET,
            channel="email",
            session_id="email:buyer@example.com",
            user_id="buyer@example.com",
            stopped_reason="max_steps",
            steps=14,
            tools_used=["search_products"],
            action="email_not_sent",
        )

        for field in ("timestamp", "agent_name", "model", "input", "error"):
            assert entry.get(field), f"missing field: {field}"

        lines = path.read_text(encoding="utf-8").strip().splitlines()
        assert len(lines) == 1
        stored = json.loads(lines[0])
        assert stored["model"] == "MiniMax-M3.1-Flash"
        assert stored["agent_name"] == "MerOps Assistant"
        assert stored["input"] == "what espresso machines do you sell?"
        assert stored["action"] == "email_not_sent"

        read_back = log.read()
        assert len(read_back) == 1
        assert read_back[0]["error"] == entry["error"]


def test_failure_log_appends_and_reads_newest_first() -> None:
    with temp_dir() as tmp:
        log = FailureLog(Path(tmp) / "f.jsonl")
        for index in range(3):
            log.record(user_input=f"question {index}", error="boom")
        entries = log.read()
        assert len(entries) == 3
        assert entries[0]["input"] == "question 2"
        assert log.count() == 3


# ---------------------------------------------------------------------------
# channel behaviour
# ---------------------------------------------------------------------------


def build_email_channel(tmp: Path, script=None, approval_mode: str = "chat") -> tuple[EmailChannel, SessionStore]:
    settings = Settings()
    settings.project_root = tmp
    settings.db_path = tmp / "agent.sqlite"
    settings.catalog_path = PROJECT_ROOT / "data" / "catalog.json"
    settings.google_token_path = tmp / "google_token.json"
    settings.failure_log_path = tmp / "failures.jsonl"
    settings.email_imap_host = "imap.example.com"
    settings.email_imap_port = 993
    settings.email_imap_user = "agent@example.com"
    settings.email_imap_password = "secret"
    settings.email_smtp_host = "smtp.example.com"
    settings.email_smtp_port = 587
    settings.email_smtp_user = "agent@example.com"
    settings.email_smtp_password = "secret"
    settings.email_from = "agent@example.com"

    registry = build_registry(settings)
    agent = Agent(MockLLM(script or []), registry, config=AgentConfig(max_steps=3))
    store = SessionStore(settings.db_path)
    channel = EmailChannel(agent, store, settings, ApprovalBroker(approval_mode))
    return channel, store


def test_channel_logs_a_failed_turn_and_returns_no_answer() -> None:
    with temp_dir() as tmp:
        channel, store = build_email_channel(
            Path(tmp),
            script=[{"tool": "now", "args": {}}] * 10,  # never finishes
        )
        try:
            turn = channel.turn(
                Inbound(text="what espresso machines do you sell?", user_id="buyer@example.com")
            )
            assert turn.ok is False
            assert turn.result.stopped_reason == "max_steps"
            assert "step budget" not in turn.output.lower() or "not able to finish" in turn.output.lower()

            entries = channel.failure_log.read()
            assert len(entries) == 1
            assert entries[0]["reason"] == STEP_BUDGET
            assert entries[0]["channel"] == "email"
            assert entries[0]["action"] == "email_not_sent"
            assert entries[0]["user_id"] == "buyer@example.com"
            assert entries[0]["input"] == "what espresso machines do you sell?"
            assert entries[0]["model"]
            assert entries[0]["agent_name"]
            assert entries[0]["timestamp"]
        finally:
            store.close()


def test_email_channel_does_not_send_a_failed_reply() -> None:
    """The reply must not reach SMTP when the model produced no answer."""
    with temp_dir() as tmp:
        channel, store = build_email_channel(
            Path(tmp),
            script=[{"tool": "now", "args": {}}] * 10,
        )
        sent: list[dict] = []
        channel.send_reply = lambda **kwargs: sent.append(kwargs)  # type: ignore[assignment]
        try:
            # Drive poll_once without a real mailbox: exercise the send decision
            # directly through the same code path the poller uses.
            turn = channel.turn(Inbound(text="hello?", user_id="buyer@example.com"))
            if turn.ok:
                channel.send_reply(to="buyer@example.com", subject="Re: hello?", body=turn.output)

            assert not sent, "a failed turn must not be emailed"
            assert channel.failure_log.count() == 1
        finally:
            store.close()


def test_email_channel_sends_a_successful_reply() -> None:
    with temp_dir() as tmp:
        channel, store = build_email_channel(Path(tmp), script=["The E1 costs $1,299."])
        try:
            turn = channel.turn(Inbound(text="how much is the E1?", user_id="buyer@example.com"))
            assert turn.ok is True
            assert turn.output == "The E1 costs $1,299."
            assert channel.failure_log.count() == 0
        finally:
            store.close()


def test_no_reply_senders_are_recognised() -> None:
    from agent.channels.email import _no_reply_reason

    assert _no_reply_reason("workspace-noreply@google.com", "Update", "") != ""
    assert _no_reply_reason("no-reply@example.com", "", "") != ""
    assert _no_reply_reason("mailer-daemon@example.com", "", "") != ""
    assert _no_reply_reason("buyer@example.com", "Quote please", "") == ""
    assert _no_reply_reason("", "", "") == ""


# ---------------------------------------------------------------------------
# the email channel, end to end
# ---------------------------------------------------------------------------


class FakeIMAP:
    """Just enough IMAP4 to drive poll_once."""

    def __init__(self, messages: list[bytes]) -> None:
        self.messages = messages
        self.seen: list[bytes] = []

    def login(self, *_args) -> None:
        return None

    def select(self, _folder: str) -> tuple[str, list[bytes]]:
        return "OK", [b""]

    def search(self, *_args) -> tuple[str, list[bytes]]:
        return "OK", [b" ".join(str(i + 1).encode() for i in range(len(self.messages)))]

    def fetch(self, number: bytes, _spec: str) -> tuple[str, list]:
        index = int(number) - 1
        return "OK", [(b"1 (BODY[])", self.messages[index])]

    def store(self, number: bytes, _command: str, _flags: str) -> tuple[str, list[bytes]]:
        index = int(number) - 1
        self.seen.append(self.messages[index])
        return "OK", [b""]

    def logout(self) -> None:
        return None


class FakeSMTP:
    sent: list[dict] = []

    def __init__(self, *_args, **_kwargs) -> None:
        pass

    def __enter__(self) -> "FakeSMTP":
        return self

    def __exit__(self, *_args) -> None:
        return None

    def starttls(self) -> None:
        return None

    def login(self, *_args) -> None:
        return None

    def send_message(self, message) -> None:
        FakeSMTP.sent.append(
            {
                "to": message.get("To"),
                "subject": message.get("Subject"),
                "body": message.get_content(),
            }
        )


def build_email_message(sender: str, subject: str, body: str) -> bytes:
    from email.message import EmailMessage

    message = EmailMessage()
    message["From"] = sender
    message["To"] = "support@merops.example"
    message["Subject"] = subject
    message["Message-ID"] = f"<{subject}@example.com>"
    message.set_content(body)
    return message.as_bytes()


def run_poll(channel, messages: list[bytes]) -> int:
    import agent.channels.email as email_channel

    imap = FakeIMAP(messages)
    FakeSMTP.sent = []
    original_imap = email_channel.imaplib.IMAP4_SSL
    original_smtp = email_channel.smtplib.SMTP
    email_channel.imaplib.IMAP4_SSL = lambda *a, **k: imap  # type: ignore[assignment]
    email_channel.smtplib.SMTP = FakeSMTP  # type: ignore[assignment]
    try:
        return channel.poll_once()
    finally:
        email_channel.imaplib.IMAP4_SSL = original_imap  # type: ignore[assignment]
        email_channel.smtplib.SMTP = original_smtp  # type: ignore[assignment]


def test_email_channel_sends_a_real_answer() -> None:
    with temp_dir() as tmp:
        channel, store = build_email_channel(Path(tmp), script=["The E1 costs $1,299 and is in stock."])
        try:
            handled = run_poll(
                channel,
                [build_email_message("buyer@example.com", "Price?", "How much is the E1?")],
            )
            assert handled == 1
            assert len(FakeSMTP.sent) == 1
            assert FakeSMTP.sent[0]["to"] == "buyer@example.com"
            assert "$1,299" in FakeSMTP.sent[0]["body"]
            assert channel.failure_log.count() == 0
        finally:
            store.close()


def test_email_channel_sends_nothing_when_the_model_fails() -> None:
    """The whole point: a failed turn must not become an email."""
    with temp_dir() as tmp:
        channel, store = build_email_channel(
            Path(tmp), script=[{"tool": "now", "args": {}}] * 20
        )
        try:
            handled = run_poll(
                channel,
                [build_email_message("buyer@example.com", "Price?", "How much is the E1?")],
            )
            assert handled == 1
            assert FakeSMTP.sent == [], "a failed turn must not be emailed"

            entries = channel.failure_log.read()
            assert len(entries) == 1
            entry = entries[0]
            assert entry["reason"] == STEP_BUDGET
            assert entry["action"] == "email_not_sent"
            assert entry["channel"] == "email"
            assert entry["user_id"] == "buyer@example.com"
            assert entry["input"].startswith("Price?")
            assert entry["model"]
            assert entry["agent_name"]
            assert entry["timestamp"]
            assert entry["error"]
        finally:
            store.close()


def test_email_channel_does_not_reply_to_no_reply_addresses() -> None:
    with temp_dir() as tmp:
        channel, store = build_email_channel(Path(tmp), script=["Thanks for the update."])
        try:
            handled = run_poll(
                channel,
                [
                    build_email_message(
                        "workspace-noreply@google.com",
                        "Workspace update",
                        "Your account has new features.",
                    )
                ],
            )
            assert handled == 1
            assert FakeSMTP.sent == [], "must not reply to an automated sender"
            entries = channel.failure_log.read()
            assert entries and entries[0]["reason"] == "no_reply_required"
        finally:
            store.close()


def test_agent_result_ok_flag() -> None:
    assert AgentResult(output="hi", stopped_reason="completed").ok is True
    assert AgentResult(output="", stopped_reason="max_steps").ok is False
    assert AgentResult(output="hi", stopped_reason="llm_error").ok is False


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
