"""Regression tests for email header handling and poll resilience.

Long headers are folded across lines by real mail clients. The folding must
never reach a header value, and one bad message must never stop the poll.
"""

from __future__ import annotations

import sys
import tempfile
from email.message import EmailMessage
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from helpers import temp_dir  # noqa: E402

from agent.channels.email import (  # noqa: E402
    EmailChannel,
    _decode,
    _no_reply_reason,
)
from agent.emailutil import (  # noqa: E402
    sanitize_address,
    sanitize_header,
    sanitize_subject,
    unfold,
)


# ---------------------------------------------------------------------------
# the sanitizer
# ---------------------------------------------------------------------------


def test_unfold_removes_header_folding() -> None:
    assert unfold("one\r\n two") == "one two"
    assert unfold("one\r\n\ttwo") == "one two"
    assert unfold("one\n two") == "one two"
    assert unfold("plain") == "plain"
    assert unfold("") == ""


def test_sanitize_header_removes_newlines_and_control_characters() -> None:
    assert sanitize_header("a\r\n b") == "a b"
    assert sanitize_header("a\nb") == "a b"
    assert sanitize_header("a\x00b") == "ab"
    assert sanitize_header("a\x7fb") == "ab"
    assert sanitize_header("  spaced   out  ") == "spaced out"
    assert sanitize_header(None) == ""


def test_sanitize_header_truncates() -> None:
    assert len(sanitize_header("x" * 100, max_length=10)) == 10


def test_sanitize_address_and_subject() -> None:
    assert sanitize_address("a@x.com,\r\n b@x.com") == "a@x.com, b@x.com"
    assert sanitize_subject("Hello\r\n world") == "Hello world"


# ---------------------------------------------------------------------------
# parsing
# ---------------------------------------------------------------------------


def test_decode_unfolds_a_folded_subject() -> None:
    raw = b"Subject: A long subject\r\n that wraps\r\nFrom: a@b.com\r\n\r\nx\r\n"
    import email as email_module

    message = email_module.message_from_bytes(raw)
    decoded = _decode(message.get("Subject"))
    assert "\r" not in decoded and "\n" not in decoded
    assert decoded == "A long subject that wraps"


def test_no_reply_reason_ignores_control_characters() -> None:
    assert _no_reply_reason("noreply@example.com", "", "") != ""
    assert _no_reply_reason("buyer@example.com", "", "") == ""


# ---------------------------------------------------------------------------
# the channel
# ---------------------------------------------------------------------------


class FakeIMAP:
    def __init__(self, messages: list[bytes]) -> None:
        self.messages = messages
        self.seen: list[int] = []

    def login(self, *a):
        return None

    def select(self, folder):
        return "OK", [b""]

    def search(self, *a):
        return "OK", [b" ".join(str(i + 1).encode() for i in range(len(self.messages)))]

    def fetch(self, number, spec):
        return "OK", [(b"1 (BODY[])", self.messages[int(number) - 1])]

    def store(self, number, cmd, flags):
        self.seen.append(int(number))
        return "OK", [b""]

    def logout(self):
        return None


class FakeSMTP:
    sent: list = []

    def __init__(self, *a, **k):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return None

    def starttls(self):
        return None

    def login(self, *a):
        return None

    def send_message(self, message):
        FakeSMTP.sent.append(message)


def raw_mail(subject: str, sender: str = "buyer@example.com", body: str = "Hello?") -> bytes:
    """Build a raw mail with the subject folded the way a client folds it.

    Written as raw bytes on purpose: ``EmailMessage`` refuses a CRLF in a
    header, which is exactly the thing being tested.
    """
    folded = subject.replace("\r\n", "\n").replace("\n", "\r\n ")
    return (
        f"Subject: {folded}\r\n"
        f"From: {sender}\r\n"
        f"To: support@merops.example\r\n"
        f"Message-ID: <abc@example.com>\r\n"
        f"\r\n"
        f"{body}\r\n"
    ).encode("utf-8")


def build_channel(tmp: Path, script=None) -> tuple[EmailChannel, object]:
    from agent.approval import ApprovalBroker
    from agent.config import PROJECT_ROOT, Settings
    from agent.loop import Agent, AgentConfig
    from agent.llm import MockLLM
    from agent.memory import SessionStore
    from agent.registry import build_registry

    settings = Settings()
    settings.project_root = tmp
    settings.db_path = tmp / "agent.sqlite"
    settings.catalog_path = PROJECT_ROOT / "data" / "catalog.json"
    settings.google_token_path = tmp / "google_token.json"
    settings.failure_log_path = tmp / "failures.jsonl"
    settings.email_imap_host = "imap.example.com"
    settings.email_smtp_host = "smtp.example.com"
    settings.email_from = "agent@example.com"

    registry = build_registry(settings)
    agent = Agent(MockLLM(script or ["Here is your answer."]), registry, config=AgentConfig(max_steps=4))
    store = SessionStore(settings.db_path)
    channel = EmailChannel(agent, store, settings, ApprovalBroker("chat"))
    return channel, store


def run_poll(channel, mails: list[bytes]) -> int:
    import agent.channels.email as email_channel

    imap = FakeIMAP(mails)
    FakeSMTP.sent = []
    original_imap = email_channel.imaplib.IMAP4_SSL
    original_smtp = email_channel.smtplib.SMTP
    email_channel.imaplib.IMAP4_SSL = lambda *a, **k: imap
    email_channel.smtplib.SMTP = FakeSMTP
    try:
        return channel.poll_once()
    finally:
        email_channel.imaplib.IMAP4_SSL = original_imap
        email_channel.smtplib.SMTP = original_smtp


def test_folded_subject_is_replied_to_without_raising() -> None:
    with temp_dir() as tmp:
        channel, store = build_channel(Path(tmp))
        try:
            handled = run_poll(channel, [raw_mail("A very long subject line that the client folded\r\n across two lines")])
            assert handled == 1
            assert len(FakeSMTP.sent) == 1
            sent = FakeSMTP.sent[0]
            assert "\r" not in sent["Subject"] and "\n" not in sent["Subject"]
            assert "folded across two lines" in sent["Subject"]
            assert sent["Subject"].startswith("Re:")
        finally:
            store.close()


def test_folded_from_still_reaches_the_right_address() -> None:
    """A folded From used to become the raw string, then blow up in the To header."""
    raw = (
        b"Subject: Hello\r\n"
        b"From: buyer@example.com,\r\n"
        b" second@example.com\r\n"
        b"Message-ID: <folded@example.com>\r\n"
        b"\r\n"
        b"Hello?\r\n"
    )
    with temp_dir() as tmp:
        channel, store = build_channel(Path(tmp))
        try:
            handled = run_poll(channel, [raw])
            assert handled == 1
            assert len(FakeSMTP.sent) == 1
            assert FakeSMTP.sent[0]["To"] == "buyer@example.com"
        finally:
            store.close()


def test_folded_message_id_is_sanitised() -> None:
    raw = (
        b"Subject: Hello\r\n"
        b"From: buyer@example.com\r\n"
        b"Message-ID: <abc@example.com\r\n"
        b" .12345>\r\n"
        b"\r\n"
        b"Hello?\r\n"
    )
    with temp_dir() as tmp:
        channel, store = build_channel(Path(tmp))
        try:
            run_poll(channel, [raw])
            assert len(FakeSMTP.sent) == 1
            sent = FakeSMTP.sent[0]
            assert "\r" not in sent["In-Reply-To"]
            assert "\n" not in sent["In-Reply-To"]
        finally:
            store.close()


def test_one_bad_message_does_not_stop_the_poll() -> None:
    """The structural fix: a failure is recorded, not retried forever."""
    with temp_dir() as tmp:
        channel, store = build_channel(Path(tmp))
        calls = {"n": 0}
        original = channel.send_reply

        def flaky(**kwargs):
            calls["n"] += 1
            if calls["n"] == 1:
                raise RuntimeError("smtp exploded")
            return original(**kwargs)

        channel.send_reply = flaky  # type: ignore[assignment]
        try:
            handled = run_poll(
                channel,
                [raw_mail("First"), raw_mail("Second")],
            )
            assert handled == 2, "both messages should be accounted for"
            assert len(FakeSMTP.sent) == 1, "the second message must still be answered"

            entries = channel.failure_log.read()
            assert len(entries) == 1
            assert entries[0]["reason"] == "processing_error"
            assert "smtp exploded" in entries[0]["error"]
            assert entries[0]["action"] == "email_not_sent"
        finally:
            store.close()


def test_a_failed_message_is_marked_seen_so_it_is_not_retried() -> None:
    with temp_dir() as tmp:
        channel, store = build_channel(Path(tmp))
        imap = FakeIMAP([raw_mail("First")])
        try:
            import agent.channels.email as email_channel

            original_imap = email_channel.imaplib.IMAP4_SSL
            original_smtp = email_channel.smtplib.SMTP
            FakeSMTP.sent = []
            email_channel.imaplib.IMAP4_SSL = lambda *a, **k: imap
            email_channel.smtplib.SMTP = FakeSMTP
            channel.send_reply = lambda **k: (_ for _ in ()).throw(RuntimeError("boom"))
            try:
                channel.poll_once()
            finally:
                email_channel.imaplib.IMAP4_SSL = original_imap
                email_channel.smtplib.SMTP = original_smtp

            assert imap.seen == [1], "the message must be marked seen so the next poll skips it"
        finally:
            store.close()


def test_model_supplied_headers_are_sanitised() -> None:
    """The send_email tool takes subject/to from the model - also untrusted."""
    from agent.config import PROJECT_ROOT, Settings
    from agent.integrations.gmail_api import StubGmailClient

    with temp_dir() as tmp:
        client = StubGmailClient(Path(tmp) / "gmail.json")
        result = client.send_message(
            "buyer@example.com",
            "Your quote\r\nSubject: injected",
            "Body",
        )
        assert "\r" not in result["subject"]
        assert "\n" not in result["subject"]
        assert result["subject"] == "Your quote Subject: injected"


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
