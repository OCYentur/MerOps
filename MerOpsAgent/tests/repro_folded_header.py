"""Reproduce the email poll failure caused by folded headers."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import agent.channels.email as email_channel  # noqa: E402
from agent.approval import ApprovalBroker  # noqa: E402
from agent.channels.email import EmailChannel  # noqa: E402
from agent.config import PROJECT_ROOT, Settings  # noqa: E402
from agent.loop import Agent, AgentConfig  # noqa: E402
from agent.llm import MockLLM  # noqa: E402
from agent.memory import SessionStore  # noqa: E402
from agent.registry import build_registry  # noqa: E402


class FakeIMAP:
    def __init__(self, messages):
        self.messages = messages
        self.seen = []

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
    sent = []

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
        FakeSMTP.sent.append(message.get("To"))


FOLDED = (
    b"Subject: Request for a quote on the Burr Grinder G5\r\n"
    b" for our new\r\n"
    b" office in Amsterdam\r\n"
    b"From: buyer@example.com\r\n"
    b"To: support@merops.example\r\n"
    b"Message-ID: <folded@example.com>\r\n"
    b"\r\n"
    b"Hello, what does the Burr Grinder G5 cost?\r\n"
)

PLAIN = (
    b"Subject: Simple question\r\n"
    b"From: other@example.com\r\n"
    b"To: support@merops.example\r\n"
    b"Message-ID: <plain@example.com>\r\n"
    b"\r\n"
    b"What do you sell?\r\n"
)


def main() -> int:
    settings = Settings()
    settings.project_root = PROJECT_ROOT
    settings.db_path = Path(tempfile.mkdtemp()) / "a.sqlite"
    settings.catalog_path = PROJECT_ROOT / "data" / "catalog.json"
    settings.google_token_path = Path(tempfile.mkdtemp()) / "g.json"
    settings.failure_log_path = Path(tempfile.mkdtemp()) / "f.jsonl"
    settings.email_imap_host = "imap.example.com"
    settings.email_smtp_host = "smtp.example.com"
    settings.email_from = "agent@example.com"

    registry = build_registry(settings)
    agent = Agent(
        MockLLM(["The Burr Grinder G5 costs 429.00 CAD."] * 10),
        registry,
        config=AgentConfig(max_steps=4),
    )
    store = SessionStore(settings.db_path)
    channel = EmailChannel(agent, store, settings, ApprovalBroker("chat"))

    imap = FakeIMAP([FOLDED, PLAIN])
    FakeSMTP.sent = []
    original_imap = email_channel.imaplib.IMAP4_SSL
    original_smtp = email_channel.smtplib.SMTP
    email_channel.imaplib.IMAP4_SSL = lambda *a, **k: imap
    email_channel.smtplib.SMTP = FakeSMTP
    try:
        channel.poll_once()
        print("poll completed without error")
    except Exception as exc:
        print(f"poll_once raised: {type(exc).__name__}: {exc}")
    finally:
        email_channel.imaplib.IMAP4_SSL = original_imap
        email_channel.smtplib.SMTP = original_smtp

    print(f"emails sent      : {len(FakeSMTP.sent)}")
    print(f"messages marked seen: {imap.seen}")
    print(f"unseen left      : {len(imap.messages) - len(imap.seen)} "
          "(the next poll will not retry them)")
    store.close()
    return 0


if __name__ == "__main__":
    import tempfile

    raise SystemExit(main())
