"""Live check of the email channel against the real model.

Runs the real agent over a fake IMAP/SMTP pair and shows what happens for
a normal question and for one the agent cannot finish.

    python tests/live_email_check.py
"""

from __future__ import annotations

import sys
from email.message import EmailMessage
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import agent.channels.email as email_channel  # noqa: E402
from agent.approval import ApprovalBroker  # noqa: E402
from agent.channels.email import EmailChannel  # noqa: E402
from agent.config import load_settings  # noqa: E402
from agent.llm import ChatLLM  # noqa: E402
from agent.loop import Agent, AgentConfig  # noqa: E402
from agent.memory import SessionStore  # noqa: E402
from agent.prompts import EMAIL_CHANNEL_RULES, build_system_prompt  # noqa: E402
from agent.registry import build_registry  # noqa: E402


class FakeIMAP:
    def __init__(self, messages):
        self.messages = messages

    def login(self, *a):
        return None

    def select(self, folder):
        return "OK", [b""]

    def search(self, *a):
        return "OK", [b" ".join(str(i + 1).encode() for i in range(len(self.messages)))]

    def fetch(self, number, spec):
        return "OK", [(b"1 (BODY[])", self.messages[int(number) - 1])]

    def store(self, *a):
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
        FakeSMTP.sent.append(
            {"to": message.get("To"), "subject": message.get("Subject"), "body": message.get_content()}
        )


def build_mail(sender: str, subject: str, body: str) -> bytes:
    message = EmailMessage()
    message["From"] = sender
    message["To"] = "support@merops.example"
    message["Subject"] = subject
    message["Message-ID"] = f"<{subject}@example.com>"
    message.set_content(body)
    return message.as_bytes()


def run(channel, mails, max_steps: int):
    imap = FakeIMAP(mails)
    FakeSMTP.sent = []
    original_imap = email_channel.imaplib.IMAP4_SSL
    original_smtp = email_channel.smtplib.SMTP
    email_channel.imaplib.IMAP4_SSL = lambda *a, **k: imap
    email_channel.smtplib.SMTP = FakeSMTP
    try:
        handled = channel.poll_once()
    finally:
        email_channel.imaplib.IMAP4_SSL = original_imap
        email_channel.smtplib.SMTP = original_smtp
    return handled


def main() -> int:
    settings = load_settings()
    if not settings.llm_api_key:
        print("LLM_API_KEY is not set - nothing to check")
        return 1

    settings.email_imap_host = "imap.example.com"
    settings.email_smtp_host = "smtp.example.com"
    settings.email_from = "agent@example.com"

    registry = build_registry(settings)
    llm = ChatLLM(
        api_key=settings.llm_api_key,
        base_url=settings.llm_base_url,
        model=settings.llm_model,
        timeout=settings.llm_timeout,
    )

    for label, max_steps, mails in (
        (
            "1. a normal question (expect one reply)",
            settings.max_steps,
            [build_mail("buyer@example.com", "Price?", "How much does the Burr Grinder G5 cost?")],
        ),
        (
            "2. an automated sender (expect no reply, logged as skipped)",
            settings.max_steps,
            [
                build_mail(
                    "workspace-noreply@google.com",
                    "Workspace update",
                    "Your account has new features.",
                )
            ],
        ),
        (
            "3. a step budget of 1 on a question needing tools (expect no reply, logged as a failure)",
            1,
            [build_mail("buyer@example.com", "Quote?", "What does the Burr Grinder G5 cost?")],
        ),
    ):
        agent = Agent(
            llm,
            registry,
            system_prompt=build_system_prompt(EMAIL_CHANNEL_RULES),
            config=AgentConfig(max_steps=max_steps),
        )
        store = SessionStore(settings.db_path)
        channel = EmailChannel(agent, store, settings, ApprovalBroker("chat"))
        try:
            handled = run(channel, mails, max_steps)
            print(f"\n{label}")
            print(f"   messages handled : {handled}")
            print(f"   emails sent      : {len(FakeSMTP.sent)}")
            for sent in FakeSMTP.sent:
                print(f"     -> {sent['to']} | {sent['subject']}")
                print(f"        {sent['body'][:200]}")
            latest = channel.failure_log.read(limit=1)
            if latest:
                print(f"   log              : {latest[0]['reason']} / {latest[0]['action']}")
                print(f"                      {latest[0]['error'][:140]}")
        finally:
            store.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
