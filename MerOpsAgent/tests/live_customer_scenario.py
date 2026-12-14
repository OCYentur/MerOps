"""Live scenario: a new customer reaches the agent by email.

The agent is *running* (the email channel polls in a background thread), a
fake customer named Test Customer1 sends an email stating their name and
asking for product information, and the agent must:

  1. acknowledge the email,
  2. create the customer in the database with the captured details,
  3. reply with suitable product information.

    python tests/live_customer_scenario.py
"""

from __future__ import annotations

import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import agent.channels.email as email_channel  # noqa: E402
from agent.approval import ApprovalBroker  # noqa: E402
from agent.channels.email import EmailChannel  # noqa: E402
from agent.config import load_settings  # noqa: E402
from agent.customers import CustomerStore  # noqa: E402
from agent.llm import ChatLLM  # noqa: E402
from agent.loop import Agent, AgentConfig  # noqa: E402
from agent.memory import SessionStore  # noqa: E402
from agent.prompts import EMAIL_CHANNEL_RULES, build_system_prompt  # noqa: E402
from agent.registry import build_registry  # noqa: E402

CUSTOMER_NAME = "Test Customer1"
CUSTOMER_EMAIL = "test.customer1@example.com"

INCOMING_EMAIL = (
    "Subject: Product information request\r\n"
    f"From: {CUSTOMER_NAME} <{CUSTOMER_EMAIL}>\r\n"
    "To: support@merops.example\r\n"
    "Message-ID: <test-customer1-001@example.com>\r\n"
    "\r\n"
    "Hello,\r\n"
    "\r\n"
    f"My name is {CUSTOMER_NAME}. Could you please send me information about your\r\n"
    "espresso machines - what you sell, what they cost, and whether they are in\r\n"
    "stock? I would also like to know about a demonstration.\r\n"
    "\r\n"
    "Kind regards,\r\n"
    f"{CUSTOMER_NAME}\r\n"
).encode("utf-8")


class FakeIMAP:
    """A mailbox with one unread message that disappears once it is read."""

    def __init__(self, messages: list[bytes]) -> None:
        self.messages = list(messages)
        self.seen: list[int] = []

    def login(self, *a):
        return None

    def select(self, folder):
        return "OK", [b""]

    def search(self, *_a):
        unread = [str(i + 1).encode() for i in range(len(self.messages)) if i not in self.seen]
        return "OK", [b" ".join(unread)]

    def fetch(self, number, spec):
        index = int(number) - 1
        return "OK", [(b"1 (BODY[])", self.messages[index])]

    def store(self, number, cmd, flags):
        index = int(number) - 1
        if index not in self.seen:
            self.seen.append(index)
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
        FakeSMTP.sent.append(
            {
                "to": message.get("To"),
                "subject": message.get("Subject"),
                "body": message.get_content(),
            }
        )


def main() -> int:
    settings = load_settings()
    if not settings.llm_api_key:
        print("LLM_API_KEY is not set - cannot run the live scenario")
        return 1

    settings.email_imap_host = "imap.example.com"
    settings.email_smtp_host = "smtp.example.com"
    settings.email_from = "support@merops.example"
    settings.email_poll_seconds = 2

    customers = CustomerStore(settings.db_path)

    # Start from a clean slate so the scenario demonstrates the creation.
    existing = customers.find_by_email(CUSTOMER_EMAIL)
    if existing is not None:
        customers.delete(existing.id)
        print(f"[setup] removed the previous record for {CUSTOMER_EMAIL}\n")

    registry = build_registry(settings, customers=customers)
    llm = ChatLLM(
        api_key=settings.llm_api_key,
        base_url=settings.llm_base_url,
        model=settings.llm_model,
        timeout=settings.llm_timeout,
    )
    agent = Agent(
        llm,
        registry,
        system_prompt=build_system_prompt(EMAIL_CHANNEL_RULES),
        config=AgentConfig(max_steps=settings.max_steps),
    )

    def trace(event: str, payload: dict) -> None:
        if event == "tool_call":
            print(f"  [tool] {payload['tool']} {str(payload['arguments'])[:100]}")
        elif event == "tool_error":
            print(f"  [tool-error] {payload['tool']}: {str(payload['error'])[:120]}")
        elif event == "llm_error":
            print(f"  [llm-error] {payload['error'][:160]}")

    agent.tracer = trace
    store = SessionStore(settings.db_path)
    channel = EmailChannel(agent, store, settings, ApprovalBroker("chat"))

    imap = FakeIMAP([INCOMING_EMAIL])
    FakeSMTP.sent = []

    original_imap = email_channel.imaplib.IMAP4_SSL
    original_smtp = email_channel.smtplib.SMTP
    email_channel.imaplib.IMAP4_SSL = lambda *a, **k: imap
    email_channel.smtplib.SMTP = FakeSMTP

    print("=" * 72)
    print(f"Incoming email for {CUSTOMER_EMAIL}:")
    print("-" * 72)
    print(INCOMING_EMAIL.decode("utf-8").strip())
    print("=" * 72)
    print("[agent] starting the email channel (the agent is now running)\n")

    stop = threading.Event()

    def poller() -> None:
        while not stop.is_set():
            try:
                channel.poll_once()
            except Exception as exc:  # noqa: BLE001
                print(f"[email] poll failed: {exc}")
            time.sleep(1)

    thread = threading.Thread(target=poller, daemon=True)
    thread.start()

    deadline = time.time() + 180
    while time.time() < deadline and not FakeSMTP.sent:
        time.sleep(1)

    stop.set()
    thread.join(timeout=10)

    try:
        email_channel.imaplib.IMAP4_SSL = original_imap
        email_channel.smtplib.SMTP = original_smtp
    finally:
        pass

    # ---- results -------------------------------------------------------
    print("\n" + "=" * 72)
    print("REPLY SENT BY THE AGENT")
    print("-" * 72)
    if not FakeSMTP.sent:
        print("(none - the agent did not reply)")
    for sent in FakeSMTP.sent:
        print(f"to      : {sent['to']}")
        print(f"subject : {sent['subject']}")
        print("body    :")
        for line in sent["body"].splitlines():
            print(f"  {line}")

    print("\n" + "=" * 72)
    print("CUSTOMER RECORD IN THE DATABASE")
    print("-" * 72)
    customer = customers.find_by_email(CUSTOMER_EMAIL)
    if customer is None:
        print("(none - the customer was not created)")
    else:
        for key, value in customer.to_dict().items():
            print(f"{key:<22}: {value}")
        print(f"{'identities':<22}: {customers.identities(customer.id)}")

    sessions = store.sessions_for_customer(customer.id) if customer else []
    print(f"{'sessions':<22}: {sessions}")
    print(f"database                : {settings.db_path}")
    print("=" * 72)

    # ---- assertions ----------------------------------------------------
    problems: list[str] = []
    if not FakeSMTP.sent:
        problems.append("the agent did not reply")
    else:
        reply = FakeSMTP.sent[0]["body"].lower()
        if "test" not in reply and "customer1" not in reply:
            problems.append("the reply does not acknowledge the customer by name")
        if not any(word in reply for word in ("espresso", "meridian", "e1", "e2")):
            problems.append("the reply contains no product information")
    if customer is None:
        problems.append("no customer record was created")
    else:
        if customer.first_name.lower() != "test":
            problems.append(f"first_name is {customer.first_name!r}, expected 'Test'")
        if customer.last_name.lower() != "customer1":
            problems.append(f"last_name is {customer.last_name!r}, expected 'Customer1'")
        if customer.email.lower() != CUSTOMER_EMAIL:
            problems.append(f"email is {customer.email!r}")
        if customer.preferred_method != "email":
            problems.append(f"preferred_method is {customer.preferred_method!r}, expected 'email'")
    if not sessions:
        problems.append("the session was not linked to the customer")

    if problems:
        print("\nSCENARIO FAILED:")
        for problem in problems:
            print(f"  - {problem}")
        return 1

    print("\nSCENARIO PASSED: the customer was created and a suitable reply was sent.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
