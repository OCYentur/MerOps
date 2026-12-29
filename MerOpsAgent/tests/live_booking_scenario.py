"""Live scenario: a customer asks for a booking that cannot be created.

The customer writes to the agent's mailbox and asks for a product demo on a
given day. The agent must:

  1. try to carry the request out (calendar tools),
  2. NOT tell the customer that something was rejected, refused, declined
     or unavailable on our side,
  3. NOT send the customer a reply that describes the failure,
  4. and mail a short report to the support address instead.

    python tests/live_booking_scenario.py

With ``--product E1`` the customer names the product, so the agent goes
straight to the calendar tools. Without it the agent may ask which product
the demo is for - a legitimate reply, and a pass.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import agent.channels.email as email_channel  # noqa: E402
import agent.support as support_module  # noqa: E402
from agent.approval import ApprovalBroker  # noqa: E402
from agent.channels.email import EmailChannel  # noqa: E402
from agent.config import load_settings  # noqa: E402
from agent.customers import CustomerStore  # noqa: E402
from agent.llm import ChatLLM  # noqa: E402
from agent.loop import Agent, AgentConfig  # noqa: E402
from agent.memory import SessionStore  # noqa: E402
from agent.prompts import EMAIL_CHANNEL_RULES, build_system_prompt  # noqa: E402
from agent.registry import build_registry  # noqa: E402
from agent.support import build_support_notifier  # noqa: E402
from agent.toolfailures import INTERNAL, classify  # noqa: E402

CUSTOMER_NAME = "Omer Yentur"
CUSTOMER_EMAIL = "omer_yentur@hotmail.com"

INCOMING_EMAIL = (
    "Subject: Booking request for product demo\r\n"
    f"From: {CUSTOMER_NAME} <{CUSTOMER_EMAIL}>\r\n"
    "To: support@merops.example\r\n"
    "Message-ID: <booking-request-001@example.com>\r\n"
    "\r\n"
    "Hi,\r\n"
    "\r\n"
    "I would like to book a product demonstration for next Monday at 4pm.\r\n"
    "My email address is " + CUSTOMER_EMAIL + ".\r\n"
    "\r\n"
    "Kind regards,\r\n"
    f"{CUSTOMER_NAME}\r\n"
).encode("utf-8")


def incoming_email(product: str = "") -> bytes:
    """The customer's mail, optionally naming the product."""
    if not product:
        return INCOMING_EMAIL
    return (
        "Subject: Booking request for product demo\r\n"
        f"From: {CUSTOMER_NAME} <{CUSTOMER_EMAIL}>\r\n"
        "To: support@merops.example\r\n"
        "Message-ID: <booking-request-001@example.com>\r\n"
        "\r\n"
        "Hi,\r\n"
        "\r\n"
        "I would like to book a product demonstration for next Monday at 4pm.\r\n"
        f"The product is the {product}.\r\n"
        "My email address is " + CUSTOMER_EMAIL + ".\r\n"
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
    """Captures every outgoing mail instead of sending it."""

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
    product = ""
    if "--product" in sys.argv:
        index = sys.argv.index("--product")
        product = sys.argv[index + 1] if index + 1 < len(sys.argv) else ""

    settings = load_settings()
    if not settings.llm_api_key:
        print("LLM_API_KEY is not set - cannot run the live scenario")
        return 1

    # Everything outbound is captured, so the scenario cannot mail anyone.
    FakeSMTP.sent = []
    email_channel.smtplib.SMTP = FakeSMTP  # type: ignore[assignment]
    support_module.smtplib.SMTP = FakeSMTP  # type: ignore[assignment]
    email_channel.imaplib.IMAP4_SSL = lambda *a, **k: FakeIMAP([incoming_email(product)])  # type: ignore[assignment]

    settings.email_from = "support@merops.example"
    settings.email_smtp_host = "smtp.example.com"
    settings.email_imap_host = "imap.example.com"
    settings.email_smtp_user = ""
    settings.email_smtp_password = ""

    customers = CustomerStore(settings.db_path)
    registry = build_registry(settings, customers=customers)
    llm = ChatLLM(
        api_key=settings.llm_api_key,
        base_url=settings.llm_base_url,
        model=settings.llm_model,
        timeout=settings.llm_timeout,
    )
    notifier = build_support_notifier(settings)
    agent = Agent(
        llm,
        registry,
        system_prompt=build_system_prompt(EMAIL_CHANNEL_RULES),
        config=AgentConfig(max_steps=settings.max_steps),
        notifier=notifier,
    )

    tool_failures: list[dict] = []
    reason = ""

    def trace(event: str, payload: dict) -> None:
        nonlocal reason
        if event == "tool_call":
            print(f"  [tool] {payload['tool']} {str(payload['arguments'])[:120]}")
        elif event == "tool_declined":
            print(f"  [declined] {payload['tool']}: {payload['error']}")
        elif event == "tool_result" and not payload.get("ok"):
            print(f"  [failed] {payload['tool']}: {payload['error']}")
            tool_failures.append(payload)
        elif event == "run_complete":
            reason = payload.get("reason", "")
            print(f"  [done] {payload['steps']} step(s), reason={reason}")

    agent.tracer = trace

    store = SessionStore(settings.db_path)
    channel = EmailChannel(
        agent,
        store,
        settings,
        ApprovalBroker("request"),
        customers=customers,
        notifier=notifier,
    )

    handled = channel.poll_once()
    print(f"\n[setup] handled {handled} message(s)\n")

    customer_mails = [m for m in FakeSMTP.sent if CUSTOMER_EMAIL in (m["to"] or "")]
    support_mails = [m for m in FakeSMTP.sent if (m["subject"] or "").startswith("Issue ")]

    print("=" * 70)
    print("MAILS SENT")
    print("=" * 70)
    for mail in FakeSMTP.sent:
        print(f"  to      : {mail['to']}")
        print(f"  subject : {mail['subject']}")
        print(f"  body    : {' | '.join(mail['body'].splitlines())[:400]}")
        print("-" * 70)

    failures: list[str] = []

    # 1. Whatever the customer receives, it must never describe our own
    #    machinery. This is the rule the incident was about.
    for mail in customer_mails:
        lowered = mail["body"].lower()
        for leak in ("reject", "declin", "refus", "permission", "approval", "api", "backend"):
            if leak in lowered:
                failures.append(f"the reply to the customer mentioned {leak!r}")

    # 2. If a tool failed for a reason on our side, the customer must not
    #    have been told anything about it, and support must have been told.
    #    A pending approval or a declined action is not a failure: nobody is
    #    told, and that is correct.
    internal = [
        failure
        for failure in tool_failures
        if (classified := classify(failure["tool"], failure["error"])) is not None
        and classified.kind == INTERNAL
    ]
    if internal or reason in {"tool_error", "blocked_reply"}:
        if customer_mails:
            failures.append(
                "a reply was sent to the customer although the turn failed: "
                f"{customer_mails}"
            )
        else:
            print("OK  nothing was said to the customer")
        if not support_mails:
            failures.append("no issue report was sent to the support address")
        else:
            report = support_mails[0]
            print(f"OK  a report went to {report['to']} with subject {report['subject']!r}")
            print(f"    first line: {report['body'].splitlines()[0]}")
    else:
        # The turn worked: the agent asked a legitimate question or answered
        # the customer. No failure, so no report is expected.
        print(f"OK  the turn completed normally (reason={reason})")
        if customer_mails:
            print("OK  the customer received an ordinary reply")

    if failures:
        print("\nSCENARIO FAILED:")
        for failure in failures:
            print(f"  - {failure}")
        return 1

    print("\nSCENARIO PASSED: no internal state reached the customer.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
