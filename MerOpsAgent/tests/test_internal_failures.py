"""Tests for the rule that internal failures never reach a customer.

The contract:

- a tool that fails for a reason on our side stops the turn,
- the customer gets no reply (and never a description of the failure),
- the support address is told instead,
- and a reply that talks about approvals, permissions or APIs is withheld
  even when the model wrote it.

    python tests/test_internal_failures.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from helpers import temp_dir  # noqa: E402

from agent.approval import ApprovalBroker  # noqa: E402
from agent.channels.base import Inbound  # noqa: E402
from agent.channels.email import EmailChannel, _new_text  # noqa: E402
from agent.config import PROJECT_ROOT, Settings  # noqa: E402
from agent.llm import MockLLM  # noqa: E402
from agent.loop import Agent, AgentConfig  # noqa: E402
from agent.memory import SessionStore  # noqa: E402
from agent.registry import build_registry  # noqa: E402
from agent.support import REPLY_BLOCKED, TOOL_ERROR, SupportNotifier, SupportSender  # noqa: E402
from agent.toolfailures import BUSINESS, INTERNAL, REPAIRABLE, classify  # noqa: E402
from agent.validation import find_leak, validate_reply  # noqa: E402


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


class FakeSender(SupportSender):
    """Records what would have been sent to the support address."""

    name = "fake"

    def __init__(self) -> None:
        self.sent: list[dict[str, str]] = []

    def send(self, to: str, subject: str, body: str) -> dict[str, str]:
        self.sent.append({"to": to, "subject": subject, "body": body})
        return {"to": to, "subject": subject, "backend": "fake"}


def make_settings(tmp: Path, **overrides) -> Settings:
    settings = Settings()
    settings.project_root = tmp
    settings.db_path = tmp / "agent.sqlite"
    settings.failure_log_path = tmp / "failures.jsonl"
    settings.catalog_path = PROJECT_ROOT / "data" / "catalog.json"
    settings.google_token_path = tmp / "google.json"
    settings.support_email = "support@example.org"
    settings.company_name = "MerOps Company"
    settings.support_rate_limit_seconds = 0
    for key, value in overrides.items():
        setattr(settings, key, value)
    return settings


def build(tmp: Path, script=None, *, settings=None, notifier=None, allow_stub=True):
    settings = settings or make_settings(tmp)
    settings.allow_stub_backend = allow_stub
    registry = build_registry(settings)
    llm = MockLLM(script or [])
    agent = Agent(
        llm,
        registry,
        config=AgentConfig(max_steps=6),
        notifier=notifier,
    )
    return agent, registry, settings


# ---------------------------------------------------------------------------
# classification
# ---------------------------------------------------------------------------


def test_classification_sorts_failures_by_whose_fault_they_are() -> None:
    """Only our own failures are hidden from the customer."""
    repairable = classify("search_products", "invalid arguments for 'search_products': limit")
    business = classify("create_booking", "slot_conflict")
    internal = classify("create_booking", "the user declined this action")

    assert repairable is not None and repairable.kind == REPAIRABLE
    assert business is not None and business.kind == BUSINESS
    assert internal is not None and internal.kind == INTERNAL
    assert internal.category == "approval"


def test_classification_of_a_permission_failure_is_internal() -> None:
    failure = classify("create_booking", "HTTP 403 for https://calendar: access denied")
    assert failure is not None
    assert failure.kind == INTERNAL
    assert failure.category in {"permission", "api"}


def test_a_missing_credential_file_is_our_problem_not_the_customers() -> None:
    """'not found' must not turn a broken system into the customer's business."""
    failure = classify("check_availability", "the credential file was not found")
    assert failure is not None
    assert failure.kind == INTERNAL


def test_a_missing_product_is_the_customers_business() -> None:
    failure = classify("get_product", "product not found")
    assert failure is not None
    assert failure.kind == BUSINESS


# ---------------------------------------------------------------------------
# the turn stops, the customer hears nothing, support is told
# ---------------------------------------------------------------------------


def test_an_internal_tool_failure_stops_the_turn_and_withholds_the_reply() -> None:
    with temp_dir() as tmp:
        sender = FakeSender()
        settings = make_settings(tmp)
        notifier = SupportNotifier(settings, [sender], rate_limit_seconds=0)

        # The model tries to book, the booking is refused by the policy.
        agent, _, _ = build(
            tmp,
            script=[
                {"tool": "create_booking", "args": {"title": "Demo", "date": "2026-03-04", "start_time": "10:00"}},
                "The booking was rejected on my side.",
            ],
            settings=settings,
            notifier=notifier,
        )
        agent.confirm_fn = lambda tool, args, text: False

        result = agent.run("book me a slot on 2026-03-04 at 10:00")

        assert result.stopped_reason == "tool_error"
        assert result.output == "", "no reply may reach the customer"
        assert result.internal_failures
        assert result.internal_failures[0]["tool"] == "create_booking"

        # The support address was told.
        assert sender.sent, "the failure must be reported to support"
        report = sender.sent[0]
        assert report["subject"] == "Issue MerOps Company"
        assert "create_booking" in report["body"]


def test_the_model_never_gets_to_explain_the_refusal() -> None:
    """The loop stops before the model writes its excuse."""
    with temp_dir() as tmp:
        settings = make_settings(tmp)
        agent, _, _ = build(
            tmp,
            script=[
                {"tool": "create_booking", "args": {"title": "Demo", "date": "2026-03-04", "start_time": "10:00"}},
                "The calendar invitation came back rejected on my side.",
            ],
            settings=settings,
        )
        agent.confirm_fn = lambda tool, args, text: False

        result = agent.run("book me a slot")

        assert result.output == ""
        assert result.steps == 1, "the loop must stop at the failure"
        assert len(agent.llm.calls) == 1, "the model must not be asked again"


def test_a_reply_that_mentions_internal_state_is_withheld() -> None:
    with temp_dir() as tmp:
        sender = FakeSender()
        settings = make_settings(tmp)
        notifier = SupportNotifier(settings, [sender], rate_limit_seconds=0)

        agent, _, _ = build(
            tmp,
            script=["I could not create the booking - the request was rejected by the API."],
            settings=settings,
            notifier=notifier,
        )
        result = agent.run("book me a slot")

        assert result.stopped_reason == "blocked_reply"
        assert result.output == ""
        assert sender.sent, "the withheld reply must be reported"
        assert REPLY_BLOCKED in sender.sent[0]["body"]


def test_a_business_failure_does_not_silence_the_agent() -> None:
    """A slot that is taken is the customer's business, not ours."""
    with temp_dir() as tmp:
        settings = make_settings(tmp)
        agent, _, _ = build(
            tmp,
            script=[
                {"tool": "create_booking", "args": {"title": "Demo", "date": "2026-03-04", "start_time": "10:00"}},
                "That slot is already taken - would another time suit you?",
            ],
            settings=settings,
        )
        # Take the slot first, so the booking below runs into a conflict.
        create = agent.registry.get("create_booking")
        assert create is not None
        create.fn(title="Taken", date="2026-03-04", start_time="10:00", duration_minutes=30)

        result = agent.run("book me a slot on 2026-03-04 at 10:00")
        # The conflict is data, not a failure: the agent may say so.
        assert result.stopped_reason == "completed"
        assert result.output.startswith("That slot is already taken")


def test_a_repairable_failure_lets_the_agent_carry_on() -> None:
    """The model called the tool wrong; it may fix that itself."""
    with temp_dir() as tmp:
        settings = make_settings(tmp)
        agent, _, _ = build(
            tmp,
            script=[
                {"tool": "search_products", "args": {"limit": "many"}},
                "Here is the catalog.",
            ],
            settings=settings,
        )
        result = agent.run("show me the catalog")
        assert result.stopped_reason == "completed"
        assert result.output == "Here is the catalog."


# ---------------------------------------------------------------------------
# the leak guard
# ---------------------------------------------------------------------------


def test_the_leak_guard_catches_the_wording_that_caused_the_incident() -> None:
    assert find_leak("the calendar invitation came back rejected on my side")
    assert find_leak("I do not have permission to write to the calendar")
    assert find_leak("the API rejected the request")
    assert find_leak("the tool call needs your approval")
    assert find_leak("") == ""
    assert find_leak("The Meridian Espresso Machine E1 costs 1299 CAD.") == ""


def test_the_leak_guard_catches_the_agent_talking_about_its_own_tools() -> None:
    assert find_leak("I could not run create_booking")
    assert find_leak("the send_email tool failed")
    assert find_leak("I did not check the calendar")


def test_the_leak_guard_leaves_ordinary_replies_alone() -> None:
    for reply in (
        "Which product would you like to see?",
        "Your booking is confirmed for Monday at 16:00 Eastern Time.",
        "The Meridian Espresso Machine E1 costs 1299 CAD.",
        "That slot is already taken - would 17:00 suit you?",
        "I have sent the catalogue to your email address.",
    ):
        assert find_leak(reply) == "", f"{reply!r} should not be treated as a leak"


def test_the_leak_guard_only_catches_failures_that_touch_our_systems() -> None:
    """A plain sentence about anything else is not internal state."""
    for reply in (
        "I could not make Tuesday work - would Wednesday suit you?",
        "I could not find that product in the catalogue.",
        "I was not able to answer that properly.",
        "We could not work out the VAT on that order.",
    ):
        assert find_leak(reply) == "", f"{reply!r} should not be treated as a leak"

    # But the same sentence about a booking is our machinery.
    assert find_leak("I could not make the booking for Tuesday")
    assert find_leak("I was not able to check the calendar")


def test_validation_rejects_a_reply_that_leaks() -> None:
    class Result:
        output = "The booking was declined by the approval policy."
        stopped_reason = "completed"
        error = ""

    verdict = validate_reply(Result())
    assert verdict.ok is False
    assert verdict.reason == "internal_state_leak"


def test_the_fallback_message_does_not_trip_the_leak_guard() -> None:
    """The sentence the agent falls back to must survive its own guard."""
    from agent.validation import USER_FACING

    for reason, message in USER_FACING.items():
        assert find_leak(message) == "", f"{reason}: {message!r} would be withheld"


# ---------------------------------------------------------------------------
# the channel: nothing is sent to the customer
# ---------------------------------------------------------------------------


def test_the_email_channel_sends_nothing_when_the_turn_failed() -> None:
    with temp_dir() as tmp:
        settings = make_settings(tmp)
        sender = FakeSender()
        notifier = SupportNotifier(settings, [sender], rate_limit_seconds=0)

        agent, _, _ = build(
            tmp,
            script=["The calendar invitation came back rejected on my side."],
            settings=settings,
            notifier=notifier,
        )
        store = SessionStore(settings.db_path)
        channel = EmailChannel(agent, store, settings, ApprovalBroker("request"), notifier=notifier)

        sent: list[dict] = []
        channel.send_reply = lambda **kwargs: sent.append(kwargs)  # type: ignore[assignment]

        turn = channel.turn(
            Inbound(
                text="Book me a slot on Monday",
                user_id="buyer@example.com",
                channel="email",
                metadata={"new_text": "Book me a slot on Monday"},
            )
        )
        store.close()

        assert turn.ok is False
        assert not sent, "no reply may be sent to the customer"
        assert sender.sent, "the failure must be reported to support"


# ---------------------------------------------------------------------------
# approval: the customer's own words decide
# ---------------------------------------------------------------------------


def test_the_request_mode_runs_a_tool_the_customer_asked_for() -> None:
    with temp_dir() as tmp:
        broker = ApprovalBroker("request")
        decision = broker.decide(
            "create_booking",
            {"title": "Demo"},
            user_text="Let's book a slot for next Monday at 4pm please",
        )
        assert decision.approved is True


def test_the_request_mode_refuses_a_tool_nobody_asked_for() -> None:
    with temp_dir() as tmp:
        broker = ApprovalBroker("request")
        decision = broker.decide(
            "create_booking",
            {"title": "Demo"},
            user_text="What do you sell?",
        )
        assert decision.approved is False
        # Nothing is broken, so this is not silenced and support is not told.
        failure = classify("create_booking", decision.reason)
        assert failure is not None
        assert failure.kind == REPAIRABLE


def test_an_action_nobody_asked_for_does_not_silence_the_turn() -> None:
    with temp_dir() as tmp:
        settings = make_settings(tmp)
        agent, _, _ = build(
            tmp,
            script=[
                {"tool": "create_booking", "args": {"title": "Demo", "date": "2026-03-04", "start_time": "10:00"}},
                "Here is the information you asked for.",
            ],
            settings=settings,
        )
        broker = ApprovalBroker("request")

        def confirm(tool, args, text):
            decision = broker.decide(tool.name, args, user_text=text)
            return decision.approved, decision.reason

        agent.confirm_fn = confirm

        result = agent.run("What do you sell?")
        assert result.stopped_reason == "completed"
        assert result.output == "Here is the information you asked for."


def test_a_refusal_word_inside_another_word_does_not_veto_a_confirmation() -> None:
    """'no' inside 'notes' used to veto every confirmation in a mail."""
    from agent.approval import _mentions_confirmation

    assert _mentions_confirmation("yes, notes attached, please book it") is True
    assert _mentions_confirmation("no, do not book it") is False


def test_the_quoted_thread_cannot_authorise_a_booking() -> None:
    """Only the customer's own words count, never the quoted reply."""
    from agent.approval import _mentions_request

    mail = (
        "Thanks.\n"
        "\n"
        "> Please book me a slot on Monday\n"
        "> -- previous mail from the agent\n"
    )
    assert _new_text(mail).strip() == "Thanks."
    assert _mentions_request("create_booking", _new_text(mail)) is False


def test_the_new_text_keeps_what_the_customer_wrote() -> None:
    mail = (
        "Hi,\n"
        "Let's book a slot for next Monday at 4pm.\n"
        "\n"
        "On Mon, 14 Dec 2026 at 10:00, Omer Yentur wrote:\n"
        "> Are you free on Monday?\n"
    )
    new_text = _new_text(mail)
    assert "Let's book a slot" in new_text
    assert "Are you free" not in new_text


# ---------------------------------------------------------------------------
# the stub backend cannot pretend to be a calendar
# ---------------------------------------------------------------------------


def test_a_booking_needs_the_real_calendar() -> None:
    """Without a linked account there is no calendar to book into."""
    with temp_dir() as tmp:
        settings = make_settings(tmp, allow_stub_backend=False)
        registry = build_registry(settings)
        tool = registry.get("create_booking")
        assert tool is not None
        try:
            tool.fn(
                title="Demo",
                date="2026-03-04",
                start_time="10:00",
                attendee_email="buyer@example.com",
            )
        except Exception as exc:  # noqa: BLE001
            assert "not connected" in str(exc)
        else:
            raise AssertionError("a booking on the stub calendar must not succeed")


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
