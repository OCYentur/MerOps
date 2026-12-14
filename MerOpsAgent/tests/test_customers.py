"""Tests for the customer database and the customer tools."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from helpers import temp_dir  # noqa: E402

from agent.context import TurnContext, reset_turn_context, set_turn_context  # noqa: E402
from agent.customers import (  # noqa: E402
    CustomerStore,
    method_for_channel,
)
from agent.registry import build_registry  # noqa: E402
from agent.tools import ToolCall  # noqa: E402


# ---------------------------------------------------------------------------
# the store
# ---------------------------------------------------------------------------


def test_method_follows_the_first_channel() -> None:
    assert method_for_channel("email") == "email"
    assert method_for_channel("sms") == "sms"
    assert method_for_channel("phone") == "phone_call"
    assert method_for_channel("whatsapp") == "social_media"
    assert method_for_channel("instagram") == "social_media"
    assert method_for_channel("slack") == "slack"
    assert method_for_channel("web") == "web_chat"
    assert method_for_channel("carrier-pigeon") == "carrier-pigeon"


def test_upsert_creates_a_customer_with_the_first_channel_method() -> None:
    with temp_dir() as tmp:
        store = CustomerStore(tmp / "c.sqlite")
        customer, created = store.upsert(channel="email", external_id="a@b.com")
        assert created is True
        assert customer.preferred_method == "email"
        assert customer.email == "a@b.com"
        assert customer.channel == "email"


def test_preferred_method_is_fixed_at_first_contact() -> None:
    with temp_dir() as tmp:
        store = CustomerStore(tmp / "c.sqlite")
        # The customer gave us their phone number over email...
        store.upsert(channel="email", external_id="a@b.com", phone="+31 6 1234 5678")
        # ...and later messaged us from that number.
        customer, created = store.upsert(channel="sms", external_id="+31612345678")
        assert created is False
        assert customer.preferred_method == "email"
        identities = store.identities(customer.id)
        assert len(identities) == 2
        assert {i["channel"] for i in identities} == {"email", "sms"}


def test_an_unknown_contact_is_a_new_customer() -> None:
    with temp_dir() as tmp:
        store = CustomerStore(tmp / "c.sqlite")
        store.upsert(channel="email", external_id="a@b.com")
        other, created = store.upsert(channel="sms", external_id="+31699999999")
        assert created is True
        assert other.preferred_method == "sms"
        assert store.count() == 2


def test_same_person_through_two_channels_is_one_customer() -> None:
    with temp_dir() as tmp:
        store = CustomerStore(tmp / "c.sqlite")
        first, _ = store.upsert(channel="email", external_id="a@b.com")
        second, created = store.upsert(channel="sms", external_id="a@b.com")
        assert created is False
        assert second.id == first.id


def test_known_fields_are_never_overwritten_with_empty_values() -> None:
    with temp_dir() as tmp:
        store = CustomerStore(tmp / "c.sqlite")
        store.upsert(
            channel="email",
            external_id="a@b.com",
            first_name="Dana",
            last_name="Buyer",
            phone="+31 6 1234 5678",
        )
        customer, _ = store.upsert(channel="email", external_id="a@b.com")
        assert customer.first_name == "Dana"
        assert customer.last_name == "Buyer"
        assert customer.phone == "+31612345678"


def test_new_values_are_merged_in() -> None:
    with temp_dir() as tmp:
        store = CustomerStore(tmp / "c.sqlite")
        store.upsert(channel="email", external_id="a@b.com")
        customer, _ = store.upsert(
            channel="email", external_id="a@b.com", first_name="Dana", social_profile="@dana"
        )
        assert customer.first_name == "Dana"
        assert customer.social_profile == "@dana"
        assert customer.full_name == "Dana"


def test_phone_numbers_are_normalised_for_matching() -> None:
    with temp_dir() as tmp:
        store = CustomerStore(tmp / "c.sqlite")
        store.upsert(channel="email", external_id="a@b.com", phone="+31 6 1234 5678")
        found = store.find_by_phone("+31612345678")
        assert found is not None
        assert found.email == "a@b.com"


def test_customer_lookup_by_email() -> None:
    with temp_dir() as tmp:
        store = CustomerStore(tmp / "c.sqlite")
        store.upsert(channel="email", external_id="A@B.com")
        assert store.find_by_email("a@b.com") is not None
        assert store.find_by_email("nobody@b.com") is None


# ---------------------------------------------------------------------------
# the tools
# ---------------------------------------------------------------------------


def test_customer_tools_use_the_turn_context() -> None:
    with temp_dir() as tmp:
        settings_path = tmp / "c.sqlite"
        store = CustomerStore(settings_path)
        registry = build_registry(customers=store)

        token = set_turn_context(
            TurnContext(channel="email", external_id="buyer@example.com")
        )
        try:
            envelope = registry.dispatch(
                ToolCall(
                    id="c1",
                    name="save_customer",
                    arguments={"first_name": "Test", "last_name": "Customer1"},
                )
            )
            assert envelope.ok, envelope.error
            assert envelope.data["created"] is True
            assert envelope.data["customer"]["first_name"] == "Test"
            assert envelope.data["customer"]["last_name"] == "Customer1"
            assert envelope.data["customer"]["preferred_method"] == "email"

            found = registry.dispatch(ToolCall(id="c2", name="get_customer", arguments={}))
            assert found.ok
            assert found.data["found"] is True
            assert found.data["customer"]["full_name"] == "Test Customer1"
        finally:
            reset_turn_context(token)


def test_customer_tools_refuse_without_an_identity() -> None:
    with temp_dir() as tmp:
        store = CustomerStore(tmp / "c.sqlite")
        registry = build_registry(customers=store)
        envelope = registry.dispatch(
            ToolCall(id="c1", name="save_customer", arguments={"first_name": "Nobody"})
        )
        assert envelope.ok is True  # the tool ran and reported the problem
        assert envelope.data["ok"] is False


def test_every_turn_records_a_customer_even_without_the_model_asking() -> None:
    """The record is created by the channel, not by the model."""
    from agent.approval import ApprovalBroker
    from agent.channels.base import Inbound
    from agent.channels.email import EmailChannel
    from agent.config import PROJECT_ROOT, Settings
    from agent.loop import Agent, AgentConfig
    from agent.llm import MockLLM
    from agent.memory import SessionStore

    with temp_dir() as tmp:
        settings = Settings()
        settings.project_root = tmp
        settings.db_path = tmp / "agent.sqlite"
        settings.catalog_path = PROJECT_ROOT / "data" / "catalog.json"
        settings.google_token_path = tmp / "g.json"
        settings.failure_log_path = tmp / "f.jsonl"

        registry = build_registry(settings)
        agent = Agent(MockLLM(["Hello there."]), registry, config=AgentConfig(max_steps=4))
        store = SessionStore(settings.db_path)
        channel = EmailChannel(agent, store, settings, ApprovalBroker("auto"))

        turn = channel.turn(
            Inbound(text="Hi, my name is Test Customer1", user_id="buyer@example.com")
        )
        assert turn.ok is True
        assert turn.customer is not None
        assert turn.customer.email == "buyer@example.com"
        assert turn.customer.preferred_method == "email"

        # The session is linked to the customer.
        assert store.sessions_for_customer(turn.customer.id) == ["email:buyer@example.com"]


def test_timezone_abbreviations_resolve_to_a_real_zone() -> None:
    """'EDT' in a config file must not silently fall back to UTC."""
    from agent.timeutil import resolve_timezone_name, zone

    assert resolve_timezone_name("EDT") == "America/Toronto"
    assert resolve_timezone_name("ET") == "America/Toronto"
    assert resolve_timezone_name("EST") == "America/Toronto"
    assert resolve_timezone_name("CET") == "Europe/Paris"
    assert resolve_timezone_name("America/Toronto") == "America/Toronto"

    # The offset must actually be the local one, not UTC.
    from datetime import datetime

    toronto = zone("EDT")
    moment = datetime(2026, 7, 1, 12, 0, tzinfo=toronto)
    assert moment.utcoffset().total_seconds() != 0

    # An unknown zone must not crash the agent.
    assert zone("Not/AZone") is not None


def test_now_tool_uses_the_configured_zone_and_honours_overrides() -> None:
    """The `now` tool must not fall back to UTC when a zone is asked for."""
    from agent.config import PROJECT_ROOT, Settings

    with temp_dir() as tmp:
        settings = Settings()
        settings.project_root = tmp
        settings.catalog_path = PROJECT_ROOT / "data" / "catalog.json"
        settings.google_token_path = tmp / "g.json"
        settings.timezone = "America/Toronto"

        registry = build_registry(settings)
        now = registry.get("now").fn

        default = now()
        assert default["timezone"] == "America/Toronto"
        assert default["utc_offset"] in {"-0500", "-0400"}

        # An abbreviation resolves to the same zone.
        assert now(timezone_name="ET")["timezone"] == "America/Toronto"

        # Another zone really is different.
        other = now(timezone_name="Europe/Amsterdam")
        assert other["timezone"] == "Europe/Amsterdam"
        assert other["utc_offset"] != default["utc_offset"]

        # A typo falls back to the configured zone rather than to UTC.
        assert now(timezone_name="Not/AZone")["timezone"] == "America/Toronto"


def test_split_display_name_keeps_names_and_drops_handles() -> None:
    """A From header holds a name - but only when it really is one."""
    from agent.customers import split_display_name

    assert split_display_name("Test Customer1") == ("Test", "Customer1")
    assert split_display_name("Mary Jane Watson") == ("Mary Jane", "Watson")
    assert split_display_name("Madonna") == ("Madonna", "")
    assert split_display_name("John Doe (Sales)") == ("John", "Doe")

    # Handles, addresses and departments are not people.
    assert split_display_name("john.doe") == ("", "")
    assert split_display_name("ada@example.com") == ("", "")
    assert split_display_name("24/7 Support") == ("", "")
    assert split_display_name("") == ("", "")


def test_the_email_channel_captures_the_name_from_the_from_header() -> None:
    """The customer states their name in the header; it must not be lost."""
    from agent.approval import ApprovalBroker
    from agent.channels.email import EmailChannel
    from agent.config import PROJECT_ROOT, Settings
    from agent.llm import MockLLM
    from agent.loop import Agent, AgentConfig
    from agent.memory import SessionStore
    from agent.registry import build_registry

    with temp_dir() as tmp:
        settings = Settings()
        settings.project_root = tmp
        settings.db_path = tmp / "agent.sqlite"
        settings.failure_log_path = tmp / "failures.jsonl"
        settings.catalog_path = PROJECT_ROOT / "data" / "catalog.json"
        settings.google_token_path = tmp / "g.json"

        registry = build_registry(settings)
        # A model that never remembers to call save_customer.
        agent = Agent(MockLLM(["Here is our catalog."]), registry, config=AgentConfig(max_steps=2))
        store = SessionStore(settings.db_path)
        channel = EmailChannel(agent, store, settings, ApprovalBroker("auto"))

        channel._capture_display_name(
            "test.customer1@example.com", "Test Customer1 <test.customer1@example.com>"
        )

        customer = channel.customers.find_by_email("test.customer1@example.com")
        assert customer is not None
        assert customer.first_name == "Test"
        assert customer.last_name == "Customer1"
        assert customer.preferred_method == "email"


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
