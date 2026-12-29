"""Tests for the support-notification path.

The contract is small and strict:

- a report goes to the configured support address,
- the subject is ``Issue <company name>``,
- the body carries a brief error message,
- and nothing here is allowed to raise: reporting a failure must never
  cause a failure.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from helpers import temp_dir  # noqa: E402

from agent.approval import ApprovalBroker  # noqa: E402
from agent.channels.base import Inbound  # noqa: E402
from agent.channels.cli import CliChannel  # noqa: E402
from agent.config import PROJECT_ROOT, Settings  # noqa: E402
from agent.llm import LLMError, MockLLM  # noqa: E402
from agent.loop import Agent, AgentConfig  # noqa: E402
from agent.memory import SessionStore  # noqa: E402
from agent.registry import build_registry  # noqa: E402
from agent.support import (  # noqa: E402
    AGENT_ERROR,
    CHANNEL_ERROR,
    MODEL_ERROR,
    SupportNotifier,
    SupportSender,
)


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


class FakeSender(SupportSender):
    """Records what would have been sent."""

    name = "fake"

    def __init__(self, *, fail: bool = False) -> None:
        self.fail = fail
        self.sent: list[dict[str, str]] = []

    def send(self, to: str, subject: str, body: str) -> dict[str, str]:
        if self.fail:
            raise RuntimeError("smtp is down")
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


def make_notifier(settings: Settings, sender: FakeSender | None = None) -> SupportNotifier:
    sender = sender or FakeSender()
    return SupportNotifier(settings, [sender], rate_limit_seconds=0)


# ---------------------------------------------------------------------------
# the report itself
# ---------------------------------------------------------------------------


def test_subject_is_issue_and_the_company_name() -> None:
    with temp_dir() as tmp:
        settings = make_settings(tmp)
        notifier = make_notifier(settings)
        assert notifier.subject == "Issue MerOps Company"


def test_body_starts_with_a_brief_error_message() -> None:
    with temp_dir() as tmp:
        settings = make_settings(tmp)
        sender = FakeSender()
        notifier = make_notifier(settings, sender)

        assert notifier.notify("the model provider reports the token plan is exhausted") is True

        report = sender.sent[0]
        assert report["to"] == "support@example.org"
        assert report["subject"] == "Issue MerOps Company"
        assert report["body"].splitlines()[0] == (
            "Error: the model provider reports the token plan is exhausted"
        )


def test_the_brief_error_is_one_line_and_bounded() -> None:
    with temp_dir() as tmp:
        settings = make_settings(tmp)
        sender = FakeSender()
        notifier = make_notifier(settings, sender)

        notifier.notify("line one\nline two\tand a tab" + "x" * 500)

        first = sender.sent[0]["body"].splitlines()[0]
        assert "\n" not in first
        assert len(first) < 320


def test_the_brief_line_is_one_sentence_and_the_full_text_is_kept() -> None:
    with temp_dir() as tmp:
        settings = make_settings(tmp)
        sender = FakeSender()
        notifier = make_notifier(settings, sender)

        long_error = (
            "the model provider reports the token plan is exhausted. "
            "Top up or renew the plan, or point the agent at another provider."
        )
        notifier.notify(long_error)

        body = sender.sent[0]["body"]
        first = body.splitlines()[0]
        assert first == "Error: the model provider reports the token plan is exhausted."
        # Nothing is lost: the whole message is still in the report.
        assert long_error in body


def test_the_report_says_where_it_came_from() -> None:
    with temp_dir() as tmp:
        settings = make_settings(tmp)
        sender = FakeSender()
        notifier = make_notifier(settings, sender)

        try:
            raise ValueError("boom")
        except ValueError as exc:
            notifier.notify(exc, category=AGENT_ERROR, channel="email")

        body = sender.sent[0]["body"]
        assert "Category : agent_error" in body
        assert "Channel  : email" in body
        assert "ValueError: boom" in body


# ---------------------------------------------------------------------------
# when it does and does not send
# ---------------------------------------------------------------------------


def test_nothing_is_sent_without_a_support_address() -> None:
    with temp_dir() as tmp:
        settings = make_settings(tmp, support_email="")
        sender = FakeSender()
        notifier = make_notifier(settings, sender)

        assert notifier.notify("something broke") is False
        assert sender.sent == []


def test_a_broken_sender_does_not_stop_the_next_one() -> None:
    with temp_dir() as tmp:
        settings = make_settings(tmp)
        broken = FakeSender(fail=True)
        working = FakeSender()
        notifier = SupportNotifier(settings, [broken, working], rate_limit_seconds=0)

        assert notifier.notify("something broke") is True
        assert working.sent  # the second sender carried the report


def test_reporting_never_raises_even_when_every_sender_fails() -> None:
    with temp_dir() as tmp:
        settings = make_settings(tmp)
        notifier = SupportNotifier(settings, [FakeSender(fail=True)], rate_limit_seconds=0)

        assert notifier.notify("something broke") is False
        assert notifier.last_error


def test_the_same_exception_is_only_reported_once() -> None:
    """One crash passes through several layers; the operator gets one mail."""
    with temp_dir() as tmp:
        settings = make_settings(tmp)
        sender = FakeSender()
        notifier = make_notifier(settings, sender)

        try:
            raise RuntimeError("the same crash")
        except RuntimeError as exc:
            assert notifier.notify(exc) is True
            # The second layer reports the same exception: the operator
            # already knows, and no second mail is sent.
            assert notifier.notify(exc) is True

        assert len(sender.sent) == 1


def test_the_same_error_is_not_mailed_twice_inside_the_window() -> None:
    with temp_dir() as tmp:
        settings = make_settings(tmp, support_rate_limit_seconds=300)
        sender = FakeSender()
        notifier = SupportNotifier(settings, [sender], rate_limit_seconds=300)

        assert notifier.notify("the model is unreachable") is True
        assert notifier.notify("the model is unreachable") is True
        # A different problem is still worth reporting.
        assert notifier.notify("something else entirely") is True

        assert len(sender.sent) == 2


def test_the_window_expires() -> None:
    with temp_dir() as tmp:
        settings = make_settings(tmp)
        sender = FakeSender()
        now = [0.0]
        notifier = SupportNotifier(
            settings, [sender], rate_limit_seconds=60, clock=lambda: now[0]
        )

        assert notifier.notify("the model is unreachable") is True
        now[0] = 30.0
        notifier.notify("the model is unreachable")
        now[0] = 120.0
        notifier.notify("the model is unreachable")

        assert len(sender.sent) == 2


# ---------------------------------------------------------------------------
# the agent reports model problems
# ---------------------------------------------------------------------------


def build_agent(settings: Settings, llm, notifier=None) -> Agent:
    registry = build_registry(settings)
    return Agent(
        llm,
        registry,
        config=AgentConfig(max_steps=3),
        notifier=notifier,
    )


def test_a_model_failure_is_reported_to_support() -> None:
    class BrokenLLM(MockLLM):
        def chat(self, messages, tools=None):
            raise LLMError("the model provider reports the token plan is exhausted")

    with temp_dir() as tmp:
        settings = make_settings(tmp)
        sender = FakeSender()
        notifier = make_notifier(settings, sender)
        agent = build_agent(settings, BrokenLLM(), notifier)

        result = agent.run("what do you sell?")

        assert result.stopped_reason == "llm_error"
        assert len(sender.sent) == 1
        report = sender.sent[0]
        assert report["subject"] == "Issue MerOps Company"
        assert "token plan is exhausted" in report["body"]
        assert "model_error" in report["body"]


def test_an_unexpected_crash_is_reported_and_still_propagates() -> None:
    class BrokenLLM(MockLLM):
        def chat(self, messages, tools=None):
            raise ZeroDivisionError("something impossible")

    with temp_dir() as tmp:
        settings = make_settings(tmp)
        sender = FakeSender()
        notifier = make_notifier(settings, sender)
        agent = build_agent(settings, BrokenLLM(), notifier)

        try:
            agent.run("what do you sell?")
        except ZeroDivisionError:
            pass
        else:  # pragma: no cover - the crash must not be swallowed
            raise AssertionError("the exception should have propagated")

        assert len(sender.sent) == 1
        assert "ZeroDivisionError" in sender.sent[0]["body"]


# ---------------------------------------------------------------------------
# the channel reports and keeps running
# ---------------------------------------------------------------------------


def test_the_channel_turns_a_crash_into_a_failed_turn() -> None:
    class BrokenLLM(MockLLM):
        def chat(self, messages, tools=None):
            raise ZeroDivisionError("something impossible")

    with temp_dir() as tmp:
        settings = make_settings(tmp)
        sender = FakeSender()
        notifier = make_notifier(settings, sender)
        agent = build_agent(settings, BrokenLLM(), notifier)
        store = SessionStore(settings.db_path)
        channel = CliChannel(
            agent,
            store,
            settings,
            ApprovalBroker("auto"),
            notifier=notifier,
        )

        turn = channel.turn(Inbound(text="hello", user_id="local", channel="cli"))

        assert turn.ok is False
        # The user gets a human explanation, never the traceback.
        assert "not able to finish" in turn.output
        assert "ZeroDivisionError" not in turn.output
        # The operator gets exactly one mail.
        assert len(sender.sent) == 1
        # ... and the failure is on record.
        failures = channel.failure_log.read()
        assert failures
        assert failures[0]["extra"]["support_notified"] is True


def test_the_email_channel_does_not_answer_its_own_reports() -> None:
    with temp_dir() as tmp:
        settings = make_settings(tmp, support_email="support@example.org")
        agent = build_agent(settings, MockLLM(["ok"]))
        store = SessionStore(settings.db_path)
        from agent.channels.email import EmailChannel

        channel = EmailChannel(agent, store, settings, ApprovalBroker("auto"))
        reason = channel._self_report_reason("support@example.org")
        assert "support address" in reason
        assert channel._self_report_reason("someone.else@example.org") == ""


# ---------------------------------------------------------------------------
# model error classification
# ---------------------------------------------------------------------------


def test_an_expired_token_plan_is_recognised() -> None:
    from agent.llm import ChatLLM

    llm = ChatLLM(api_key="k", base_url="https://example.invalid/v1", model="m")
    error = llm._http_error(402, "insufficient balance for the token plan")
    assert "token plan" in str(error)
    assert "exhausted or expired" in str(error)


def test_an_unprocessable_prompt_is_recognised() -> None:
    from agent.llm import ChatLLM

    llm = ChatLLM(api_key="k", base_url="https://example.invalid/v1", model="m")
    error = llm._http_error(400, "invalid prompt: maximum context length exceeded")
    assert "could not process the prompt" in str(error)


def test_a_rejected_key_is_still_reported_as_an_auth_problem() -> None:
    from agent.llm import ChatLLM

    llm = ChatLLM(api_key="k", base_url="https://example.invalid/v1", model="m")
    error = llm._http_error(401, "invalid api key")
    assert "rejected the key" in str(error)


def main() -> int:
    passed = failed = 0
    for name, func in sorted(globals().items()):
        if not name.startswith("test_") or not callable(func):
            continue
        try:
            func()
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
