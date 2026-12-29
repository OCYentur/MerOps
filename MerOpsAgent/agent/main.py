"""Command line entry point.

    python -m agent.main "what espresso machines do you sell?"
    python -m agent.main chat
    python -m agent.main web
    python -m agent.main slack
    python -m agent.main email
    python -m agent.main tools
    python -m agent.main doctor
    python -m agent.main auth-google
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import traceback
from typing import Any

from .approval import ApprovalBroker
from .clients import build_clients, google_connected
from .config import SETTINGS, dotenv_value, load_settings
from .customers import CustomerStore
from .loop import Agent, AgentConfig
from .llm import ChatLLM, MockLLM
from .memory import SessionStore
from .prompts import EMAIL_CHANNEL_RULES, build_system_prompt
from .registry import build_registry
from .support import CLI_ERROR, build_support_notifier
from .timeutil import resolve_timezone_name


def _tracer(verbose: bool):
    if not verbose:
        return None

    def trace(event: str, payload: dict[str, Any]) -> None:
        print(f"[trace] {event}: {json.dumps(payload, default=str)[:600]}", file=sys.stderr)

    return trace


def build_agent(
    settings: Any = None,
    *,
    mock: bool = False,
    trace: bool = False,
    approval_mode: str = "auto",
    confirm_fn: Any = None,
    system_prompt: str | None = None,
    notifier: Any = None,
) -> tuple[Agent, Any, Any, Any]:
    settings = settings or SETTINGS
    clients = build_clients(settings)
    customers = CustomerStore(settings.db_path)
    registry = build_registry(settings, clients, customers)

    if mock:
        llm: Any = MockLLM()
    else:
        llm = ChatLLM(
            api_key=settings.llm_api_key,
            base_url=settings.llm_base_url,
            model=settings.llm_model,
            timeout=settings.llm_timeout,
            temperature=settings.llm_temperature,
        )

    if notifier is None:
        notifier = build_support_notifier(settings, clients, model=settings.llm_model)

    agent = Agent(
        llm,
        registry,
        system_prompt=system_prompt or build_system_prompt(),
        config=AgentConfig(
            max_steps=settings.max_steps,
            max_tool_output_chars=settings.max_tool_output_chars,
            max_history_messages=settings.max_session_turns * 2,
            require_approval=approval_mode != "auto",
        ),
        confirm_fn=confirm_fn,
        tracer=_tracer(trace),
        notifier=notifier,
    )
    return agent, clients, customers, notifier


def _approval_mode(args: argparse.Namespace, default: str) -> str:
    """Resolve the approval policy; each command has a sensible default."""
    return getattr(args, "approval", None) or default


def _make_channel(
    args: argparse.Namespace,
    channel_cls: Any,
    *,
    system_prompt: str | None = None,
    default_approval: str = "auto",
):
    """Build a channel with a shared agent, session store and customer store."""
    settings = load_settings()
    approval_mode = _approval_mode(args, default_approval)
    agent, _clients, customers, notifier = build_agent(
        settings,
        mock=args.mock,
        trace=args.trace,
        approval_mode=approval_mode,
        system_prompt=system_prompt,
    )
    store = SessionStore(settings.db_path)
    channel = channel_cls(
        agent, store, settings, ApprovalBroker(approval_mode), customers=customers,
        notifier=notifier,
    )
    return channel, settings, approval_mode


def cmd_one_shot(args: argparse.Namespace) -> int:
    from .channels.cli import CliChannel

    channel, _settings, _mode = _make_channel(args, CliChannel)
    channel.run_once(args.prompt)
    return 0


def cmd_chat(args: argparse.Namespace) -> int:
    from .channels.cli import CliChannel

    channel, _settings, _mode = _make_channel(args, CliChannel)
    channel.run_interactive()
    return 0


def cmd_web(args: argparse.Namespace) -> int:
    from .channels.web import WebChannel

    channel, _settings, _mode = _make_channel(args, WebChannel, default_approval="chat")
    channel.serve_forever()
    return 0


def cmd_slack(args: argparse.Namespace) -> int:
    from .channels.slack import SlackChannel

    channel, _settings, _mode = _make_channel(args, SlackChannel, default_approval="chat")
    channel.serve_forever(host=args.host, port=args.port)
    return 0


def cmd_email(args: argparse.Namespace) -> int:
    from .channels.email import EmailChannel

    # "request": there is no operator to ask in an inbox, so the customer's
    # own request is the authorisation. Anything the customer did not ask
    # for is refused, reported to support and never mentioned to them.
    channel, _settings, _mode = _make_channel(
        args,
        EmailChannel,
        system_prompt=build_system_prompt(EMAIL_CHANNEL_RULES),
        default_approval="request",
    )
    if args.once:
        print(f"handled {channel.poll_once()} message(s)")
    else:
        channel.run_forever()
    return 0


def cmd_tools(args: argparse.Namespace) -> int:
    settings = load_settings()
    registry = build_registry(settings)
    if args.json:
        print(json.dumps([tool.schema() for tool in registry.schemas()], indent=2))
        return 0
    print(f"{len(registry.names())} tools\n")
    for name in registry.names():
        tool = registry.get(name)
        assert tool is not None
        flag = " [dangerous]" if tool.dangerous else ""
        print(f"{name}{flag}")
        print(f"    {tool.description}")
        required = tool.parameters.get("required", [])
        properties = tool.parameters.get("properties", {})
        for arg in sorted(properties):
            mark = "*" if arg in required else " "
            print(f"      {mark} {arg}: {properties[arg].get('description', '')}")
        print()
    return 0


def cmd_models(args: argparse.Namespace) -> int:
    """List the model ids the configured provider actually serves."""
    settings = load_settings()
    from .llm import list_models

    print(f"provider: {settings.llm_base_url}")
    print(f"current:  {settings.llm_model}\n")
    try:
        ids = list_models(settings.llm_base_url, settings.llm_api_key, settings.llm_timeout)
    except Exception as exc:  # noqa: BLE001
        print(f"could not list models: {exc}", file=sys.stderr)
        return 1

    if not ids:
        print("the provider returned no model ids")
        return 1

    for model_id in ids:
        marker = "*" if model_id == settings.llm_model else " "
        print(f" {marker} {model_id}")
    print("\n(* = currently configured; set LLM_MODEL in .env to switch)")
    return 0


def cmd_customers(args: argparse.Namespace) -> int:
    """Show the customer records."""
    settings = load_settings()
    store = CustomerStore(settings.db_path)
    try:
        if args.email:
            customer = store.find_by_email(args.email)
            if customer is None:
                print(f"no customer with email {args.email}")
                return 1
            _print_customer(customer, store)
            return 0

        customers = store.list(limit=args.limit)
        if not customers:
            print(f"no customers recorded yet in {settings.db_path}")
            return 0
        print(f"{len(customers)} customer(s) in {settings.db_path}\n")
        for customer in customers:
            _print_customer(customer, store)
        return 0
    finally:
        store.close()


def _print_customer(customer: Any, store: Any) -> None:
    print(f"[{customer.id}] {customer.full_name or '(no name on file)'}")
    print(f"   email          : {customer.email or '-'}")
    print(f"   phone          : {customer.phone or '-'}")
    print(f"   social profile : {customer.social_profile or '-'}")
    print(f"   preferred      : {customer.preferred_method} "
          f"(first contact via {customer.channel})")
    identities = store.identities(customer.id)
    if identities:
        others = [i for i in identities if i["channel"] != customer.channel]
        if others:
            print("   also reachable  : "
                  + ", ".join(f"{i['channel']}:{i['external_id']}" for i in others))
    print(f"   created        : {customer.created_at}")
    print()


def cmd_failures(args: argparse.Namespace) -> int:
    """Show the turns that did not produce an answer."""
    settings = load_settings()
    from .failures import FailureLog

    log = FailureLog(
        settings.failure_log_path,
        agent_name=settings.agent_name,
        model=settings.llm_model,
        base_url=settings.llm_base_url,
    )
    entries = log.read(limit=args.limit)
    if not entries:
        print(f"no failures recorded in {settings.failure_log_path}")
        return 0

    print(f"{len(entries)} failure(s) in {settings.failure_log_path}\n")
    for entry in entries:
        print(f"[{entry.get('timestamp')}] {entry.get('channel')} / {entry.get('user_id')}")
        print(f"  agent   : {entry.get('agent_name')}")
        print(f"  model   : {entry.get('model')}")
        print(f"  reason  : {entry.get('reason')} ({entry.get('stopped_reason')}, "
              f"{entry.get('steps')} steps)")
        print(f"  error   : {entry.get('error')}")
        print(f"  action  : {entry.get('action')}")
        print(f"  input   : {str(entry.get('input'))[:200]}")
        print()
    return 0


def cmd_doctor(args: argparse.Namespace) -> int:
    settings = load_settings()
    clients = build_clients(settings)
    registry = build_registry(settings, clients)
    print(f"agent name      : {settings.agent_name}")
    print(f"model           : {settings.llm_model} @ {settings.llm_base_url}")
    print(f"api key set     : {'yes' if settings.llm_api_key else 'NO - offline mode'}")
    print(f"timezone        : {settings.timezone} "
          f"({resolve_timezone_name(settings.timezone)})")
    print(f"database        : {settings.db_path}")
    print(f"catalog         : {settings.catalog_path} ({len(clients.catalog.products)} products)")
    print(f"calendar backend: {clients.calendar_backend}")
    print(f"mail backend    : {clients.mail_backend}")
    print(f"google linked   : {'yes' if google_connected(settings) else 'no (stub mode)'}")
    if not google_connected(settings) and not settings.allow_stub_backend:
        print(
            "                : bookings and mailbox tools are DISABLED until the "
            "account is linked"
        )
        print("                : run 'python -m agent.main auth-google' to link it")
    print(f"tools           : {', '.join(registry.names())}")
    print(f"approval mode   : {_approval_mode(args, 'auto')}")
    notifier = build_support_notifier(settings, clients)
    if notifier.enabled:
        senders = ", ".join(sender.name for sender in notifier.senders)
        print(f"support email   : {notifier.address} (subject: '{notifier.subject}')")
        print(f"support via     : {senders}")
    else:
        print("support email   : not set (AGENT_SUPPORT_EMAIL)")
    return 0


def cmd_support_test(args: argparse.Namespace) -> int:
    """Send a test issue report to the support address."""
    settings = load_settings()
    notifier = build_support_notifier(settings)
    if not notifier.enabled:
        print(
            "support reporting is off: set AGENT_SUPPORT_EMAIL in .env "
            "(and configure SMTP or link Google) to enable it."
        )
        return 1

    delivered = notifier.notify(
        args.message or "test report - everything is working",
        category="test_report",
        channel="cli",
    )
    if delivered:
        print(f"sent '{notifier.subject}' to {notifier.address}")
        return 0
    print(
        f"could not deliver the report to {notifier.address}"
        + (f": {notifier.last_error}" if notifier.last_error else "")
    )
    return 1


def _mask(secret: str) -> str:
    if not secret:
        return "(not set)"
    if len(secret) <= 24:
        return secret[:4] + "..."
    return secret[:16] + "..." + secret[-12:]


def cmd_auth_google(args: argparse.Namespace) -> int:
    settings = load_settings()
    from .integrations.google_oauth import GoogleAuth, GoogleAuthError

    auth = GoogleAuth(
        settings.google_token_path,
        settings.google_client_id,
        settings.google_client_secret,
    )
    if not settings.google_client_id or not settings.google_client_secret:
        print("Set GOOGLE_CLIENT_ID and GOOGLE_CLIENT_SECRET first.", file=sys.stderr)
        return 1

    redirect_uri = settings.google_redirect_uri
    print(f"client id    : {_mask(settings.google_client_id)}")
    print(f"redirect URI : {redirect_uri}")
    # .env is read with setdefault, so a value exported in the shell wins over
    # the file. Say so loudly: that is the usual reason a freshly pasted
    # client id is not the one Google sees.
    for key in ("GOOGLE_CLIENT_ID", "GOOGLE_CLIENT_SECRET", "GOOGLE_REDIRECT_URI"):
        file_value = dotenv_value(key)
        effective = os.environ.get(key, "")
        if file_value and effective and effective != file_value:
            print(
                f"WARNING: {key} is set in the shell environment and overrides .env\n"
                f"         using {_mask(effective)} instead of .env's {_mask(file_value)}\n"
                f"         clear it with:  Remove-Item Env:{key}",
                file=sys.stderr,
            )
    print()
    print("If Google says 'Access blocked: This app's request is invalid' or")
    print("'Error 400: redirect_uri_mismatch', the OAuth client does not accept")
    print("this redirect URI:")
    print("  - A 'Desktop app' (native) client accepts any http://localhost:<port>/ URI.")
    print("  - A 'Web application' client needs this exact URI listed under")
    print("    Authorized redirect URIs (Google Auth Platform -> Clients -> your client).")
    print()
    try:
        auth.login(redirect_uri)
    except GoogleAuthError as exc:
        print(f"authorisation failed: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:  # noqa: BLE001 - the CLI reports, it does not crash
        print(f"authorisation failed: {exc}", file=sys.stderr)
        return 1
    print(f"\nSaved credentials to {settings.google_token_path}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="agent", description=__doc__)
    parser.add_argument("--mock", action="store_true", help="use the offline mock model")
    parser.add_argument("--trace", action="store_true", help="print a per-step trace to stderr")
    parser.add_argument(
        "--approval",
        choices=["auto", "prompt", "chat", "request"],
        default=None,
        help=(
            "how dangerous tools (booking, sending email) are approved. "
            "Default: auto in the terminal, request (the customer asked for it) "
            "in the mailbox, chat (user must confirm) on the server."
        ),
    )
    sub = parser.add_subparsers(dest="command", required=True)

    one = sub.add_parser("ask", help="ask a single question and exit")
    one.add_argument("prompt")
    one.set_defaults(func=cmd_one_shot)

    chat = sub.add_parser("chat", help="interactive terminal session")
    chat.set_defaults(func=cmd_chat)

    web = sub.add_parser("web", help="serve the web chat interface")
    web.set_defaults(func=cmd_web)

    slack = sub.add_parser("slack", help="serve the Slack Events API webhook")
    slack.add_argument("--host", default="0.0.0.0")
    slack.add_argument("--port", type=int, default=8080)
    slack.set_defaults(func=cmd_slack)

    email = sub.add_parser("email", help="poll the mailbox and answer")
    email.add_argument("--once", action="store_true", help="poll a single time and exit")
    email.set_defaults(func=cmd_email)

    tools = sub.add_parser("tools", help="list the agent's tools")
    tools.add_argument("--json", action="store_true")
    tools.set_defaults(func=cmd_tools)

    models = sub.add_parser("models", help="list the model ids the provider serves")
    models.set_defaults(func=cmd_models)

    customers_cmd = sub.add_parser("customers", help="show the customer records")
    customers_cmd.add_argument("--limit", type=int, default=20)
    customers_cmd.add_argument("--email", help="look up one customer by email")
    customers_cmd.set_defaults(func=cmd_customers)

    failures = sub.add_parser("failures", help="show turns that produced no answer")
    failures.add_argument("--limit", type=int, default=20)
    failures.set_defaults(func=cmd_failures)

    support = sub.add_parser(
        "support-test", help="send a test issue report to the support address"
    )
    support.add_argument("--message", default="", help="the error text to report")
    support.set_defaults(func=cmd_support_test)

    doctor = sub.add_parser("doctor", help="show the resolved configuration")
    doctor.set_defaults(func=cmd_doctor)

    auth = sub.add_parser("auth-google", help="connect a Google account (Calendar + Gmail)")
    auth.set_defaults(func=cmd_auth_google)

    return parser


COMMANDS = {
    "ask",
    "chat",
    "web",
    "slack",
    "email",
    "tools",
    "models",
    "failures",
    "customers",
    "support-test",
    "doctor",
    "auth-google",
}


def _normalise_argv(argv: list[str]) -> list[str]:
    """Let `agent "a question"` work as a shortcut for `agent ask "a question"`."""
    index = 0
    while index < len(argv):
        token = argv[index]
        if token == "--approval":
            index += 2
            continue
        if token.startswith("-"):
            index += 1
            continue
        break
    else:
        return argv
    if argv[index] in COMMANDS:
        return argv
    return argv[:index] + ["ask"] + argv[index:]


def main(argv: list[str] | None = None) -> int:
    # Windows consoles default to a legacy code page; keep UTF-8 output intact.
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass

    parser = build_parser()
    raw = list(sys.argv[1:] if argv is None else argv)
    args = parser.parse_args(_normalise_argv(raw))

    try:
        return int(args.func(args) or 0)
    except KeyboardInterrupt:
        return 130
    except SystemExit:
        raise
    except Exception as exc:  # noqa: BLE001 - report, then fail loudly
        # Anything that escapes a command is a bug worth knowing about.
        try:
            notifier = build_support_notifier(load_settings())
            notifier.notify(exc, category=CLI_ERROR, channel="cli")
        except Exception:  # noqa: BLE001 - reporting must not hide the error
            pass
        traceback.print_exc()
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
