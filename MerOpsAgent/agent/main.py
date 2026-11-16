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
import sys
from typing import Any

from .approval import ApprovalBroker
from .clients import build_clients, google_connected
from .config import SETTINGS, load_settings
from .loop import Agent, AgentConfig
from .llm import ChatLLM, MockLLM
from .memory import SessionStore
from .prompts import build_system_prompt
from .registry import build_registry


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
) -> tuple[Agent, Any]:
    settings = settings or SETTINGS
    clients = build_clients(settings)
    registry = build_registry(settings, clients)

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

    agent = Agent(
        llm,
        registry,
        system_prompt=build_system_prompt(),
        config=AgentConfig(
            max_steps=settings.max_steps,
            max_tool_output_chars=settings.max_tool_output_chars,
            max_history_messages=settings.max_session_turns * 2,
            require_approval=approval_mode != "auto",
        ),
        confirm_fn=confirm_fn,
        tracer=_tracer(trace),
    )
    return agent, clients


def _approval_mode(args: argparse.Namespace, default: str) -> str:
    """Resolve the approval policy; each command has a sensible default."""
    return getattr(args, "approval", None) or default


def cmd_one_shot(args: argparse.Namespace) -> int:
    settings = load_settings()
    approval_mode = _approval_mode(args, "auto")
    agent, _ = build_agent(
        settings, mock=args.mock, trace=args.trace, approval_mode=approval_mode
    )
    store = SessionStore(settings.db_path)
    from .channels.cli import CliChannel

    channel = CliChannel(agent, store, settings, ApprovalBroker(approval_mode))
    channel.run_once(args.prompt)
    return 0


def cmd_chat(args: argparse.Namespace) -> int:
    settings = load_settings()
    approval_mode = _approval_mode(args, "auto")
    agent, _ = build_agent(
        settings, mock=args.mock, trace=args.trace, approval_mode=approval_mode
    )
    store = SessionStore(settings.db_path)
    from .channels.cli import CliChannel

    channel = CliChannel(agent, store, settings, ApprovalBroker(approval_mode))
    channel.run_interactive()
    return 0


def cmd_web(args: argparse.Namespace) -> int:
    settings = load_settings()
    approval_mode = _approval_mode(args, "chat")
    agent, _ = build_agent(
        settings, mock=args.mock, trace=args.trace, approval_mode=approval_mode
    )
    store = SessionStore(settings.db_path)
    from .channels.web import WebChannel

    channel = WebChannel(agent, store, settings, ApprovalBroker(approval_mode))
    channel.serve_forever()
    return 0


def cmd_slack(args: argparse.Namespace) -> int:
    settings = load_settings()
    approval_mode = _approval_mode(args, "chat")
    agent, _ = build_agent(settings, mock=args.mock, trace=args.trace, approval_mode=approval_mode)
    store = SessionStore(settings.db_path)
    from .channels.slack import SlackChannel

    channel = SlackChannel(agent, store, settings, ApprovalBroker(approval_mode))
    channel.serve_forever(host=args.host, port=args.port)
    return 0


def cmd_email(args: argparse.Namespace) -> int:
    settings = load_settings()
    approval_mode = _approval_mode(args, "chat")
    agent, _ = build_agent(settings, mock=args.mock, trace=args.trace, approval_mode=approval_mode)
    store = SessionStore(settings.db_path)
    from .channels.email import EmailChannel

    channel = EmailChannel(agent, store, settings, ApprovalBroker(approval_mode))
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


def cmd_doctor(args: argparse.Namespace) -> int:
    settings = load_settings()
    clients = build_clients(settings)
    registry = build_registry(settings, clients)
    print(f"agent name      : {settings.agent_name}")
    print(f"model           : {settings.llm_model} @ {settings.llm_base_url}")
    print(f"api key set     : {'yes' if settings.llm_api_key else 'NO - offline mode'}")
    print(f"database        : {settings.db_path}")
    print(f"catalog         : {settings.catalog_path} ({len(clients.catalog.products)} products)")
    print(f"calendar backend: {clients.calendar_backend}")
    print(f"mail backend    : {clients.mail_backend}")
    print(f"google linked   : {'yes' if google_connected(settings) else 'no (stub mode)'}")
    print(f"tools           : {', '.join(registry.names())}")
    print(f"approval mode   : {_approval_mode(args, 'auto')}")
    return 0


def cmd_auth_google(args: argparse.Namespace) -> int:
    settings = load_settings()
    from .integrations.google_oauth import GoogleAuth

    auth = GoogleAuth(
        settings.google_token_path,
        settings.google_client_id,
        settings.google_client_secret,
    )
    if not settings.google_client_id:
        print("Set GOOGLE_CLIENT_ID and GOOGLE_CLIENT_SECRET first.", file=sys.stderr)
        return 1

    print("Open this URL, approve access, then paste the code here:\n")
    print(auth.authorize_url())
    code = input("\ncode: ").strip()
    if not code:
        print("no code given")
        return 1
    try:
        auth.exchange_code(code)
    except Exception as exc:  # noqa: BLE001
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
        choices=["auto", "prompt", "chat"],
        default=None,
        help=(
            "how dangerous tools (booking, sending email) are approved. "
            "Default: auto in the terminal, chat (user must confirm) on the server."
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


if __name__ == "__main__":
    raise SystemExit(main())
