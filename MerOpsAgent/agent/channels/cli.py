"""CLI channel: the local operator console."""

from __future__ import annotations

import sys
from typing import Any

from ..config import Settings
from .base import Channel, Inbound


class CliChannel(Channel):
    """Interactive terminal session."""

    name = "cli"

    def __init__(
        self,
        agent: Any,
        store: Any,
        settings: Settings,
        approvals: Any = None,
        failure_log: Any = None,
        customers: Any = None,
        notifier: Any = None,
    ) -> None:
        super().__init__(agent, store, settings, approvals, failure_log, customers, notifier)
        self.user_id = "local"

    # -- approval --------------------------------------------------------
    def prompt_operator(self, tool_name: str, arguments: dict[str, Any]) -> bool:
        print(f"\n[!] approval required for '{tool_name}'")
        print(f"    arguments: {arguments}")
        try:
            answer = input("    run it? [y/N] ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            return False
        return answer in {"y", "yes"}

    # -- entry points ----------------------------------------------------
    def run_once(self, text: str) -> str:
        reply = self.dispatch(Inbound(text=text, user_id=self.user_id, channel=self.name))
        print(reply)
        return reply

    def run_interactive(self) -> None:
        print(f"{self.settings.agent_name} - type 'exit' to quit, 'help' for commands.\n")
        while True:
            try:
                line = input("you > ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if not line:
                continue
            if line in {"exit", "quit"}:
                break
            if line == "help":
                print("commands: help, history, clear, exit")
                continue
            if line == "history":
                for message in self.history_for(self.session_for(self.user_id)):
                    print(f"  [{message.get('role')}] {str(message.get('content'))[:160]}")
                continue
            if line == "clear":
                self.store.clear(self.session_for(self.user_id))
                print("session cleared")
                continue
            try:
                self.run_once(line)
            except Exception as exc:  # noqa: BLE001 - keep the REPL alive
                print(f"error: {exc}", file=sys.stderr)
                self.report(exc)
