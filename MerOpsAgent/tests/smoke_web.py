"""End-to-end smoke test: start the real HTTP server, talk to it over TCP."""

from __future__ import annotations

import json
import shutil
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agent.approval import ApprovalBroker  # noqa: E402
from agent.channels.web import WebChannel  # noqa: E402
from agent.channels.httpserver import serve  # noqa: E402
from agent.config import Settings  # noqa: E402
from agent.loop import Agent, AgentConfig  # noqa: E402
from agent.llm import MockLLM  # noqa: E402
from agent.memory import SessionStore  # noqa: E402
from agent.registry import build_registry  # noqa: E402


def main() -> int:
    project = Path(__file__).resolve().parent.parent
    tmp = Path(tempfile.mkdtemp(prefix="merops-smoke-"))
    try:
        return _run(project, tmp)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def _run(project: Path, tmp: Path) -> int:
    settings = Settings()
    settings.project_root = tmp
    settings.db_path = tmp / "smoke.sqlite"
    settings.catalog_path = project / "data" / "catalog.json"
    settings.google_token_path = tmp / "google_token.json"

    registry = build_registry(settings)
    llm = MockLLM([{"tool": "search_products", "args": {"query": "espresso"}}, "The E1 is $1299."])
    agent = Agent(
        llm,
        registry,
        config=AgentConfig(max_steps=4),
    )
    store = SessionStore(settings.db_path)
    channel = WebChannel(agent, store, settings, ApprovalBroker("chat"))

    server = serve(channel.router, "127.0.0.1", 8099)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    time.sleep(0.5)

    def call(path: str, payload: dict | None = None):
        url = f"http://127.0.0.1:8099{path}"
        if payload is None:
            request = urllib.request.Request(url)
        else:
            request = urllib.request.Request(
                url,
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
        try:
            with urllib.request.urlopen(request, timeout=15) as response:
                return response.status, response.read().decode("utf-8")
        except urllib.error.HTTPError as exc:
            return exc.code, exc.read().decode("utf-8")

    try:
        status, body = call("/healthz")
        print(f"GET  /healthz        -> {status} {body.strip()}")
        assert status == 200

        status, body = call("/")
        print(f"GET  /               -> {status} ({len(body)} bytes of HTML)")
        assert status == 200 and "<form" in body

        status, body = call("/api/chat", {"message": "what espresso machines do you sell?", "user_id": "smoke"})
        payload = json.loads(body)
        print(f"POST /api/chat       -> {status} reply={payload['reply']!r}")
        print(f"     llm chat calls  -> {len(llm.calls)}")
        assert status == 200
        assert "1299" in payload["reply"]

        status, body = call("/api/approvals")
        print(f"GET  /api/approvals  -> {status} {body.strip()}")
        assert status == 200

        status, body = call("/api/chat", {"message": "", "user_id": "smoke"})
        print(f"POST /api/chat (empty) -> {status} {body.strip()}")
        assert status == 400

        status, body = call("/nope")
        print(f"GET  /nope           -> {status} {body.strip()}")
        assert status == 404
    finally:
        server.shutdown()
        server.server_close()
        store.close()

    print("\nsmoke test OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
