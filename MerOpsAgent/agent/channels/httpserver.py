"""A minimal HTTP router on top of ``http.server``.

Stdlib only, threaded, and small enough to read end to end. The web chat and
the Slack webhook both mount onto this.
"""

from __future__ import annotations

import json
import re
import traceback
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable
from urllib.parse import parse_qs, urlparse

MAX_BODY_BYTES = 2 * 1024 * 1024


@dataclass
class Request:
    method: str
    path: str
    query: dict[str, list[str]]
    headers: dict[str, str]
    body: bytes
    params: dict[str, str] = field(default_factory=dict)

    def json(self) -> Any:
        if not self.body:
            return {}
        try:
            return json.loads(self.body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"invalid JSON body: {exc}") from exc

    def text(self) -> str:
        return self.body.decode("utf-8", "replace")

    def header(self, name: str, default: str = "") -> str:
        return self.headers.get(name.lower(), default)


@dataclass
class Response:
    status: int = 200
    body: Any = ""
    headers: dict[str, str] = field(default_factory=dict)
    content_type: str = ""

    def __post_init__(self) -> None:
        if not self.content_type:
            if isinstance(self.body, (dict, list)):
                self.content_type = "application/json; charset=utf-8"
            else:
                self.content_type = "text/plain; charset=utf-8"

    def body_bytes(self) -> bytes:
        if isinstance(self.body, (bytes, bytearray)):
            return bytes(self.body)
        if isinstance(self.body, str):
            return self.body.encode("utf-8")
        return json.dumps(self.body, default=str).encode("utf-8")


Handler = Callable[[Request], Response]


class Router:
    """Path router with ``{param}`` placeholders."""

    def __init__(self) -> None:
        self._routes: list[tuple[str, re.Pattern[str], Handler]] = []

    def add(self, method: str, pattern: str, handler: Handler) -> None:
        regex = "^" + re.sub(r"\{(\w+)\}", r"(?P<\1>[^/]+)", pattern.rstrip("/")) + "/?$"
        self._routes.append((method.upper(), re.compile(regex), handler))

    def route(self, method: str, pattern: str) -> Callable[[Handler], Handler]:
        def decorator(fn: Handler) -> Handler:
            self.add(method, pattern, fn)
            return fn

        return decorator

    def dispatch(self, request: Request) -> Response:
        allowed: set[str] = set()
        for method, regex, handler in self._routes:
            match = regex.match(request.path)
            if not match:
                continue
            if method != request.method:
                allowed.add(method)
                continue
            request.params = match.groupdict()
            try:
                return handler(request)
            except ValueError as exc:
                return Response(status=400, body={"error": str(exc)})
            except Exception as exc:  # noqa: BLE001
                traceback.print_exc()
                return Response(status=500, body={"error": f"{type(exc).__name__}: {exc}"})

        if allowed:
            return Response(status=405, body={"error": "method not allowed"}, headers={"Allow": ", ".join(sorted(allowed))})
        return Response(status=404, body={"error": "not found"})


def _make_handler(router: Router, on_error: Callable[[Exception], None] | None = None) -> type[BaseHTTPRequestHandler]:
    class _Handler(BaseHTTPRequestHandler):
        server_version = "MerOpsAgent"
        protocol_version = "HTTP/1.1"

        def _read_body(self) -> bytes:
            length = int(self.headers.get("Content-Length") or 0)
            if length <= 0:
                return b""
            return self.rfile.read(min(length, MAX_BODY_BYTES))

        def _dispatch(self) -> None:
            parsed = urlparse(self.path)
            headers = {key.lower(): value for key, value in self.headers.items()}
            request = Request(
                method=self.command,
                path=parsed.path,
                query=parse_qs(parsed.query),
                headers=headers,
                body=self._read_body(),
            )
            response = router.dispatch(request)
            payload = response.body_bytes()
            self.send_response(response.status)
            self.send_header("Content-Type", response.content_type)
            self.send_header("Content-Length", str(len(payload)))
            for key, value in response.headers.items():
                self.send_header(key, value)
            self.end_headers()
            if payload:
                self.wfile.write(payload)

        do_GET = _dispatch
        do_POST = _dispatch
        do_PUT = _dispatch
        do_DELETE = _dispatch
        do_PATCH = _dispatch

        def log_message(self, fmt: str, *args: Any) -> None:
            if on_error:
                on_error(RuntimeError(fmt % args))

    return _Handler


def serve(router: Router, host: str, port: int) -> ThreadingHTTPServer:
    """Start a threaded HTTP server (call ``serve_forever`` on the result)."""
    server = ThreadingHTTPServer((host, port), _make_handler(router))
    server.daemon_threads = True
    return server
