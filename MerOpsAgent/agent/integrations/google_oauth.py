"""Google OAuth2 (refresh-token flow) with a file-based token store.

The agent runs unattended, so it authenticates with a refresh token rather
than an interactive flow. One-time setup:

    python -m agent.main auth-google

The setup runs a localhost redirect (loopback) flow: a tiny HTTP server
listens on the redirect URI, the consent URL is opened in a browser, and
Google redirects back to localhost with the code. Google no longer allows
the old ``urn:ietf:wg:oauth:2.0:oob`` redirect for web clients, and never
for desktop clients - the loopback URI is the one that works for both,
provided the OAuth client is a "Desktop app" (native) client or the URI is
registered on the web client.

The token is stored at ``GOOGLE_TOKEN_PATH``.
"""

from __future__ import annotations

import json
import queue
import threading
import time
import urllib.parse
import webbrowser
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

from .http import request_json

TOKEN_URI = "https://oauth2.googleapis.com/token"
AUTH_URI = "https://accounts.google.com/o/oauth2/v2/auth"

# Google's loopback redirect for installed apps. Any port on localhost is
# allowed for a "Desktop app" client; a "Web application" client must have
# this exact URI in its Authorized redirect URIs.
DEFAULT_REDIRECT_URI = "http://localhost:8765/"

DEFAULT_SCOPES = [
    "https://www.googleapis.com/auth/calendar",
    "https://www.googleapis.com/auth/gmail.modify",
    "https://www.googleapis.com/auth/gmail.send",
]


class GoogleAuthError(RuntimeError):
    """Raised when Google credentials are missing or invalid."""


class GoogleAuth:
    """Manages the OAuth2 access token used by the Calendar and Gmail clients."""

    def __init__(
        self,
        token_path: Path | str,
        client_id: str = "",
        client_secret: str = "",
        *,
        scopes: list[str] | None = None,
    ) -> None:
        self.token_path = Path(token_path)
        self.client_id = client_id
        self.client_secret = client_secret
        self.scopes = scopes or DEFAULT_SCOPES

    # -- token file ------------------------------------------------------
    def read(self) -> dict[str, Any]:
        if not self.token_path.exists():
            return {}
        try:
            return json.loads(self.token_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return {}

    def write(self, data: dict[str, Any]) -> None:
        self.token_path.parent.mkdir(parents=True, exist_ok=True)
        self.token_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
        try:
            self.token_path.chmod(0o600)
        except OSError:
            pass

    def configured(self) -> bool:
        data = self.read()
        return bool(data.get("refresh_token") or data.get("access_token"))

    # -- token acquisition ------------------------------------------------
    def access_token(self, *, force_refresh: bool = False) -> str:
        data = self.read()
        if not data:
            raise GoogleAuthError(
                f"no Google credentials at {self.token_path}. "
                "Run 'python -m agent.main auth-google' to connect the account."
            )

        expires_at = float(data.get("expires_at") or 0)
        if (
            not force_refresh
            and data.get("access_token")
            and expires_at - time.time() > 60
        ):
            return str(data["access_token"])

        refresh_token = data.get("refresh_token")
        if not refresh_token:
            raise GoogleAuthError("stored credentials have no refresh token")

        client_id = data.get("client_id") or self.client_id
        client_secret = data.get("client_secret") or self.client_secret
        if not client_id or not client_secret:
            raise GoogleAuthError("stored credentials are missing client_id/client_secret")

        response = request_json(
            "POST",
            TOKEN_URI,
            form={
                "client_id": client_id,
                "client_secret": client_secret,
                "refresh_token": refresh_token,
                "grant_type": "refresh_token",
            },
        )
        access = response.get("access_token")
        if not access:
            raise GoogleAuthError(f"token refresh failed: {json.dumps(response)[:300]}")
        data["access_token"] = access
        data["expires_at"] = time.time() + float(response.get("expires_in", 3600))
        self.write(data)
        return str(access)

    # -- interactive setup -------------------------------------------------
    def authorize_url(self, redirect_uri: str = DEFAULT_REDIRECT_URI) -> str:
        if not self.client_id:
            raise GoogleAuthError("GOOGLE_CLIENT_ID is not set")
        params = urllib.parse.urlencode(
            {
                "client_id": self.client_id,
                "redirect_uri": redirect_uri,
                "scope": " ".join(self.scopes),
                "response_type": "code",
                "access_type": "offline",
                "prompt": "consent",
            }
        )
        return f"{AUTH_URI}?{params}"

    def exchange_code(
        self, code: str, redirect_uri: str = DEFAULT_REDIRECT_URI
    ) -> dict[str, Any]:
        if not self.client_id or not self.client_secret:
            raise GoogleAuthError("GOOGLE_CLIENT_ID / GOOGLE_CLIENT_SECRET are not set")
        response = request_json(
            "POST",
            TOKEN_URI,
            form={
                "client_id": self.client_id,
                "client_secret": self.client_secret,
                "code": code,
                "grant_type": "authorization_code",
                "redirect_uri": redirect_uri,
            },
        )
        if "refresh_token" not in response:
            raise GoogleAuthError(
                "no refresh token returned - revoke prior access and retry "
                "(the consent screen must be shown again)"
            )
        response.update(
            {
                "client_id": self.client_id,
                "client_secret": self.client_secret,
                "scope": " ".join(self.scopes),
                "expires_at": time.time() + float(response.get("expires_in", 3600)),
            }
        )
        self.write(response)
        return response

    def login(
        self,
        redirect_uri: str = DEFAULT_REDIRECT_URI,
        *,
        timeout: float = 300.0,
        open_browser: bool = True,
        prompt_input: bool = True,
        echo: Any = print,
    ) -> dict[str, Any]:
        """Run the loopback consent flow and save the resulting token.

        A tiny HTTP server listens on ``redirect_uri`` (which must be a
        localhost URL). The consent URL is printed and opened in a browser;
        when Google redirects back with ``?code=...`` the code is exchanged
        for a refresh token. If the browser cannot reach this machine, the
        user can paste the full redirect URL (or the code) in the terminal
        instead - whichever arrives first wins.
        """
        parsed = urllib.parse.urlparse(redirect_uri)
        if parsed.scheme != "http" or not parsed.hostname:
            raise GoogleAuthError(
                f"the redirect URI must be an http:// localhost URL, got {redirect_uri!r}"
            )
        host = parsed.hostname
        port = parsed.port or 80

        results: queue.Queue[tuple[str, str]] = queue.Queue()

        class Handler(_CallbackHandler):
            pass

        try:
            server = HTTPServer((host, port), Handler)
        except OSError as exc:
            raise GoogleAuthError(
                f"cannot listen on {host}:{port} for the Google sign-in redirect ({exc}). "
                "Close whatever is using that port, or set GOOGLE_REDIRECT_URI to "
                "another localhost URL and register it with Google."
            ) from exc
        server.result = results  # type: ignore[attr-defined]
        server.timeout = 0.5
        stopped = threading.Event()

        def serve() -> None:
            while not stopped.is_set():
                try:
                    server.handle_request()
                except OSError:
                    return

        threading.Thread(target=serve, daemon=True, name="google-oauth-callback").start()

        if prompt_input:

            def read_stdin() -> None:
                try:
                    while True:
                        line = input()
                        if line.strip():
                            results.put(("pasted", line.strip()))
                            return
                except (EOFError, KeyboardInterrupt, OSError):
                    return

            threading.Thread(target=read_stdin, daemon=True, name="google-oauth-paste").start()

        url = self.authorize_url(redirect_uri)
        echo("Open this URL in a browser to approve access:\n")
        echo(url)
        echo(
            f"\nWaiting for Google to redirect to {redirect_uri} ...\n"
            "If the browser cannot return to this machine, copy the full redirect URL "
            "from the address bar (or just the code) and paste it here, then press Enter.\n"
        )
        if open_browser:
            try:
                webbrowser.open(url)
            except Exception:  # noqa: BLE001 - a missing browser is not fatal
                pass

        code = ""
        try:
            deadline = time.monotonic() + timeout
            while not code:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise GoogleAuthError(
                        f"timed out after {int(timeout)}s waiting for the Google sign-in redirect"
                    )
                try:
                    kind, value = results.get(timeout=min(remaining, 0.5))
                except queue.Empty:
                    continue
                if kind == "error":
                    raise GoogleAuthError(f"Google refused the request: {value}")
                code = extract_code(value) if kind == "pasted" else value
        finally:
            stopped.set()
            try:
                server.server_close()
            except OSError:
                pass
        return self.exchange_code(code, redirect_uri)


class _CallbackHandler(BaseHTTPRequestHandler):
    """Receives Google's redirect with the authorisation code."""

    def do_GET(self) -> None:  # noqa: N802 - name fixed by BaseHTTPRequestHandler
        parsed = urllib.parse.urlparse(self.path)
        params = urllib.parse.parse_qs(parsed.query)
        error = (params.get("error") or [""])[0]
        code = (params.get("code") or [""])[0]
        if error:
            message = f"Google sign-in failed: {error}. You can close this window."
            self.server.result.put(("error", error))  # type: ignore[attr-defined]
        elif code:
            message = (
                "Google sign-in complete. You can close this window and return "
                "to the terminal."
            )
            self.server.result.put(("code", code))  # type: ignore[attr-defined]
        else:
            message = "Waiting for the Google sign-in redirect..."
        payload = message.encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, *args: Any) -> None:
        """Keep the terminal clean - the browser request is not news."""
        return None


def extract_code(text: str) -> str:
    """Pull the authorisation code out of a pasted redirect URL or raw code."""
    text = (text or "").strip().strip('"').strip("'")
    if not text:
        return ""
    if "code=" in text or "error=" in text:
        query = urllib.parse.urlparse(text).query if "?" in text else text
        params = urllib.parse.parse_qs(query)
        if params.get("error"):
            raise GoogleAuthError(f"Google refused the request: {params['error'][0]}")
        if params.get("code"):
            return params["code"][0].strip()
    return text
