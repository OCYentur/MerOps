"""Google OAuth2 (refresh-token flow) with a file-based token store.

The agent runs unattended, so it authenticates with a refresh token rather
than an interactive flow. One-time setup:

    python -m agent.main auth-google

which prints a consent URL, then exchanges the pasted code for a refresh
token stored at ``GOOGLE_TOKEN_PATH``.
"""

from __future__ import annotations

import json
import time
import urllib.parse
from pathlib import Path
from typing import Any

from .http import request_json

TOKEN_URI = "https://oauth2.googleapis.com/token"
AUTH_URI = "https://accounts.google.com/o/oauth2/v2/auth"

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
    def authorize_url(self, redirect_uri: str = "urn:ietf:wg:oauth:2.0:oob") -> str:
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

    def exchange_code(self, code: str, redirect_uri: str = "urn:ietf:wg:oauth:2.0:oob") -> dict[str, Any]:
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
