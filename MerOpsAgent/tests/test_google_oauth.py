"""The Google sign-in uses a localhost redirect, never the retired OOB flow."""

from __future__ import annotations

import socket
import threading
import time
import urllib.parse
import urllib.request

import pytest

from helpers import temp_dir

from agent.integrations import google_oauth
from agent.integrations.google_oauth import (
    DEFAULT_REDIRECT_URI,
    GoogleAuth,
    GoogleAuthError,
    extract_code,
)


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def test_the_consent_url_uses_a_localhost_redirect_not_oob() -> None:
    auth = GoogleAuth("token.json", "client-id", "client-secret")
    url = auth.authorize_url()
    params = urllib.parse.parse_qs(urllib.parse.urlparse(url).query)

    assert params["redirect_uri"] == [DEFAULT_REDIRECT_URI]
    assert "oob" not in params["redirect_uri"][0]
    assert params["redirect_uri"][0].startswith("http://localhost:")
    assert params["response_type"] == ["code"]
    assert params["access_type"] == ["offline"]


def test_exchange_code_sends_the_same_redirect_uri(monkeypatch) -> None:
    seen: dict = {}

    def fake_request(method, url, **kwargs):
        seen.update(kwargs.get("form") or {})
        return {"access_token": "a", "refresh_token": "r", "expires_in": 3600}

    monkeypatch.setattr(google_oauth, "request_json", fake_request)

    with temp_dir() as tmp:
        auth = GoogleAuth(tmp / "google_token.json", "client-id", "client-secret")
        auth.exchange_code("the-code")

        assert seen["redirect_uri"] == DEFAULT_REDIRECT_URI
        assert seen["code"] == "the-code"
        # And the stored token remembers the redirect for the next refresh?
        # It does not need to: only the code exchange uses it.
        saved = auth.read()
        assert saved["refresh_token"] == "r"


def test_extract_code_takes_a_raw_code_or_a_full_redirect_url() -> None:
    assert extract_code("4/0abcdef") == "4/0abcdef"
    assert extract_code("  '4/0abcdef'  ") == "4/0abcdef"
    assert (
        extract_code("http://localhost:8765/?state=x&code=4%2F0abc&scope=calendar")
        == "4/0abc"
    )
    assert extract_code("code=4/0abc") == "4/0abc"
    with pytest.raises(GoogleAuthError):
        extract_code("http://localhost:8765/?error=access_denied")


def test_login_captures_the_code_from_the_localhost_redirect(monkeypatch) -> None:
    calls: list[dict] = []

    def fake_request(method, url, **kwargs):
        calls.append(kwargs.get("form") or {})
        return {"access_token": "a", "refresh_token": "r", "expires_in": 3600}

    monkeypatch.setattr(google_oauth, "request_json", fake_request)

    port = _free_port()
    redirect_uri = f"http://localhost:{port}/"
    with temp_dir() as tmp:
        auth = GoogleAuth(tmp / "google_token.json", "client-id", "client-secret")
        outcome: dict = {}

        def run() -> None:
            try:
                outcome["token"] = auth.login(
                    redirect_uri,
                    timeout=10,
                    open_browser=False,
                    prompt_input=False,
                    echo=lambda *a, **k: None,
                )
            except Exception as exc:  # noqa: BLE001 - reported by the assertion
                outcome["error"] = exc

        thread = threading.Thread(target=run, daemon=True)
        thread.start()

        # The browser follows the redirect: hit the callback like Google would.
        deadline = time.monotonic() + 5
        while True:
            try:
                with urllib.request.urlopen(
                    f"{redirect_uri}?code=the-code-from-google&state=x", timeout=0.5
                ) as response:
                    body = response.read().decode("utf-8")
                break
            except OSError:
                if time.monotonic() > deadline:
                    raise AssertionError("the loopback server never came up")
                time.sleep(0.05)

        thread.join(timeout=5)

        assert "error" not in outcome, outcome.get("error")
        assert "complete" in body.lower()
        assert calls and calls[0]["code"] == "the-code-from-google"
        assert calls[0]["redirect_uri"] == redirect_uri
        assert auth.configured()


def test_login_refuses_a_redirect_that_is_not_localhost() -> None:
    with temp_dir() as tmp:
        auth = GoogleAuth(tmp / "google_token.json", "client-id", "client-secret")
        with pytest.raises(GoogleAuthError):
            auth.login("urn:ietf:wg:oauth:2.0:oob", timeout=0.1, echo=lambda *a, **k: None)


def test_dotenv_value_reads_the_file_not_the_environment(tmp_path) -> None:
    from agent.config import dotenv_value

    env_file = tmp_path / ".env"
    env_file.write_text("# comment\nGOOGLE_CLIENT_ID=abc\n", encoding="utf-8")
    assert dotenv_value("GOOGLE_CLIENT_ID", env_file) == "abc"
    assert dotenv_value("MISSING", env_file) == ""


def test_auth_google_warns_when_the_shell_overrides_dotenv(monkeypatch, capsys) -> None:
    """A shell variable wins over .env - the CLI must say so."""
    from agent import main
    from agent.config import Settings
    from agent.integrations import google_oauth

    settings = Settings(
        google_client_id="old-client-123456.apps.googleusercontent.com",
        google_client_secret="GOCSPX-new-secret-value-1234567890",
        google_redirect_uri="http://localhost:8765/",
    )
    monkeypatch.setattr(main, "load_settings", lambda: settings)
    monkeypatch.setattr(
        main,
        "dotenv_value",
        lambda key, path=None: {
            "GOOGLE_CLIENT_ID": "new-client-123456.apps.googleusercontent.com"
        }.get(key, ""),
    )
    monkeypatch.setenv("GOOGLE_CLIENT_ID", "old-client-123456.apps.googleusercontent.com")
    monkeypatch.setattr(google_oauth.GoogleAuth, "login", lambda self, *a, **k: {})

    rc = main.cmd_auth_google(None)

    err = capsys.readouterr().err
    assert rc == 0
    assert "overrides .env" in err
    assert "Remove-Item Env:GOOGLE_CLIENT_ID" in err
