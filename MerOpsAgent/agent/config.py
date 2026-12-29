"""Central configuration.

Every knob is an environment variable so the same code runs locally and on a
remote host without edits. `.env` is read if present (no third-party parser).
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _load_dotenv(path: Path | None = None) -> None:
    path = path or (PROJECT_ROOT / ".env")
    if not path.exists():
        return
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        os.environ.setdefault(key, value)


def dotenv_value(key: str, path: Path | None = None) -> str:
    """Read one key straight from ``.env``, ignoring the process environment.

    ``_load_dotenv`` uses ``setdefault`` so a variable exported in the shell
    wins over the file. Diagnostics use this to spot that case.
    """
    path = path or (PROJECT_ROOT / ".env")
    if not path.exists():
        return ""
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key_in_line, _, value = line.partition("=")
        if key_in_line.strip() == key:
            return value.strip().strip('"').strip("'")
    return ""


def env(key: str, default: str = "") -> str:
    return os.environ.get(key, default)


def env_bool(key: str, default: bool = False) -> bool:
    raw = os.environ.get(key)
    if raw is None or raw == "":
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def env_int(key: str, default: int) -> int:
    raw = os.environ.get(key)
    if raw is None or raw == "":
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def env_float(key: str, default: float) -> float:
    raw = os.environ.get(key)
    if raw is None or raw == "":
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def env_path(key: str, default: str) -> Path:
    raw = os.environ.get(key) or default
    p = Path(raw)
    if not p.is_absolute():
        p = PROJECT_ROOT / p
    return p


def env_list(key: str, default: str = "") -> list[str]:
    raw = os.environ.get(key, default)
    return [part.strip() for part in raw.split(";") if part.strip()]


@dataclass
class Settings:
    """Resolved runtime settings."""

    # Model
    llm_api_key: str = ""
    llm_base_url: str = "https://api.openai.com/v1"
    llm_model: str = "gpt-4o-mini"
    llm_timeout: float = 60.0
    llm_temperature: float = 0.0

    # Agent
    agent_name: str = "MerOps Assistant"
    company_name: str = "MerOps Company"
    timezone: str = "UTC"
    sandbox_roots: list[str] = field(default_factory=lambda: ["knowledge", "data"])
    max_steps: int = 14
    max_tool_output_chars: int = 4000
    max_session_turns: int = 24
    require_approval: bool = False

    # Support: where a problem report is mailed, and how often.
    support_email: str = ""
    support_rate_limit_seconds: int = 300

    # Storage
    project_root: Path = PROJECT_ROOT
    db_path: Path = PROJECT_ROOT / "data" / "agent.sqlite"
    failure_log_path: Path = PROJECT_ROOT / "data" / "failures.jsonl"

    # Integrations
    catalog_path: Path = PROJECT_ROOT / "data" / "catalog.json"
    google_token_path: Path = PROJECT_ROOT / "data" / "google_token.json"
    google_client_id: str = ""
    google_client_secret: str = ""
    # Loopback redirect used by `auth-google`. Must be a localhost URL; a
    # "Desktop app" OAuth client accepts any port, a "Web application" client
    # needs this exact URI registered as an Authorized redirect URI.
    google_redirect_uri: str = "http://localhost:8765/"
    google_calendar_id: str = "primary"
    google_calendar_timezone: str = "UTC"
    gmail_send_as: str = "me"
    gmail_signature: str = ""
    # When False (the default) a booking or an email that needs Google runs
    # only if the account is really linked. The stub backend is for local
    # development, where a "booking" in a local file must not be reported to
    # a customer as a real appointment.
    allow_stub_backend: bool = False

    # Web channel
    web_host: str = "127.0.0.1"
    web_port: int = 8080
    web_api_key: str = ""
    web_allowed_origins: list[str] = field(default_factory=list)

    # Slack channel
    slack_bot_token: str = ""
    slack_signing_secret: str = ""
    slack_bot_user_id: str = ""

    # Email channel
    email_imap_host: str = ""
    email_imap_port: int = 993
    email_imap_user: str = ""
    email_imap_password: str = ""
    email_smtp_host: str = ""
    email_smtp_port: int = 587
    email_smtp_user: str = ""
    email_smtp_password: str = ""
    email_smtp_starttls: bool = True
    email_from: str = ""
    email_poll_seconds: int = 60


def load_settings() -> Settings:
    _load_dotenv()
    return Settings(
        llm_api_key=env("LLM_API_KEY"),
        llm_base_url=env("LLM_BASE_URL", "https://api.openai.com/v1"),
        llm_model=env("LLM_MODEL", "gpt-4o-mini"),
        llm_timeout=env_float("LLM_TIMEOUT_SECONDS", 60.0),
        llm_temperature=env_float("LLM_TEMPERATURE", 0.0),
        agent_name=env("AGENT_NAME", "MerOps Assistant"),
        company_name=env("AGENT_COMPANY_NAME", "MerOps Company"),
        timezone=env("AGENT_TIMEZONE", "UTC"),
        sandbox_roots=env_list("AGENT_SANDBOX_ROOTS", "knowledge;data"),
        max_steps=env_int("AGENT_MAX_STEPS", 14),
        max_tool_output_chars=env_int("AGENT_MAX_TOOL_OUTPUT_CHARS", 4000),
        max_session_turns=env_int("AGENT_MAX_SESSIONS_TURNS", 24),
        require_approval=env_bool("AGENT_REQUIRE_APPROVAL", False),
        support_email=env("AGENT_SUPPORT_EMAIL"),
        support_rate_limit_seconds=env_int("AGENT_SUPPORT_RATE_LIMIT_SECONDS", 300),
        project_root=PROJECT_ROOT,
        db_path=env_path("AGENT_DB_PATH", "data/agent.sqlite"),
        failure_log_path=env_path("AGENT_FAILURE_LOG_PATH", "data/failures.jsonl"),
        catalog_path=env_path("CATALOG_PATH", "data/catalog.json"),
        google_token_path=env_path("GOOGLE_TOKEN_PATH", "data/google_token.json"),
        google_client_id=env("GOOGLE_CLIENT_ID"),
        google_client_secret=env("GOOGLE_CLIENT_SECRET"),
        google_redirect_uri=env("GOOGLE_REDIRECT_URI", "http://localhost:8765/"),
        google_calendar_id=env("GOOGLE_CALENDAR_ID", "primary"),
        google_calendar_timezone=env("GOOGLE_CALENDAR_TIMEZONE", "UTC"),
        gmail_send_as=env("GMAIL_SEND_AS", "me"),
        gmail_signature=env("GMAIL_SIGNATURE"),
        allow_stub_backend=env_bool("AGENT_ALLOW_STUB_BACKEND", False),
        web_host=env("WEB_HOST", "127.0.0.1"),
        web_port=env_int("WEB_PORT", 8080),
        web_api_key=env("WEB_API_KEY"),
        web_allowed_origins=env_list("WEB_ALLOWED_ORIGINS"),
        slack_bot_token=env("SLACK_BOT_TOKEN"),
        slack_signing_secret=env("SLACK_SIGNING_SECRET"),
        slack_bot_user_id=env("SLACK_BOT_USER_ID"),
        email_imap_host=env("EMAIL_IMAP_HOST"),
        email_imap_port=env_int("EMAIL_IMAP_PORT", 993),
        email_imap_user=env("EMAIL_IMAP_USER"),
        email_imap_password=env("EMAIL_IMAP_PASSWORD"),
        email_smtp_host=env("EMAIL_SMTP_HOST"),
        email_smtp_port=env_int("EMAIL_SMTP_PORT", 587),
        email_smtp_user=env("EMAIL_SMTP_USER"),
        email_smtp_password=env("EMAIL_SMTP_PASSWORD"),
        email_smtp_starttls=env_bool("EMAIL_SMTP_STARTTLS", True),
        email_from=env("EMAIL_FROM"),
        email_poll_seconds=env_int("EMAIL_POLL_SECONDS", 60),
    )


SETTINGS = load_settings()
