"""Client construction: real integrations when credentials exist, stubs otherwise.

This is the single place that decides between "talk to Google" and "use the
local sandbox", so the tool layer stays identical in both cases.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .config import PROJECT_ROOT, SETTINGS, Settings
from .integrations.catalog_store import CatalogStore
from .integrations.gmail_api import MailClient, RealGmailClient, StubGmailClient
from .integrations.google_calendar import CalendarClient, RealCalendarClient, StubCalendarClient
from .integrations.google_oauth import GoogleAuth


class BackendUnavailable(RuntimeError):
    """The real system is not connected, so the call cannot be trusted.

    The stub backend exists so the agent can be developed offline. It is
    not a calendar and it is not a mailbox: a booking written to it is a
    booking that never happened. So a customer-facing call that needs the
    real system raises this instead of quietly using the stub.
    """


def require_live_backend(
    clients: Clients,
    settings: Settings,
    *,
    kind: str,
    backend: str,
) -> None:
    """Raise :class:`BackendUnavailable` when the real system is not linked.

    ``settings.allow_stub_backend`` turns the check off, which is what the
    local development setup and the tests use.
    """
    if settings.allow_stub_backend:
        return
    if backend in {"google", "gmail"}:
        return
    raise BackendUnavailable(
        f"{kind} is not connected: the agent is running on the local stub backend, "
        f"so nothing would reach {kind} for real. "
        f"Link the account with 'python -m agent.main auth-google' "
        f"(credentials are read from {settings.google_token_path})."
    )


@dataclass
class Clients:
    catalog: CatalogStore
    calendar: CalendarClient
    mail: MailClient
    google_auth: GoogleAuth
    backend: str = "stub"

    @property
    def calendar_backend(self) -> str:
        return "google" if isinstance(self.calendar, RealCalendarClient) else "stub"

    @property
    def mail_backend(self) -> str:
        return "gmail" if isinstance(self.mail, RealGmailClient) else "stub"


def build_clients(settings: Settings | None = None, *, force_stub: bool = False) -> Clients:
    settings = settings or SETTINGS
    catalog = CatalogStore(settings.catalog_path)

    auth = GoogleAuth(
        settings.google_token_path,
        settings.google_client_id,
        settings.google_client_secret,
    )

    stub_dir = settings.project_root / "data"
    stub_dir.mkdir(parents=True, exist_ok=True)

    # The seed mailbox ships with the project; the live stub file does not.
    seed = stub_dir / "gmail_seed.json"
    if not seed.exists():
        packaged = PROJECT_ROOT / "data" / "gmail_seed.json"
        if packaged.exists():
            seed = packaged

    use_real = (not force_stub) and auth.configured()
    if use_real:
        calendar: CalendarClient = RealCalendarClient(settings.google_calendar_id, auth)
        mail: MailClient = RealGmailClient(auth, settings.gmail_send_as)
        backend = "google"
    else:
        calendar = StubCalendarClient(stub_dir / "calendar_stub.json")
        mail = StubGmailClient(stub_dir / "gmail_stub.json", seed_path=seed)
        backend = "stub"

    return Clients(
        catalog=catalog,
        calendar=calendar,
        mail=mail,
        google_auth=auth,
        backend=backend,
    )


def google_connected(settings: Settings | None = None) -> bool:
    settings = settings or SETTINGS
    return GoogleAuth(
        settings.google_token_path, settings.google_client_id, settings.google_client_secret
    ).configured()
