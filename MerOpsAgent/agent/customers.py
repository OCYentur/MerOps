"""Customer records.

A customer is a person who reached the agent, not a channel session. The
same person may arrive by email today and by SMS next week, so a customer
holds one or more *identities* (channel + channel-native id) and a single
preferred method of communication.

The preferred method is decided by the channel the customer used to reach
the agent **first**, and it never changes afterwards.
"""

from __future__ import annotations

import json
import re
import sqlite3
import threading
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from . import db

_SCHEMA = """
CREATE TABLE IF NOT EXISTS customers (
    id               TEXT PRIMARY KEY,
    channel          TEXT NOT NULL,
    external_id      TEXT NOT NULL,
    first_name       TEXT NOT NULL DEFAULT '',
    last_name        TEXT NOT NULL DEFAULT '',
    email            TEXT NOT NULL DEFAULT '',
    phone            TEXT NOT NULL DEFAULT '',
    social_profile   TEXT NOT NULL DEFAULT '',
    preferred_method TEXT NOT NULL,
    created_at       TEXT NOT NULL,
    updated_at       TEXT NOT NULL,
    metadata         TEXT
);
CREATE TABLE IF NOT EXISTS customer_identities (
    channel     TEXT NOT NULL,
    external_id TEXT NOT NULL,
    customer_id TEXT NOT NULL REFERENCES customers(id) ON DELETE CASCADE,
    created_at  TEXT NOT NULL,
    PRIMARY KEY (channel, external_id)
);
CREATE INDEX IF NOT EXISTS idx_identities_customer ON customer_identities(customer_id);
CREATE INDEX IF NOT EXISTS idx_customers_email ON customers(email);
CREATE INDEX IF NOT EXISTS idx_customers_phone ON customers(phone);
"""

# How the customer first reached the agent -> how we should talk to them.
CHANNEL_METHODS: dict[str, str] = {
    "email": "email",
    "slack": "slack",
    "teams": "social_media",
    "web": "web_chat",
    "chat": "web_chat",
    "sms": "sms",
    "phone": "phone_call",
    "voice": "phone_call",
    "whatsapp": "social_media",
    "instagram": "social_media",
    "facebook": "social_media",
    "messenger": "social_media",
    "twitter": "social_media",
    "x": "social_media",
    "linkedin": "social_media",
    "telegram": "social_media",
}

_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
_PHONE_RE = re.compile(r"^\+?[0-9][0-9\s\-().]{6,}$")

_FIELDS = ("first_name", "last_name", "email", "phone", "social_profile")


def method_for_channel(channel: str) -> str:
    """The communication method implied by the channel of first contact.

    Unknown channels fall back to the channel name itself, so nothing is
    invented and nothing is lost.
    """
    key = (channel or "").strip().lower()
    return CHANNEL_METHODS.get(key, key or "unknown")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _normalise_email(value: str) -> str:
    return (value or "").strip().lower()


def _normalise_phone(value: str) -> str:
    """Keep digits and a leading plus, so '+31 6 1234 5678' matches '+31612345678'."""
    text = (value or "").strip()
    if not text:
        return ""
    plus = text.startswith("+")
    digits = re.sub(r"\D", "", text)
    if not digits:
        return ""
    return ("+" if plus else "") + digits


def looks_like_email(value: str) -> bool:
    return bool(_EMAIL_RE.match((value or "").strip()))


def looks_like_phone(value: str) -> bool:
    return bool(_PHONE_RE.match((value or "").strip()))


def split_display_name(value: str) -> tuple[str, str]:
    """Split a display name into ``(first_name, last_name)``.

    ``"Test Customer1"`` -> ``("Test", "Customer1")``,
    ``"Mary Jane Watson"`` -> ``("Mary Jane", "Watson")``,
    ``"Madonna"`` -> ``("Madonna", "")``.

    Handles are not names: an address, a URL or a handle like ``john.doe``
    gives back two empty strings, because a customer record must never hold
    something that was invented from a nickname.
    """
    text = " ".join((value or "").split())
    if not text or "@" in text or "://" in text or text.lower().startswith("www."):
        return "", ""

    # "John Doe (Sales)" - the comment is not part of the name.
    text = re.sub(r"\([^)]*\)", " ", text).strip()
    if not text:
        return "", ""

    parts = text.split()
    if not parts:
        return "", ""

    # "john.doe" is a handle; "J. Doe" is a name. The space tells them apart.
    if len(parts) == 1 and ("." in parts[0] or "_" in parts[0] or "-" in parts[0]):
        return "", ""
    if not re.search(r"[^\W\d_]", parts[0]):
        # "24/7 Support" and "2024 Sales" are not people.
        return "", ""

    if len(parts) == 1:
        return parts[0], ""
    return " ".join(parts[:-1]), parts[-1]


@dataclass
class Customer:
    id: str
    channel: str
    external_id: str
    first_name: str = ""
    last_name: str = ""
    email: str = ""
    phone: str = ""
    social_profile: str = ""
    preferred_method: str = ""
    created_at: str = ""
    updated_at: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def full_name(self) -> str:
        return " ".join(part for part in (self.first_name, self.last_name) if part).strip()

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "first_name": self.first_name,
            "last_name": self.last_name,
            "full_name": self.full_name,
            "email": self.email,
            "phone": self.phone,
            "social_profile": self.social_profile,
            "preferred_method": self.preferred_method,
            "first_contact_channel": self.channel,
            "external_id": self.external_id,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }


class CustomerStore:
    """SQLite-backed customer records."""

    def __init__(self, db_path: Path | str) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._local = threading.local()
        self._lock = threading.RLock()
        conn = self._connect()
        conn.executescript(_SCHEMA)
        conn.commit()

    def _connect(self) -> sqlite3.Connection:
        return db.connect(self.db_path)

    def close(self) -> None:
        """Release the shared connection (needed on Windows)."""
        db.close_all(self.db_path)

    # -- reading ---------------------------------------------------------
    @staticmethod
    def _row_to_customer(row: sqlite3.Row) -> Customer:
        metadata = {}
        if row["metadata"]:
            try:
                metadata = json.loads(row["metadata"])
            except json.JSONDecodeError:
                metadata = {}
        return Customer(
            id=row["id"],
            channel=row["channel"],
            external_id=row["external_id"],
            first_name=row["first_name"],
            last_name=row["last_name"],
            email=row["email"],
            phone=row["phone"],
            social_profile=row["social_profile"],
            preferred_method=row["preferred_method"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            metadata=metadata,
        )

    def get(self, customer_id: str) -> Customer | None:
        row = self._connect().execute(
            "SELECT * FROM customers WHERE id = ?", (customer_id,)
        ).fetchone()
        return self._row_to_customer(row) if row else None

    def find_by_identity(self, channel: str, external_id: str) -> Customer | None:
        row = self._connect().execute(
            "SELECT c.* FROM customers c "
            "JOIN customer_identities i ON i.customer_id = c.id "
            "WHERE i.channel = ? AND i.external_id = ?",
            (channel, external_id),
        ).fetchone()
        return self._row_to_customer(row) if row else None

    def find_by_email(self, email: str) -> Customer | None:
        normalised = _normalise_email(email)
        if not normalised:
            return None
        row = self._connect().execute(
            "SELECT * FROM customers WHERE lower(email) = ? ORDER BY created_at LIMIT 1",
            (normalised,),
        ).fetchone()
        return self._row_to_customer(row) if row else None

    def find_by_phone(self, phone: str) -> Customer | None:
        normalised = _normalise_phone(phone)
        if not normalised:
            return None
        for row in self._connect().execute("SELECT * FROM customers WHERE phone != ''"):
            if _normalise_phone(row["phone"]) == normalised:
                return self._row_to_customer(row)
        return None

    def list(self, limit: int = 50) -> list[Customer]:
        rows = self._connect().execute(
            "SELECT * FROM customers ORDER BY created_at DESC LIMIT ?", (limit,)
        ).fetchall()
        return [self._row_to_customer(row) for row in rows]

    def identities(self, customer_id: str) -> list[dict[str, str]]:
        rows = self._connect().execute(
            "SELECT channel, external_id, created_at FROM customer_identities "
            "WHERE customer_id = ? ORDER BY created_at",
            (customer_id,),
        ).fetchall()
        return [dict(row) for row in rows]

    def count(self) -> int:
        return int(self._connect().execute("SELECT COUNT(*) FROM customers").fetchone()[0])

    def delete(self, customer_id: str) -> bool:
        """Erase a customer and their identities (right to be forgotten).

        The transcript is kept: it is the operational record, not the
        customer's profile. Delete it separately if that is required too.
        """
        with self._lock:
            conn = self._connect()
            conn.execute(
                "DELETE FROM customer_identities WHERE customer_id = ?", (customer_id,)
            )
            cursor = conn.execute("DELETE FROM customers WHERE id = ?", (customer_id,))
            return cursor.rowcount > 0

    # -- writing ---------------------------------------------------------
    def upsert(
        self,
        *,
        channel: str,
        external_id: str,
        first_name: str = "",
        last_name: str = "",
        email: str = "",
        phone: str = "",
        social_profile: str = "",
        metadata: dict[str, Any] | None = None,
    ) -> tuple[Customer, bool]:
        """Create or update the customer behind ``(channel, external_id)``.

        Returns ``(customer, created)``. An existing customer is matched by
        identity first, then by email or phone, so the same person arriving
        through a second channel stays one record. Known fields are never
        overwritten with an empty value, and ``preferred_method`` is fixed at
        first contact.
        """
        channel = (channel or "").strip().lower()
        external_id = (external_id or "").strip()
        if not channel or not external_id:
            raise ValueError("channel and external_id are required")

        with self._lock:
            conn = self._connect()
            existing = self.find_by_identity(channel, external_id)
            created = False

            if existing is None:
                # The same person may be arriving through a new channel.
                candidate_email = email or (external_id if looks_like_email(external_id) else "")
                candidate_phone = phone or (external_id if looks_like_phone(external_id) else "")
                existing = self.find_by_email(candidate_email) or self.find_by_phone(candidate_phone)

            if existing is None:
                created = True
                customer_id = f"cus_{uuid.uuid4().hex[:12]}"
                now = _now()
                # The email address is known for an email channel even when the
                # customer never states it.
                seed_email = email or (external_id if looks_like_email(external_id) else "")
                conn.execute(
                    "INSERT INTO customers (id, channel, external_id, first_name, last_name, "
                    "email, phone, social_profile, preferred_method, created_at, updated_at, metadata) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        customer_id,
                        channel,
                        external_id,
                        (first_name or "").strip(),
                        (last_name or "").strip(),
                        _normalise_email(seed_email),
                        _normalise_phone(phone),
                        (social_profile or "").strip(),
                        method_for_channel(channel),
                        now,
                        now,
                        json.dumps(metadata) if metadata else None,
                    ),
                )
                conn.execute(
                    "INSERT OR IGNORE INTO customer_identities (channel, external_id, customer_id, created_at) "
                    "VALUES (?, ?, ?, ?)",
                    (channel, external_id, customer_id, now),
                )
                customer = self.get(customer_id)
                assert customer is not None
                return customer, created

            # Merge: never replace a known value with an empty one.
            updates: dict[str, str] = {}
            for name, value in (
                ("first_name", first_name),
                ("last_name", last_name),
                ("email", email),
                ("phone", phone),
                ("social_profile", social_profile),
            ):
                cleaned = (value or "").strip()
                if not cleaned:
                    continue
                if name == "email":
                    cleaned = _normalise_email(cleaned)
                elif name == "phone":
                    cleaned = _normalise_phone(cleaned)
                if cleaned and cleaned != getattr(existing, name):
                    updates[name] = cleaned

            if updates:
                assignments = ", ".join(f"{name} = ?" for name in updates)
                conn.execute(
                    f"UPDATE customers SET {assignments}, updated_at = ? WHERE id = ?",
                    (*updates.values(), _now(), existing.id),
                )

            conn.execute(
                "INSERT OR IGNORE INTO customer_identities (channel, external_id, customer_id, created_at) "
                "VALUES (?, ?, ?, ?)",
                (channel, external_id, existing.id, _now()),
            )

            customer = self.get(existing.id)
            assert customer is not None
            return customer, created
