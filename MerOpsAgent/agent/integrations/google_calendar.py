"""Google Calendar client.

Two implementations behind one interface:

- ``RealCalendarClient`` talks to the Google Calendar REST API.
- ``StubCalendarClient`` keeps events in a local JSON file.

The stub exists so the whole agent - including booking - can run offline,
in tests and in CI without Google credentials. The tool layer does not know
which one it is talking to.
"""

from __future__ import annotations

import json
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .google_oauth import GoogleAuth
from .http import request_json


class CalendarError(RuntimeError):
    """Raised when the calendar API rejects a request."""


class CalendarClient:
    """Interface shared by the real and stub clients."""

    def free_busy(self, start: datetime, end: datetime, tz_name: str = "UTC") -> dict[str, Any]:
        raise NotImplementedError

    def list_events(self, start: datetime, end: datetime) -> list[dict[str, Any]]:
        raise NotImplementedError

    def create_event(
        self,
        summary: str,
        start: datetime,
        end: datetime,
        *,
        attendees: list[str] | None = None,
        description: str = "",
        location: str = "",
        tz_name: str = "UTC",
    ) -> dict[str, Any]:
        raise NotImplementedError

    def delete_event(self, event_id: str) -> dict[str, Any]:
        raise NotImplementedError


def _as_aware(value: datetime) -> datetime:
    """Treat a naive datetime as UTC so comparisons never blow up."""
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value


def _busy_intervals(events: list[dict[str, Any]], start: datetime, end: datetime) -> list[dict[str, Any]]:
    start = _as_aware(start)
    end = _as_aware(end)
    busy: list[dict[str, Any]] = []
    for event in events:
        raw_start = event.get("start") or ""
        raw_end = event.get("end") or ""
        if not raw_start or not raw_end:
            continue
        try:
            event_start = _as_aware(datetime.fromisoformat(raw_start))
            event_end = _as_aware(datetime.fromisoformat(raw_end))
        except ValueError:
            continue
        if event_start < end and event_end > start:
            busy.append({"start": raw_start, "end": raw_end, "summary": event.get("summary", "")})
    busy.sort(key=lambda item: item["start"])
    return busy


class RealCalendarClient(CalendarClient):
    """Google Calendar REST API (free/busy + events)."""

    BASE = "https://www.googleapis.com/calendar/v3"

    def __init__(self, calendar_id: str, auth: GoogleAuth) -> None:
        self.calendar_id = calendar_id
        self.auth = auth

    def _headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self.auth.access_token()}"}

    def free_busy(self, start: datetime, end: datetime, tz_name: str = "UTC") -> dict[str, Any]:
        url = f"{self.BASE}/freeBusy"
        payload = {
            "timeMin": start.isoformat(),
            "timeMax": end.isoformat(),
            "timeZone": tz_name,
            "items": [{"id": self.calendar_id}],
        }
        response = request_json("POST", url, headers=self._headers(), payload=payload)
        calendars = response.get("calendars", {})
        entry = calendars.get(self.calendar_id, {})
        busy = entry.get("busy", [])
        errors = entry.get("errors")
        if errors:
            raise CalendarError(f"calendar free/busy failed: {json.dumps(errors)[:300]}")
        return {
            "calendar_id": self.calendar_id,
            "time_min": start.isoformat(),
            "time_max": end.isoformat(),
            "busy": busy,
            "free": not busy,
        }

    def list_events(self, start: datetime, end: datetime) -> list[dict[str, Any]]:
        url = f"{self.BASE}/calendars/{self.calendar_id}/events"
        params = urllib_params(
            {
                "timeMin": start.isoformat(),
                "timeMax": end.isoformat(),
                "singleEvents": "true",
                "orderBy": "startTime",
                "maxResults": "50",
            }
        )
        response = request_json("GET", f"{url}?{params}", headers=self._headers())
        events: list[dict[str, Any]] = []
        for item in response.get("items", []):
            events.append(
                {
                    "id": item.get("id"),
                    "summary": item.get("summary", ""),
                    "start": (item.get("start") or {}).get("dateTime"),
                    "end": (item.get("end") or {}).get("dateTime"),
                    "attendees": [a.get("email") for a in item.get("attendees", [])],
                    "html_link": item.get("htmlLink"),
                }
            )
        return events

    def create_event(
        self,
        summary: str,
        start: datetime,
        end: datetime,
        *,
        attendees: list[str] | None = None,
        description: str = "",
        location: str = "",
        tz_name: str = "UTC",
    ) -> dict[str, Any]:
        url = f"{self.BASE}/calendars/{self.calendar_id}/events"
        payload: dict[str, Any] = {
            "summary": summary,
            "description": description,
            "location": location,
            "start": {"dateTime": start.isoformat(), "timeZone": tz_name},
            "end": {"dateTime": end.isoformat(), "timeZone": tz_name},
        }
        if attendees:
            payload["attendees"] = [{"email": address} for address in attendees]
        response = request_json("POST", url, headers=self._headers(), payload=payload)
        return {
            "id": response.get("id"),
            "summary": response.get("summary", summary),
            "start": (response.get("start") or {}).get("dateTime"),
            "end": (response.get("end") or {}).get("dateTime"),
            "attendees": [a.get("email") for a in response.get("attendees", [])],
            "html_link": response.get("htmlLink"),
            "status": response.get("status"),
        }

    def delete_event(self, event_id: str) -> dict[str, Any]:
        url = f"{self.BASE}/calendars/{self.calendar_id}/events/{event_id}"
        request_json("DELETE", url, headers=self._headers())
        return {"id": event_id, "deleted": True}


class StubCalendarClient(CalendarClient):
    """Local JSON calendar used when no Google credentials are configured."""

    def __init__(self, path: Path | str) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self.events: list[dict[str, Any]] = []
        self._load()

    def _load(self) -> None:
        if not self.path.exists():
            self.events = []
            return
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            self.events = list(data.get("events", []))
        except (OSError, json.JSONDecodeError):
            self.events = []

    def _save(self) -> None:
        self.path.write_text(json.dumps({"events": self.events}, indent=2), encoding="utf-8")

    def free_busy(self, start: datetime, end: datetime, tz_name: str = "UTC") -> dict[str, Any]:
        with self._lock:
            self._load()
            busy = _busy_intervals(self.events, start, end)
        return {
            "calendar_id": "stub",
            "time_min": start.isoformat(),
            "time_max": end.isoformat(),
            "busy": busy,
            "free": not busy,
            "backend": "stub",
        }

    def list_events(self, start: datetime, end: datetime) -> list[dict[str, Any]]:
        with self._lock:
            self._load()
            return [e for e in self.events if _busy_intervals([e], start, end)]

    def create_event(
        self,
        summary: str,
        start: datetime,
        end: datetime,
        *,
        attendees: list[str] | None = None,
        description: str = "",
        location: str = "",
        tz_name: str = "UTC",
    ) -> dict[str, Any]:
        event = {
            "id": f"stub_{uuid.uuid4().hex[:12]}",
            "summary": summary,
            "start": start.isoformat(),
            "end": end.isoformat(),
            "attendees": attendees or [],
            "description": description,
            "location": location,
            "html_link": None,
            "status": "confirmed",
            "backend": "stub",
        }
        with self._lock:
            self._load()
            self.events.append(event)
            self._save()
        return {k: v for k, v in event.items() if k != "backend"}

    def delete_event(self, event_id: str) -> dict[str, Any]:
        with self._lock:
            self._load()
            before = len(self.events)
            self.events = [e for e in self.events if e.get("id") != event_id]
            self._save()
        return {"id": event_id, "deleted": len(self.events) != before}


def urllib_params(params: dict[str, str]) -> str:
    import urllib.parse

    return urllib.parse.urlencode(params)
