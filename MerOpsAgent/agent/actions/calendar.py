"""Google Calendar tools: check availability, book, cancel."""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any

from ..clients import Clients, require_live_backend
from ..config import Settings
from ..context import get_turn_context
from ..customers import CustomerStore, split_display_name
from ..timeutil import parse_when
from ..tools import ToolRegistry


def _slots(start: datetime, end: datetime, duration: int, busy: list[dict[str, Any]]) -> list[dict[str, str]]:
    """Suggest free slots of `duration` minutes inside [start, end]."""
    busy_ranges: list[tuple[datetime, datetime]] = []
    for block in busy:
        raw_start = block.get("start")
        raw_end = block.get("end")
        if not raw_start or not raw_end:
            continue
        try:
            busy_ranges.append((datetime.fromisoformat(raw_start), datetime.fromisoformat(raw_end)))
        except ValueError:
            continue
    busy_ranges.sort()

    free: list[dict[str, str]] = []
    cursor = start
    step = timedelta(minutes=duration)
    while cursor + step <= end:
        slot_end = cursor + step
        clash = any(cursor < b_end and slot_end > b_start for b_start, b_end in busy_ranges)
        if not clash:
            free.append({"start": cursor.isoformat(), "end": slot_end.isoformat()})
        cursor = slot_end
    return free


def _current_customer_name(customers: CustomerStore | None) -> str:
    """The full name of the customer for the turn in progress, if known."""
    context = get_turn_context()
    if customers is not None and context.is_known:
        customer = customers.find_by_identity(context.channel, context.external_id)
        if customer is not None and customer.full_name:
            return customer.full_name
    if context.display_name:
        first, last = split_display_name(context.display_name)
        return " ".join(part for part in (first, last) if part)
    return ""


def booking_title(reason: str, customer_name: str) -> str:
    """Put the customer's full name after the booking reason.

    ``"Product demo - espresso machine"`` + ``"Taylor Torres"`` becomes
    ``"Product demo - espresso machine - Taylor Torres"``.  If the reason
    already contains the name, it is left untouched.
    """
    clean_reason = " ".join((reason or "").split())
    clean_name = " ".join((customer_name or "").split())
    if not clean_name:
        return clean_reason
    if clean_name.casefold() in clean_reason.casefold():
        return clean_reason
    return f"{clean_reason} - {clean_name}" if clean_reason else clean_name


def register_calendar_tools(
    registry: ToolRegistry,
    clients: Clients,
    settings: Settings,
    customers: CustomerStore | None = None,
) -> ToolRegistry:
    calendar = clients.calendar
    default_tz = settings.google_calendar_timezone or settings.timezone

    def check_availability(
        date: str,
        start_time: str = "09:00",
        end_time: str = "17:00",
        duration_minutes: int = 30,
        timezone: str = "",
    ) -> dict[str, Any]:
        """Check a calendar for free time and suggest bookable slots.

        Use it before booking anything. Returns the busy blocks inside the
        window and a list of free slots of `duration_minutes` each. Dates are
        YYYY-MM-DD and times are HH:MM in 24-hour clock.
        """
        # A free slot that is only free in a local file is worse than no
        # answer: the customer would be told a time that was never free.
        require_live_backend(
            clients,
            settings,
            kind="Google Calendar",
            backend=clients.calendar_backend,
        )
        tz = timezone or default_tz
        start = parse_when(date, start_time, tz)
        end = parse_when(date, end_time, tz)
        if end <= start:
            end = start + timedelta(hours=1)
        duration = max(15, min(int(duration_minutes), 480))

        status = calendar.free_busy(start, end, tz)
        busy = status.get("busy", [])
        return {
            "date": start.date().isoformat(),
            "timezone": tz,
            "window": {"start": start.isoformat(), "end": end.isoformat()},
            "duration_minutes": duration,
            "busy": busy,
            "free_slots": _slots(start, end, duration, busy),
            "is_free": not busy,
        }

    def create_booking(
        title: str,
        date: str,
        start_time: str,
        duration_minutes: int = 30,
        attendee_email: str = "",
        notes: str = "",
        timezone: str = "",
    ) -> dict[str, Any]:
        """Create a calendar event / booking.

        Use it only after the user has confirmed the date, time and attendee
        address. `attendee_email` is where the confirmation goes. The slot is
        checked for conflicts first; a busy slot fails instead of
        double-booking. Returns the event id and the event times.
        """
        tz = timezone or default_tz
        start = parse_when(date, start_time, tz)
        duration = max(15, min(int(duration_minutes), 480))
        end = start + timedelta(minutes=duration)

        require_live_backend(
            clients,
            settings,
            kind="Google Calendar",
            backend=clients.calendar_backend,
        )

        status = calendar.free_busy(start, end, tz)
        if status.get("busy"):
            return {
                "ok": False,
                "error": "slot_conflict",
                "message": "that slot is already busy - check availability for alternatives",
                "busy": status.get("busy", []),
            }

        effective_title = booking_title(title, _current_customer_name(customers))
        attendees = [attendee_email] if attendee_email else []
        event = calendar.create_event(
            effective_title,
            start,
            end,
            attendees=attendees,
            description=notes,
            tz_name=tz,
        )
        return {
            "ok": True,
            "event_id": event.get("id"),
            "title": event.get("summary", effective_title),
            "start": event.get("start") or start.isoformat(),
            "end": event.get("end") or end.isoformat(),
            "timezone": tz,
            "attendees": event.get("attendees", attendees),
            "link": event.get("html_link"),
        }

    def cancel_booking(event_id: str) -> dict[str, Any]:
        """Cancel a previously created booking by its event id.

        Destructive: only call it when the user explicitly asked to cancel a
        specific booking.
        """
        if not event_id.strip():
            raise ValueError("event_id is required")
        require_live_backend(
            clients,
            settings,
            kind="Google Calendar",
            backend=clients.calendar_backend,
        )
        result = calendar.delete_event(event_id.strip())
        return {"ok": True, "cancelled": result.get("deleted", True), "event_id": event_id}

    registry.add(
        "check_availability",
        "Check a calendar for free time on a date and suggest bookable slots. "
        "Use it before any booking. Returns busy blocks and free slots.",
        {
            "type": "object",
            "properties": {
                "date": {"type": "string", "description": "The date to check, YYYY-MM-DD.", "minLength": 8, "maxLength": 10},
                "start_time": {"type": "string", "description": "Start of the window, HH:MM 24-hour.", "default": "09:00"},
                "end_time": {"type": "string", "description": "End of the window, HH:MM 24-hour.", "default": "17:00"},
                "duration_minutes": {"type": "integer", "description": "Length of each suggested slot in minutes.", "minimum": 15, "maximum": 480, "default": 30},
                "timezone": {"type": "string", "description": "IANA timezone, e.g. 'Europe/Amsterdam'. Defaults to the configured timezone.", "default": ""},
            },
            "required": ["date"],
            "additionalProperties": False,
        },
        check_availability,
        tags=("calendar",),
    )

    registry.add(
        "create_booking",
        "Create a booking (calendar event) for the user. The slot is checked "
        "for conflicts first. Use only after the user confirmed the date, "
        "time and attendee address.",
        {
            "type": "object",
            "properties": {
                "title": {"type": "string", "description": "Booking reason/title, e.g. 'Product demo - espresso machine'. The customer's first and last name is appended after the reason automatically.", "minLength": 1, "maxLength": 200},
                "date": {"type": "string", "description": "The date of the booking, YYYY-MM-DD.", "minLength": 8, "maxLength": 10},
                "start_time": {"type": "string", "description": "Start time, HH:MM 24-hour.", "minLength": 4, "maxLength": 5},
                "duration_minutes": {"type": "integer", "description": "Duration in minutes.", "minimum": 15, "maximum": 480, "default": 30},
                "attendee_email": {"type": "string", "description": "Email address of the person the booking is for. Confirmation is sent here.", "default": ""},
                "notes": {"type": "string", "description": "Optional notes to attach to the booking.", "default": "", "maxLength": 2000},
                "timezone": {"type": "string", "description": "IANA timezone of the booking. Defaults to the configured timezone.", "default": ""},
            },
            "required": ["title", "date", "start_time"],
            "additionalProperties": False,
        },
        create_booking,
        dangerous=True,
        tags=("calendar",),
    )

    registry.add(
        "cancel_booking",
        "Cancel a booking by its event id. Destructive - call it only when the "
        "user explicitly asks to cancel a specific booking.",
        {
            "type": "object",
            "properties": {
                "event_id": {"type": "string", "description": "The event id returned by create_booking.", "minLength": 1, "maxLength": 128},
            },
            "required": ["event_id"],
            "additionalProperties": False,
        },
        cancel_booking,
        dangerous=True,
        tags=("calendar",),
    )
    return registry
