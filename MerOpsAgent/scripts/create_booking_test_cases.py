"""Create the Google Calendar demo bookings for the email test cases.

Reads the booking requests from ``data/email_test_cases.json`` and creates a
60-minute "Product demo - <product> - <First Last>" event on the support
account's primary Google Calendar for each one.  Existing events for the same
case/time are skipped, so the script is safe to rerun.

    python scripts/create_booking_test_cases.py --dry-run
    python scripts/create_booking_test_cases.py

Results are written to ``data/email_test_case_bookings.json``.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from agent.config import load_settings  # noqa: E402
from agent.integrations.google_calendar import RealCalendarClient  # noqa: E402
from agent.integrations.google_oauth import GoogleAuth  # noqa: E402

DEFAULT_FIXTURE = PROJECT_ROOT / "data" / "email_test_cases.json"
DEFAULT_LOG = PROJECT_ROOT / "data" / "email_test_case_bookings.json"


def booking_cases(path: Path) -> list[dict[str, Any]]:
    document = json.loads(path.read_text(encoding="utf-8"))
    return [
        case
        for case in document.get("test_cases", [])
        if case.get("booking_requested") and case.get("booking")
    ]


def event_start_local(event: dict[str, Any], tz_name: str) -> datetime | None:
    raw = event.get("start")
    if not raw:
        return None
    try:
        parsed = datetime.fromisoformat(raw)
    except ValueError:
        return None
    tz = ZoneInfo(tz_name)
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=tz)
    return parsed.astimezone(tz)


def find_existing(
    events: list[dict[str, Any]],
    *,
    summary: str,
    start: datetime,
    tz_name: str,
) -> dict[str, Any] | None:
    for event in events:
        if event.get("summary") != summary:
            continue
        existing_start = event_start_local(event, tz_name)
        if existing_start is not None and existing_start == start:
            return event
    return None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture", type=Path, default=DEFAULT_FIXTURE)
    parser.add_argument("--log", type=Path, default=DEFAULT_LOG)
    parser.add_argument("--calendar-id", default="", help="Defaults to GOOGLE_CALENDAR_ID.")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    settings = load_settings()
    calendar_id = args.calendar_id or settings.google_calendar_id or "primary"
    cases = booking_cases(args.fixture)
    if not cases:
        print("No booking cases found.")
        return 0

    auth = GoogleAuth(
        settings.google_token_path,
        settings.google_client_id,
        settings.google_client_secret,
    )
    if not auth.configured():
        print("No Google credentials configured - run 'python -m agent.main auth-google'.")
        return 1
    calendar = RealCalendarClient(calendar_id, auth)

    parsed_cases: list[tuple[dict[str, Any], datetime, datetime]] = []
    for case in cases:
        booking = case["booking"]
        tz = ZoneInfo(booking["timezone"])
        start = datetime.fromisoformat(f"{booking['date']}T{booking['start_time']}:00").replace(tzinfo=tz)
        end = start + timedelta(minutes=int(booking["duration_minutes"]))
        parsed_cases.append((case, start, end))

    range_start = min(start for _, start, _ in parsed_cases) - timedelta(days=1)
    range_end = max(end for _, _, end in parsed_cases) + timedelta(days=1)
    existing_events = calendar.list_events(range_start, range_end)

    if args.dry_run:
        print(f"dry run: {len(cases)} booking(s) on calendar {calendar_id}")
        for case, start, end in parsed_cases:
            booking = case["booking"]
            existing = find_existing(
                existing_events,
                summary=booking["topic"],
                start=start,
                tz_name=booking["timezone"],
            )
            status = "exists" if existing else "would create"
            print(
                f"  {case['id']} | {start.isoformat()} -> {end.isoformat()} "
                f"| {booking['topic']} | {status}"
            )
        return 0

    results: list[dict[str, Any]] = []
    for case, start, end in parsed_cases:
        booking = case["booking"]
        result: dict[str, Any] = {
            "id": case["id"],
            "title": booking["topic"],
            "date": booking["date"],
            "start": start.isoformat(),
            "end": end.isoformat(),
            "timezone": booking["timezone"],
            "attendee": booking["attendee_email"],
            "status": "pending",
        }
        try:
            existing = find_existing(
                existing_events,
                summary=booking["topic"],
                start=start,
                tz_name=booking["timezone"],
            )
            if existing is not None:
                result.update(
                    {
                        "status": "skipped_existing",
                        "event_id": existing.get("id"),
                        "link": existing.get("html_link"),
                    }
                )
                results.append(result)
                continue

            free_busy = calendar.free_busy(start, end, booking["timezone"])
            busy = free_busy.get("busy", [])
            if busy:
                result.update({"status": "conflict", "busy": busy})
                results.append(result)
                continue

            description = (
                f"MerOps email test case {case['id']} - product demo booking.\n"
                f"Customer: {case['name']} <{case['email']}>\n"
                f"Product: {booking['product_name']} ({booking['product_id']})\n"
                f"Requested in: {case['inquiry']['subject']}"
            )
            event = calendar.create_event(
                booking["topic"],
                start,
                end,
                attendees=[booking["attendee_email"]],
                description=description,
                tz_name=booking["timezone"],
            )
            result.update(
                {
                    "status": "created",
                    "event_id": event.get("id"),
                    "link": event.get("html_link"),
                    "cloud_start": event.get("start"),
                    "cloud_end": event.get("end"),
                }
            )
            existing_events.append(
                {
                    "id": event.get("id"),
                    "summary": event.get("summary", booking["topic"]),
                    "start": event.get("start") or start.isoformat(),
                    "end": event.get("end") or end.isoformat(),
                    "html_link": event.get("html_link"),
                    "attendees": event.get("attendees", [booking["attendee_email"]]),
                }
            )
        except Exception as exc:  # noqa: BLE001
            result.update({"status": "failed", "error": f"{type(exc).__name__}: {exc}"})
        results.append(result)

    ok_statuses = {"created", "skipped_existing"}
    succeeded = sum(1 for result in results if result["status"] in ok_statuses)
    failed = len(results) - succeeded
    log_document = {
        "completed_at": datetime.now(tz=ZoneInfo(settings.timezone)).isoformat(),
        "calendar_id": calendar_id,
        "total": len(results),
        "succeeded": succeeded,
        "failed": failed,
        "results": results,
    }
    args.log.parent.mkdir(parents=True, exist_ok=True)
    args.log.write_text(json.dumps(log_document, indent=2) + "\n", encoding="utf-8")
    print(f"Bookings ready: {succeeded}/{len(results)} on calendar {calendar_id} (failed: {failed})")
    if failed:
        for result in results:
            if result["status"] not in ok_statuses:
                print(f"  FAILED {result['id']}: {result.get('error', result['status'])}")
        return 1
    print(f"Booking log: {args.log}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
