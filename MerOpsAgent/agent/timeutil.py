"""Time helpers shared by the calendar, email and channel layers.

Everything the agent reasons about is timezone-aware. The configured timezone
is the default; a request may override it.
"""

from __future__ import annotations

from datetime import datetime, time, timedelta, timezone
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

DEFAULT_TZ = "UTC"

# Common abbreviations people actually put in a config file. `ZoneInfo` only
# knows IANA names, so "EDT" or "ET" would otherwise fall back to UTC.
# Eastern Time maps to America/Toronto, which follows daylight saving.
TIMEZONE_ALIASES: dict[str, str] = {
    "UTC": "UTC",
    "GMT": "UTC",
    "Z": "UTC",
    "EDT": "America/Toronto",
    "EST": "America/Toronto",
    "ET": "America/Toronto",
    "CANADA/EASTERN": "America/Toronto",
    "CANADA EASTERN": "America/Toronto",
    "CST": "America/Chicago",
    "CDT": "America/Chicago",
    "MST": "America/Denver",
    "MDT": "America/Denver",
    "PST": "America/Los_Angeles",
    "PDT": "America/Los_Angeles",
    "BST": "Europe/London",
    "CET": "Europe/Paris",
    "CEST": "Europe/Paris",
    "EET": "Europe/Athens",
    "EEST": "Europe/Athens",
    "IST": "Europe/Dublin",
    "JST": "Asia/Tokyo",
    "AEST": "Australia/Sydney",
    "AEDT": "Australia/Sydney",
    "SAST": "Africa/Johannesburg",
}

ZONEINFO_AVAILABLE = True
try:
    ZoneInfo("UTC")
except Exception:  # noqa: BLE001 - no tz database on this machine
    ZONEINFO_AVAILABLE = False


def zone(name: str | None = None) -> ZoneInfo:
    """Return a tzinfo for ``name``, falling back to UTC.

    Abbreviations such as ``EDT`` are resolved to their IANA zone first.
    Windows has no system timezone database, so ``ZoneInfo`` can fail there
    unless the ``tzdata`` package is installed. Falling back to UTC keeps the
    agent running instead of crashing on a date calculation.
    """
    if not name:
        name = DEFAULT_TZ
    key = name.strip()
    resolved = TIMEZONE_ALIASES.get(key.upper(), key)
    try:
        return ZoneInfo(resolved)
    except (ZoneInfoNotFoundError, ValueError, KeyError):
        return timezone.utc


def resolve_timezone_name(name: str | None = None) -> str:
    """The IANA name a configured timezone resolves to."""
    if not name:
        return DEFAULT_TZ
    key = name.strip()
    return TIMEZONE_ALIASES.get(key.upper(), key)


def zone_for(name: str | None, fallback: str | None = None) -> tuple[Any, str]:
    """Resolve a zone name to ``(tzinfo, resolved_name)``.

    An unknown name falls back to ``fallback`` (and then to UTC), so a typo
    never silently changes the answer - the resolved name says what was used.
    """
    requested = (name or "").strip()
    if not requested and fallback:
        # No zone asked for: use the configured one.
        requested = fallback.strip()
    resolved = resolve_timezone_name(requested)
    try:
        return ZoneInfo(resolved), resolved
    except (ZoneInfoNotFoundError, ValueError, KeyError):
        pass

    if fallback:
        fallback_resolved = resolve_timezone_name(fallback)
        try:
            return ZoneInfo(fallback_resolved), fallback_resolved
        except (ZoneInfoNotFoundError, ValueError, KeyError):
            pass
    return timezone.utc, resolved


def parse_time_of_day(value: str) -> time:
    """Parse 'HH:MM', 'H:MM', 'HH:MM:SS' or 'HHMM' into a time."""
    raw = (value or "").strip()
    if not raw:
        raise ValueError("empty time")
    for fmt in ("%H:%M", "%H:%M:%S", "%I:%M %p", "%I:%M%p"):
        try:
            return datetime.strptime(raw, fmt).time()
        except ValueError:
            continue
    if raw.isdigit() and len(raw) in (3, 4):
        raw = f"{raw[:-2]}:{raw[-2:]}"
        try:
            return datetime.strptime(raw, "%H:%M").time()
        except ValueError as exc:
            raise ValueError(f"could not parse time '{value}'") from exc
    raise ValueError(f"could not parse time '{value}' (use HH:MM)")


def parse_when(date_value: str, time_value: str = "", tz_name: str | None = None) -> datetime:
    """Combine a date and an optional time into an aware datetime."""
    tz = zone(tz_name)
    date_text = (date_value or "").strip()
    if not date_text:
        raise ValueError("date is required")

    for fmt in ("%Y-%m-%d", "%d/%m/%Y", "%m/%d/%Y", "%Y/%m/%d", "%d-%m-%Y"):
        try:
            day = datetime.strptime(date_text, fmt).date()
            break
        except ValueError:
            continue
    else:
        try:
            day = datetime.fromisoformat(date_text).date()
        except ValueError as exc:
            raise ValueError(f"could not parse date '{date_value}' (use YYYY-MM-DD)") from exc

    clock = parse_time_of_day(time_value) if time_value else time(0, 0)
    return datetime.combine(day, clock, tzinfo=tz)


def to_rfc3339(value: datetime) -> str:
    """Format an aware datetime the way the Google APIs expect."""
    return value.isoformat()


def now(tz_name: str | None = None) -> datetime:
    return datetime.now(zone(tz_name))


def humanize(value: datetime) -> str:
    return value.strftime("%Y-%m-%d %H:%M %Z")


def relative_day(base: datetime, days: int) -> datetime:
    return base + timedelta(days=days)
