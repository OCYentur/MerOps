"""Deliver the generated customer email test cases to the MerOps support mailbox.

Two transports are available:

* ``imap`` (default) appends each inbound customer message directly to the
  configured IMAP INBOX.  This preserves the dummy ``From`` address exactly
  (``meropstestcase001@test.com``), which Gmail SMTP otherwise rewrites to
  the authenticated mailbox when the address is not a configured alias.  The
  messages land as real, unread inbox messages, ready for the email channel
  or an agent process to consume.
* ``smtp`` sends each message through the configured SMTP server.  Use this
  when the SMTP server permits arbitrary sender addresses.

Examples::

    python scripts/send_email_test_cases.py --dry-run
    python scripts/send_email_test_cases.py --transport imap
    python scripts/send_email_test_cases.py --transport smtp --case 001 --case 002

The fixture is never modified.  Delivery results are written to
``data/email_test_case_delivery.json`` (use ``--log`` to override).
"""

from __future__ import annotations

import argparse
import email
import imaplib
import json
import smtplib
import ssl
import sys
import time
import uuid
from datetime import datetime, timezone
from email.message import EmailMessage
from email.utils import formatdate, make_msgid
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from agent.channels.email import _decode  # noqa: E402
from agent.config import load_settings  # noqa: E402

DEFAULT_FIXTURE = PROJECT_ROOT / "data" / "email_test_cases.json"
DEFAULT_LOG = PROJECT_ROOT / "data" / "email_test_case_delivery.json"
TEST_CASE_HEADER = "X-MerOps-Test-Case"


def load_cases(path: Path) -> list[dict[str, Any]]:
    document = json.loads(path.read_text(encoding="utf-8"))
    cases = document.get("test_cases", [])
    if not isinstance(cases, list):
        raise ValueError(f"no test_cases list in {path}")
    return cases


def select_cases(cases: list[dict[str, Any]], wanted: list[str]) -> list[dict[str, Any]]:
    if not wanted:
        return cases
    wanted_set = {str(item).lower() for item in wanted}
    selected = []
    for case in cases:
        identifiers = {
            str(case.get("id", "")).lower(),
            str(case.get("email", "")).lower(),
            f"{int(case.get('case_number', 0)):03d}",
            str(case.get("case_number", "")),
        }
        if identifiers & wanted_set:
            selected.append(case)
    missing = sorted(wanted_set - {
        identifier
        for case in selected
        for identifier in (
            str(case.get("id", "")).lower(),
            str(case.get("email", "")).lower(),
            f"{int(case.get('case_number', 0)):03d}",
            str(case.get("case_number", "")),
        )
    })
    if missing:
        raise ValueError(f"unknown test case(s): {', '.join(missing)}")
    return selected


def build_message(case: dict[str, Any], to_address: str, run_id: str) -> EmailMessage:
    inquiry = case["inquiry"]
    message = EmailMessage()
    message["From"] = inquiry["from"]
    message["To"] = to_address
    message["Reply-To"] = case["email"]
    message["Subject"] = inquiry["subject"]
    message[TEST_CASE_HEADER] = case["id"]
    message["X-MerOps-Test-Run"] = run_id
    message["Date"] = formatdate(localtime=True)
    message["Message-ID"] = make_msgid(domain="test.com")
    message.set_content(inquiry["body"])
    return message


def existing_test_case_ids(connection: imaplib.IMAP4_SSL) -> set[str]:
    """Return case ids already present in the INBOX (for ``--skip-existing``)."""
    status, data = connection.search(None, "ALL")
    if status != "OK" or not data or not data[0]:
        return set()
    found: set[str] = set()
    numbers = data[0].split()
    for number in numbers:
        status, payload = connection.fetch(number, "(BODY.PEEK[HEADER.FIELDS (X-MerOps-Test-Case)])")
        if status != "OK" or not payload:
            continue
        header_bytes = b""
        for part in payload:
            if isinstance(part, tuple):
                header_bytes = part[1]
                break
        if not header_bytes:
            continue
        parsed = email.message_from_bytes(header_bytes)
        case_id = _decode(parsed.get(TEST_CASE_HEADER)).strip()
        if case_id:
            found.add(case_id)
    return found


def deliver_imap(
    cases: list[dict[str, Any]],
    *,
    settings: Any,
    to_address: str,
    run_id: str,
    skip_existing: bool,
    delay: float,
) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    connection = imaplib.IMAP4_SSL(settings.email_imap_host, settings.email_imap_port)
    try:
        connection.login(settings.email_imap_user, settings.email_imap_password)
        connection.select("INBOX")
        already = existing_test_case_ids(connection) if skip_existing else set()
        for case in cases:
            result: dict[str, Any] = {
                "id": case["id"],
                "email": case["email"],
                "to": to_address,
                "subject": case["inquiry"]["subject"],
                "status": "pending",
            }
            if case["id"] in already:
                result["status"] = "skipped_existing"
                results.append(result)
                continue
            message = build_message(case, to_address, run_id)
            try:
                status, data = connection.append(
                    "INBOX",
                    "",
                    imaplib.Time2Internaldate(time.time()),
                    message.as_bytes(),
                )
                result["status"] = "appended" if status == "OK" else "failed"
                result["server_response"] = " ".join(
                    part.decode("utf-8", "replace") if isinstance(part, bytes) else str(part)
                    for part in (data or [])
                )
            except Exception as exc:  # noqa: BLE001
                result["status"] = "failed"
                result["error"] = f"{type(exc).__name__}: {exc}"
            results.append(result)
            if delay:
                time.sleep(delay)
    finally:
        try:
            connection.logout()
        except Exception:  # noqa: BLE001
            pass
    return results


def deliver_smtp(
    cases: list[dict[str, Any]],
    *,
    settings: Any,
    to_address: str,
    run_id: str,
    delay: float,
) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    with smtplib.SMTP(settings.email_smtp_host, settings.email_smtp_port, timeout=30) as server:
        server.ehlo()
        if settings.email_smtp_starttls:
            server.starttls(context=ssl.create_default_context())
            server.ehlo()
        if settings.email_smtp_user:
            server.login(settings.email_smtp_user, settings.email_smtp_password)
        for case in cases:
            message = build_message(case, to_address, run_id)
            result: dict[str, Any] = {
                "id": case["id"],
                "email": case["email"],
                "to": to_address,
                "subject": case["inquiry"]["subject"],
                "status": "pending",
            }
            try:
                refused = server.send_message(message)
                result["status"] = "sent" if not refused else "failed"
                if refused:
                    result["error"] = f"refused: {refused}"
            except Exception as exc:  # noqa: BLE001
                result["status"] = "failed"
                result["error"] = f"{type(exc).__name__}: {exc}"
            results.append(result)
            if delay:
                time.sleep(delay)
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture", type=Path, default=DEFAULT_FIXTURE)
    parser.add_argument("--log", type=Path, default=DEFAULT_LOG)
    parser.add_argument("--transport", choices=("imap", "smtp"), default="imap")
    parser.add_argument(
        "--to",
        default="",
        help="Support mailbox address. Defaults to AGENT_SUPPORT_EMAIL from .env.",
    )
    parser.add_argument("--case", action="append", default=[], help="Case number/id/email; repeatable.")
    parser.add_argument("--skip-existing", action="store_true", help="Skip cases already in the IMAP INBOX.")
    parser.add_argument("--delay", type=float, default=0.2, help="Pause between deliveries (seconds).")
    parser.add_argument("--dry-run", action="store_true", help="Print the selected cases without sending.")
    args = parser.parse_args(argv)

    settings = load_settings()
    cases = load_cases(args.fixture)
    selected = select_cases(cases, args.case)
    to_address = args.to or settings.support_email or "support@merops.example"
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:8]

    if args.dry_run:
        print(f"dry run: {len(selected)} case(s) would go to {to_address} via {args.transport}")
        for case in selected:
            print(f"  {case['id']} | {case['email']} | {case['inquiry']['subject']}")
        return 0

    if args.transport == "imap":
        results = deliver_imap(
            selected,
            settings=settings,
            to_address=to_address,
            run_id=run_id,
            skip_existing=args.skip_existing,
            delay=args.delay,
        )
    else:
        results = deliver_smtp(
            selected,
            settings=settings,
            to_address=to_address,
            run_id=run_id,
            delay=args.delay,
        )

    ok_statuses = {"appended", "sent", "skipped_existing"}
    succeeded = sum(1 for result in results if result["status"] in ok_statuses)
    failed = len(results) - succeeded
    log_document = {
        "run_id": run_id,
        "completed_at": datetime.now(timezone.utc).isoformat(),
        "transport": args.transport,
        "support_email": to_address,
        "total": len(results),
        "succeeded": succeeded,
        "failed": failed,
        "results": results,
    }
    args.log.parent.mkdir(parents=True, exist_ok=True)
    args.log.write_text(json.dumps(log_document, indent=2) + "\n", encoding="utf-8")

    print(
        f"Delivered {succeeded}/{len(results)} test case(s) to {to_address} "
        f"via {args.transport} (failed: {failed})"
    )
    if failed:
        for result in results:
            if result["status"] not in ok_statuses:
                print(f"  FAILED {result['id']}: {result.get('error', result['status'])}")
        return 1
    print(f"Delivery log: {args.log}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
