"""Show the last few mails in the real inbox (used to verify reports)."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import email  # noqa: E402
import imaplib  # noqa: E402

from agent.channels.email import _decode, _plain_body  # noqa: E402
from agent.config import load_settings  # noqa: E402


def main() -> int:
    count = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    settings = load_settings()
    connection = imaplib.IMAP4_SSL(settings.email_imap_host, settings.email_imap_port)
    connection.login(settings.email_imap_user, settings.email_imap_password)
    connection.select("INBOX")
    status, data = connection.search(None, "ALL")
    ids = data[0].split() if data and data[0] else []
    print(f"inbox messages: {len(ids)}")
    for number in ids[-count:]:
        status, payload = connection.fetch(number, "(BODY.PEEK[])")
        if not payload or not isinstance(payload[0], tuple):
            continue
        message = email.message_from_bytes(payload[0][1])
        print("-" * 70)
        print("From   :", _decode(message.get("From")))
        print("Subject:", _decode(message.get("Subject")))
        print("Date   :", message.get("Date"))
        print("Body   :", " | ".join(_plain_body(message).strip().splitlines())[:600])
    connection.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
