"""Email header helpers.

An email header value may not contain a bare CR or LF. RFC 5322 solves long
headers by *folding* them across lines, and Python's ``email`` parser keeps
that folding inside the value:

    Subject: Request for a quote on the Burr Grinder G5\\r\\n for our new office

Assigning that to ``message["Subject"]`` raises
``ValueError: Header values may not contain linefeed or carriage return
characters``. Every value that goes into a header has to be unfolded and
sanitised first.
"""

from __future__ import annotations

import re

# CRLF (or a bare CR/LF) followed by optional folding whitespace.
_UNFOLD_RE = re.compile(r"\r\n[ \t]*|\r[ \t]*|\n[ \t]*")
_CONTROL_RE = re.compile(r"[\x00-\x1f\x7f]")
_WHITESPACE_RE = re.compile(r"\s+")


def unfold(value: str | None) -> str:
    """Undo RFC 5322 header folding.

    ``"one\\r\\n two"`` becomes ``"one two"``.
    """
    if not value:
        return ""
    return _UNFOLD_RE.sub(" ", value)


def sanitize_header(value: str | None, *, max_length: int | None = None) -> str:
    """Make a value safe to place in an email header.

    Unfolds, removes control characters and collapses whitespace. Returns
    an empty string for an empty input, never ``None``.
    """
    if not value:
        return ""
    text = unfold(value)
    text = _CONTROL_RE.sub("", text)
    text = _WHITESPACE_RE.sub(" ", text).strip()
    if max_length is not None and len(text) > max_length:
        text = text[:max_length].rstrip()
    return text


def sanitize_address(value: str | None, *, max_length: int = 320) -> str:
    """Sanitise a recipient list (``a@x.com, b@y.com``)."""
    return sanitize_header(value, max_length=max_length)


def sanitize_subject(value: str | None, *, max_length: int = 998) -> str:
    """Sanitise a subject line, keeping the ``Re:`` prefix intact."""
    return sanitize_header(value, max_length=max_length)
