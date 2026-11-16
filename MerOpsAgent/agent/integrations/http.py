"""Tiny JSON HTTP helper (stdlib only).

Every outbound call in the project goes through here so retries, timeouts and
error shapes are consistent.
"""

from __future__ import annotations

import json
import random
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any

USER_AGENT = "MerOpsAgent/0.1 (+https://example.invalid/merops-agent)"


class HttpError(RuntimeError):
    """Raised for non-2xx responses."""

    def __init__(self, status: int, body: str, url: str) -> None:
        super().__init__(f"HTTP {status} for {url}: {body[:400]}")
        self.status = status
        self.body = body
        self.url = url

    @property
    def retryable(self) -> bool:
        return self.status == 429 or self.status >= 500


def request_json(
    method: str,
    url: str,
    *,
    headers: dict[str, str] | None = None,
    payload: Any = None,
    form: dict[str, str] | None = None,
    timeout: float = 30.0,
    max_retries: int = 3,
) -> Any:
    """Perform a JSON request and return the decoded body."""
    data: bytes | None = None
    all_headers = {"User-Agent": USER_AGENT, "Accept": "application/json"}

    if form is not None:
        data = urllib.parse.urlencode(form).encode("utf-8")
        all_headers["Content-Type"] = "application/x-www-form-urlencoded"
    elif payload is not None:
        data = json.dumps(payload).encode("utf-8")
        all_headers["Content-Type"] = "application/json"

    if headers:
        all_headers.update(headers)

    last: Exception | None = None
    for attempt in range(max_retries):
        request = urllib.request.Request(url, data=data, method=method.upper(), headers=all_headers)
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                body = response.read().decode("utf-8", "replace")
            if not body.strip():
                return {}
            return json.loads(body)
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", "replace")
            last = HttpError(exc.code, detail, url)
            if not last.retryable or attempt == max_retries - 1:
                raise last from exc
        except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
            last = exc
            if attempt == max_retries - 1:
                raise
        time.sleep(min(2**attempt, 8) * (0.5 + random.random() / 2))

    raise last if last else RuntimeError("request failed")
