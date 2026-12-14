"""Shared SQLite connections.

The session store and the customer store live in the same database file. If
each opened its own connection, Windows would refuse to delete or replace the
file while it was open - and two writers on one file invite lock contention.

So there is one connection per (thread, database file), shared by every store.
"""

from __future__ import annotations

import atexit
import sqlite3
import threading
from pathlib import Path

_local = threading.local()
_lock = threading.RLock()
_open: list[tuple[str, sqlite3.Connection]] = []


def connect(db_path: Path | str, *, timeout: float = 15.0) -> sqlite3.Connection:
    """The connection for this thread and database, created on first use."""
    key = str(Path(db_path))
    cache = getattr(_local, "cache", None)
    if cache is None:
        cache = {}
        _local.cache = cache

    conn = cache.get(key)
    if conn is None:
        conn = sqlite3.connect(key, timeout=timeout, isolation_level=None)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA foreign_keys=ON")
        cache[key] = conn
        with _lock:
            _open.append((key, conn))
    return conn


def close_all(db_path: Path | str | None = None) -> None:
    """Close connections for one database, or for all of them."""
    global _open
    key = str(Path(db_path)) if db_path is not None else None
    with _lock:
        if key is None:
            items = list(_open)
            _open.clear()
        else:
            items = [(p, c) for p, c in _open if p == key]
            _open = [(p, c) for p, c in _open if p != key]
        cache = getattr(_local, "cache", None)
        if cache:
            for path in list(cache):
                if key is None or path == key:
                    cache.pop(path, None)

    for _path, conn in items:
        try:
            conn.close()
        except Exception:  # noqa: BLE001
            pass


atexit.register(close_all)
