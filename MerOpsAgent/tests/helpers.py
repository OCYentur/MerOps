"""Shared test helpers."""

from __future__ import annotations

import shutil
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agent import db  # noqa: E402


@contextmanager
def temp_dir(prefix: str = "merops-test-"):
    """A scratch directory whose database connections are closed on exit.

    Windows refuses to delete a file that SQLite still holds open, so the
    connections have to go before the directory does.
    """
    path = Path(tempfile.mkdtemp(prefix=prefix))
    try:
        yield path
    finally:
        db.close_all()
        shutil.rmtree(path, ignore_errors=True)
