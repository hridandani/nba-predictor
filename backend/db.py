from __future__ import annotations

import sqlite3
from pathlib import Path

from .config import get_sqlite_path


def ensure_parent_dir(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def connect() -> sqlite3.Connection:
    db_path = get_sqlite_path()
    ensure_parent_dir(db_path)
    connection = sqlite3.connect(db_path)
    connection.row_factory = sqlite3.Row
    connection.execute("pragma foreign_keys = on;")
    return connection
