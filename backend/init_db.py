from __future__ import annotations

from pathlib import Path

from .db import connect


SCHEMA_PATH = Path(__file__).with_name("schema_sqlite.sql")


def main() -> None:
    sql = SCHEMA_PATH.read_text(encoding="utf-8")
    with connect() as connection:
        connection.executescript(sql)
    print("Initialized SQLite database schema.")


if __name__ == "__main__":
    main()
