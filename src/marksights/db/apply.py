"""Bring the database up to date with schema.sql without losing any data."""

from pathlib import Path

SCHEMA = Path(__file__).with_name("schema.sql")


def apply_schema(conn) -> None:
    conn.execute(SCHEMA.read_text(encoding="utf-8"))
    conn.commit()
