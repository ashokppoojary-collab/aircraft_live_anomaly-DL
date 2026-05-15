"""SQLite connection helpers and flight_data persistence."""
from __future__ import annotations

import logging
import sqlite3
from contextlib import contextmanager
from typing import Sequence

from database.schema import CREATE_FLIGHT_TABLE_SQL, TABLE_NAME, apply_migrations, existing_columns

logger = logging.getLogger(__name__)

INSERT_COLUMNS: Sequence[str] = (
    "timestamp",
    "speed",
    "altitude_agl",
    "vertical_speed",
    "alpha",
    "beta",
    "roll",
    "pitch",
    "yaw",
    "p_rate",
    "q_rate",
    "r_rate",
    "throttle",
    "stability_score",
    "label",
    "phase",
    "warning",
    "ai_prediction",
    "ai_confidence",
    "cyber_threat_level",
    "cyber_threat_score",
    "cyber_alerts",
)


def _connect(db_path: str) -> sqlite3.Connection:
    conn = sqlite3.connect(db_path, timeout=30.0, isolation_level=None)
    conn.row_factory = sqlite3.Row
    try:
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
    except sqlite3.Error as exc:
        logger.warning("PRAGMA setup warning: %s", exc)
    return conn


@contextmanager
def get_connection(db_path: str):
    conn = _connect(db_path)
    try:
        yield conn
    finally:
        conn.close()


def initialize_database(db_path: str) -> None:
    """Create schema and apply migrations for the given database file."""
    with get_connection(db_path) as conn:
        conn.execute(CREATE_FLIGHT_TABLE_SQL)
        conn.commit()
        cols = existing_columns(conn)
        if not cols:
            logger.info("Created empty table %s", TABLE_NAME)
        apply_migrations(conn)
    logger.info("Database ready: %s", db_path)


def insert_flight_row(db_path: str, values: Sequence[object]) -> None:
    """Insert one row; ``values`` order must match ``INSERT_COLUMNS``."""
    if len(values) != len(INSERT_COLUMNS):
        raise ValueError(f"Expected {len(INSERT_COLUMNS)} values, got {len(values)}")
    placeholders = ", ".join("?" for _ in INSERT_COLUMNS)
    cols = ", ".join(INSERT_COLUMNS)
    sql = f"INSERT INTO {TABLE_NAME} ({cols}) VALUES ({placeholders})"
    try:
        with get_connection(db_path) as conn:
            conn.execute(sql, tuple(values))
            conn.commit()
    except sqlite3.Error as exc:
        logger.error("SQLite insert failed on %s: %s | columns=%s", db_path, exc, cols)
        raise


def fetch_all_ordered(db_path: str) -> list[sqlite3.Row]:
    with get_connection(db_path) as conn:
        cur = conn.execute(f"SELECT * FROM {TABLE_NAME} ORDER BY id ASC")
        return cur.fetchall()


def read_dataframe(db_path: str):
    import pandas as pd

    with get_connection(db_path) as conn:
        return pd.read_sql_query(f"SELECT * FROM {TABLE_NAME} ORDER BY id ASC", conn)
