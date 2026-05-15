"""SQLite schema and migrations for flight telemetry + security metadata."""
from __future__ import annotations

TABLE_NAME = "flight_data"

# Full schema for new installations
CREATE_FLIGHT_TABLE_SQL = f"""
CREATE TABLE IF NOT EXISTS {TABLE_NAME} (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp TEXT,
    speed REAL,
    altitude_agl REAL,
    vertical_speed REAL,
    alpha REAL,
    beta REAL,
    roll REAL,
    pitch REAL,
    yaw REAL,
    p_rate REAL,
    q_rate REAL,
    r_rate REAL,
    throttle REAL,
    stability_score REAL,
    label TEXT,
    phase TEXT,
    warning TEXT,
    ai_prediction TEXT,
    ai_confidence REAL,
    cyber_threat_level TEXT,
    cyber_threat_score REAL,
    cyber_alerts TEXT
);
"""

# (column_name, sql_type) appended to legacy tables
MIGRATION_COLUMNS: list[tuple[str, str]] = [
    ("ai_prediction", "TEXT"),
    ("ai_confidence", "REAL"),
    ("cyber_threat_level", "TEXT"),
    ("cyber_threat_score", "REAL"),
    ("cyber_alerts", "TEXT"),
]


def existing_columns(conn) -> set[str]:
    cur = conn.execute(f"PRAGMA table_info({TABLE_NAME})")
    return {row[1] for row in cur.fetchall()}


def apply_migrations(conn) -> None:
    present = existing_columns(conn)
    for col, sql_type in MIGRATION_COLUMNS:
        if col not in present:
            conn.execute(f"ALTER TABLE {TABLE_NAME} ADD COLUMN {col} {sql_type}")
    conn.commit()
