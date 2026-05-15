"""Generate balanced synthetic SQLite rows for offline LSTM training."""
from __future__ import annotations

import argparse
import logging
import sqlite3
from datetime import datetime, timedelta

import numpy as np

from database.repository import INSERT_COLUMNS
from database.schema import CREATE_FLIGHT_TABLE_SQL, TABLE_NAME
from utils.logging_config import configure_logging
from utils.paths import DB_SYNTHETIC

logger = configure_logging("synthetic")

RNG = np.random.default_rng(2026)
CLASSES = ["Stable", "Caution", "Unstable", "Crash Risk", "Crashed"]


def clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def row_for_label(label: str, timestamp: str, t: int) -> tuple:
    if label == "Stable":
        speed = RNG.normal(90, 4)
        altitude = RNG.normal(1200, 80)
        vertical_speed = RNG.normal(0, 0.8)
        alpha = RNG.normal(4, 0.8)
        beta = RNG.normal(0, 0.5)
        roll = RNG.normal(0, 2)
        pitch = RNG.normal(2, 1)
        p_rate = RNG.normal(0, 2)
        q_rate = RNG.normal(0, 2)
        r_rate = RNG.normal(0, 2)
        throttle = RNG.normal(0.70, 0.05)
        score = RNG.uniform(0.80, 1.00)
        phase = "Cruise"
        warning = "Aircraft condition normal"

    elif label == "Caution":
        speed = RNG.normal(70, 5)
        altitude = RNG.normal(800, 80)
        vertical_speed = RNG.normal(-4, 1.5)
        alpha = RNG.normal(11.5, 1)
        beta = RNG.normal(4, 1)
        roll = RNG.normal(18, 4)
        pitch = RNG.normal(10, 3)
        p_rate = RNG.normal(18, 5)
        q_rate = RNG.normal(15, 5)
        r_rate = RNG.normal(15, 5)
        throttle = RNG.normal(0.55, 0.08)
        score = RNG.uniform(0.45, 0.69)
        phase = "Flight"
        warning = "Minor instability detected"

    elif label == "Unstable":
        speed = RNG.normal(52, 5)
        altitude = RNG.normal(450, 60)
        vertical_speed = RNG.normal(-9, 2)
        alpha = RNG.normal(15.5, 1.2)
        beta = RNG.normal(9, 2)
        roll = RNG.normal(38, 5)
        pitch = RNG.normal(24, 4)
        p_rate = RNG.normal(45, 8)
        q_rate = RNG.normal(38, 8)
        r_rate = RNG.normal(35, 8)
        throttle = RNG.normal(0.40, 0.08)
        score = RNG.uniform(0.25, 0.39)
        phase = "Flight"
        warning = "High instability detected"

    elif label == "Crash Risk":
        speed = RNG.normal(38, 4)
        altitude = RNG.normal(120, 30)
        vertical_speed = RNG.normal(-18, 3)
        alpha = RNG.normal(19, 1.2)
        beta = RNG.normal(14, 2)
        roll = RNG.normal(55, 6)
        pitch = RNG.normal(-22, 5)
        p_rate = RNG.normal(65, 10)
        q_rate = RNG.normal(60, 10)
        r_rate = RNG.normal(55, 10)
        throttle = RNG.normal(0.25, 0.08)
        score = RNG.uniform(0.10, 0.24)
        phase = "Emergency"
        warning = "Crash risk condition detected"

    else:
        speed = RNG.normal(8, 3)
        altitude = RNG.normal(0.8, 0.5)
        vertical_speed = RNG.normal(-20, 4)
        alpha = RNG.normal(25, 2)
        beta = RNG.normal(18, 3)
        roll = RNG.normal(75, 8)
        pitch = RNG.normal(45, 8)
        p_rate = RNG.normal(90, 15)
        q_rate = RNG.normal(80, 15)
        r_rate = RNG.normal(75, 15)
        throttle = RNG.normal(0.10, 0.04)
        score = 0.0
        phase = "Crash"
        warning = "Aircraft crashed"

    yaw = (t * 2 + RNG.normal(0, 5)) % 360

    return (
        timestamp,
        float(clamp(speed, 0, 200)),
        float(clamp(altitude, 0, 5000)),
        float(vertical_speed),
        float(alpha),
        float(beta),
        float(roll),
        float(pitch),
        float(yaw),
        float(p_rate),
        float(q_rate),
        float(r_rate),
        float(clamp(throttle, 0, 1)),
        float(score),
        label,
        phase,
        warning,
    )


def generate_dataset(samples_per_class: int = 6000) -> None:
    conn = sqlite3.connect(DB_SYNTHETIC)
    conn.execute(f"DROP TABLE IF EXISTS {TABLE_NAME}")
    conn.execute(CREATE_FLIGHT_TABLE_SQL)
    conn.commit()

    base_time = datetime.now()
    rows = []
    t = 0
    for label in CLASSES:
        for _ in range(samples_per_class):
            timestamp = (base_time + timedelta(seconds=t)).strftime("%Y-%m-%d %H:%M:%S")
            base = row_for_label(label, timestamp, t)
            rows.append(
                base
                + (
                    None,
                    None,
                    "Low",
                    0.0,
                    "Synthetic nominal",
                )
            )
            t += 1

    cols = ", ".join(INSERT_COLUMNS)
    placeholders = ", ".join("?" for _ in INSERT_COLUMNS)
    conn.executemany(
        f"INSERT INTO {TABLE_NAME} ({cols}) VALUES ({placeholders})",
        rows,
    )
    conn.commit()
    conn.close()

    logger.info("Wrote %s rows to %s (%s / class)", len(rows), DB_SYNTHETIC, samples_per_class)


def main() -> None:
    parser = argparse.ArgumentParser(description="Synthetic flight database for LSTM training.")
    parser.add_argument("--samples-per-class", type=int, default=6000)
    args = parser.parse_args()
    generate_dataset(args.samples_per_class)


if __name__ == "__main__":
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    main()
