"""
Central path configuration. All databases live under data/; model artifacts
under models/. Paths are absolute so scripts work from any working directory.

Set FLIGHT_MONITOR_DB to override the live telemetry database path.
"""

from __future__ import annotations

import os
from pathlib import Path

# Project root directory
ROOT_DIR = Path(__file__).resolve().parents[1]

# Data and model directories
DATA_DIR = ROOT_DIR / "data"
MODELS_DIR = ROOT_DIR / "models"

# Create directories automatically
DATA_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True, exist_ok=True)

# Database paths
DEFAULT_LIVE_DB = DATA_DIR / "xplane_live_data.db"
DB_SYNTHETIC = str(DATA_DIR / "synthetic_training.db")

# Model artifact paths
MODEL_FILE = str(MODELS_DIR / "trained_lstm_model.keras")
SCALER_FILE = str(MODELS_DIR / "scaler.pkl")
ENCODER_FILE = str(MODELS_DIR / "label_encoder.pkl")

# CSV prediction export
LIVE_DL_CSV = str(DATA_DIR / "live_dl_prediction.csv")

# SQLite table name
TABLE_NAME = "flight_data"


def resolve_live_db_path() -> str:
    """
    Returns the live telemetry database path.
    Priority:
    1. FLIGHT_MONITOR_DB environment variable
    2. Default local database under data/
    """
    override = os.environ.get("FLIGHT_MONITOR_DB", "").strip()

    if override:
        return str(Path(override).expanduser().resolve())

    return str(DEFAULT_LIVE_DB)


# Default resolved DB path
DB_LIVE = resolve_live_db_path()