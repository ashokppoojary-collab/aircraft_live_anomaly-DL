"""Initialize SQLite schema for live telemetry (``data/xplane_live_data.db`` by default)."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from database.repository import initialize_database
from utils.paths import resolve_live_db_path


if __name__ == "__main__":
    path = resolve_live_db_path()
    initialize_database(path)
    print(f"OK - database ready: {path}")
