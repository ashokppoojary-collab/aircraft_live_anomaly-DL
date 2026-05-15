"""Live DL predictions with cybersecurity context (CSV under ``data/``)."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from data_collection.live_predict import main

if __name__ == "__main__":
    main()
