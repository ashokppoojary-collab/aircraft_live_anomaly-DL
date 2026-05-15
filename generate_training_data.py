"""Generate synthetic training SQLite (``data/synthetic_training.db``)."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from training.synthetic_generator import main

if __name__ == "__main__":
    main()
