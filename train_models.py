"""Train the LSTM stability classifier."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from training.train_pipeline import main

if __name__ == "__main__":
    main()
