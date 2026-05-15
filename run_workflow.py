"""
Run a minimal end-to-end pipeline (suitable for CI / smoke test).

Steps: install deps → init DB → synthetic data → train LSTM.
Live X-Plane receiver is optional (blocking); start it manually when sim is open.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def run(cmd: list[str], timeout: float | None = None) -> int:
    print("+", " ".join(cmd))
    return subprocess.call(cmd, cwd=str(ROOT), timeout=timeout)


def main() -> int:
    pip = [sys.executable, "-m", "pip", "install", "-q", "-r", "requirements.txt"]
    if run(pip) != 0:
        return 1
    if run([sys.executable, "setup_database.py"]) != 0:
        return 1
    if run([sys.executable, "generate_training_data.py", "--samples-per-class", "400"]) != 0:
        return 1
    try:
        import tensorflow as tf  # noqa: F401
    except ImportError:
        print(
            "\nTensorFlow is not installed for this Python version. "
            "Use Python 3.10-3.12 to train the LSTM, or install a compatible TensorFlow build.\n"
            "Database + synthetic data steps completed successfully.\n"
        )
        return 0
    if run([sys.executable, "train_models.py"]) != 0:
        return 1
    print("\nSmoke pipeline OK. Start telemetry: python live_xplane_receiver.py")
    print("Dashboard: python main.py\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
