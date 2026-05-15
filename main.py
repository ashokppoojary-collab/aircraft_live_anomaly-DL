"""
Launch the Streamlit dashboard (``dashboard/app.py``) from the project root.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path


def main() -> None:
    root = Path(__file__).resolve().parent
    app = root / "dashboard" / "app.py"
    if not app.is_file():
        raise SystemExit(f"Missing {app}")
    cmd = [sys.executable, "-m", "streamlit", "run", str(app), *sys.argv[1:]]
    raise SystemExit(subprocess.call(cmd, cwd=str(root)))


if __name__ == "__main__":
    main()
