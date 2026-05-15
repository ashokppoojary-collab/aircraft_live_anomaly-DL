"""Bootstrap ``sys.path`` when modules are executed directly."""
from __future__ import annotations

import sys
from pathlib import Path


def ensure_package_root() -> Path:
    """Return project root (directory containing ``database``, ``training``, …)."""
    root = Path(__file__).resolve().parent.parent
    sroot = str(root)
    if sroot not in sys.path:
        sys.path.insert(0, sroot)
    return root
