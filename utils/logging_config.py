"""Standard logging setup for CLI services."""
from __future__ import annotations

import logging
import sys


def configure_logging(name: str = "flight_monitor", level: int = logging.INFO) -> logging.Logger:
    log = logging.getLogger(name)
    if log.handlers:
        return log
    log.setLevel(level)
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(
        logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s")
    )
    log.addHandler(handler)
    return log
