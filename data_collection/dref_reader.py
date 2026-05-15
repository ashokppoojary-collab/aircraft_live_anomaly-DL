"""Read X-Plane datarefs via XPlaneConnect with safe fallbacks."""
from __future__ import annotations

from data_collection.xplane_connect import XPlaneConnect


def read_value(client: XPlaneConnect, dataref: str) -> float:
    try:
        try:
            value = client.getDREF(dataref)[0]
        except Exception:
            value = client.getDREF(dataref.encode("utf-8"))[0]

        if value is None:
            return 0.0

        return float(value)

    except Exception:
        return 0.0
