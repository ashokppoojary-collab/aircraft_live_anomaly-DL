"""
Aviation cybersecurity heuristics: spoofing, sensor mismatch, abnormal control
dynamics, and aggregate threat scoring (Low / Medium / High).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Deque, List, Tuple

import math


@dataclass(frozen=True)
class TelemetrySnapshot:
    speed: float
    altitude_agl: float
    vertical_speed: float
    alpha: float
    beta: float
    roll: float
    pitch: float
    yaw: float
    p_rate: float
    q_rate: float
    r_rate: float
    throttle: float


def _level_from_score(score: float) -> str:
    if score < 0.35:
        return "Low"
    if score < 0.65:
        return "Medium"
    return "High"


def analyze_telemetry(
    history: Deque[TelemetrySnapshot],
    current: TelemetrySnapshot,
) -> Tuple[str, float, str]:
    """
    Returns (threat_level, threat_score 0..1, alerts_text).

    threat_score is higher when more anomalies fire (defense-in-depth heuristics).
    """
    alerts: List[str] = []
    signals = 0.0

    # --- Airspeed consistency (spoofing / frozen pitot style) ---
    if len(history) >= 3:
        prev = history[-1]
        ds = abs(current.speed - prev.speed)
        if ds > 80 and current.throttle < 0.3:
            alerts.append("Airspeed step inconsistent with low throttle (possible airspeed spoofing)")
            signals += 0.22
        if abs(current.speed - prev.speed) < 0.01 and abs(current.p_rate) + abs(current.q_rate) > 15:
            alerts.append("Near-static airspeed with high angular rates (sensor inconsistency)")
            signals += 0.18

    # --- Altitude / vertical speed coherence ---
    if len(history) >= 2:
        prev = history[-1]
        dt_alt = current.altitude_agl - prev.altitude_agl
        implied_vs = dt_alt  # ~1s sampling assumed in receiver; scale-free check
        if abs(implied_vs) > 5 and abs(current.vertical_speed) < 0.5:
            alerts.append("Altitude trend vs reported vertical speed mismatch (altitude channel)")
            signals += 0.25

    # --- Sensor mismatch: sideslip vs beta, simplified ---
    if abs(current.beta) > 12 and abs(current.roll) < 5 and current.speed > 40:
        alerts.append("High beta with wings level (possible sideslip / AHRS mismatch)")
        signals += 0.15

    # --- Suspicious control / attitude coupling ---
    if current.throttle < 0.15 and max(abs(current.p_rate), abs(current.q_rate), abs(current.r_rate)) > 70:
        alerts.append("High control-surface dynamics with idle throttle (suspicious actuation)")
        signals += 0.2

    if abs(current.alpha) > 18 and current.speed > 60:
        alerts.append("Extreme alpha at cruise speed (stall sensor or data anomaly)")
        signals += 0.15

    # --- AI-assisted style flag: instability without matching energy bleed ---
    if current.altitude_agl > 500 and current.vertical_speed < -25 and current.speed > 100:
        alerts.append("Aggressive descent rate at high speed (unusual energy profile)")
        signals += 0.12

    threat_score = min(1.0, signals)
    if not alerts:
        return "Low", threat_score, "Nominal"
    return _level_from_score(threat_score), threat_score, "; ".join(alerts)
