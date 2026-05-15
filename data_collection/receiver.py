from data_collection._bootstrap import ensure_package_root

ensure_package_root()

import logging
import time
from collections import deque
from datetime import datetime

from cybersecurity.anomaly_engine import TelemetrySnapshot, analyze_telemetry
from data_collection.dref_reader import read_value
from data_collection.stability_rules import stability_label
from data_collection.xplane_connect import XPlaneConnect
from database.repository import initialize_database, insert_flight_row
from training.constants import FEATURES, SEQUENCE_LENGTH
from training.inference import InferenceEngine
from utils.logging_config import configure_logging
from utils.paths import resolve_live_db_path

logger = configure_logging("receiver")


def main() -> None:
    db_path = resolve_live_db_path()
    logger.info("Starting X-Plane telemetry receiver → %s", db_path)
    initialize_database(db_path)

    try:
        client = XPlaneConnect(xpHost="127.0.0.1", xpPort=49009)
        logger.info("Connected to XPlaneConnect plugin")
    except Exception as exc:
        logger.error("Connection failed: %s", exc)
        return

    engine = InferenceEngine.try_load()
    scaled_window: deque = deque(maxlen=SEQUENCE_LENGTH)
    cyber_history: deque = deque(maxlen=60)

    previous_altitude = None
    previous_time = None
    crash_saved = False
    loop_count = 0

    while True:
        try:
            loop_count += 1
            current_time = time.time()
            timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

            speed = read_value(client, "sim/flightmodel/position/true_airspeed")
            altitude_agl = read_value(client, "sim/flightmodel/position/y_agl")
            alpha = read_value(client, "sim/flightmodel/position/alpha")
            beta = read_value(client, "sim/flightmodel/position/beta")
            roll = read_value(client, "sim/flightmodel/position/phi")
            pitch = read_value(client, "sim/flightmodel/position/theta")
            yaw = read_value(client, "sim/flightmodel/position/psi")
            p_rate = read_value(client, "sim/flightmodel/position/P")
            q_rate = read_value(client, "sim/flightmodel/position/Q")
            r_rate = read_value(client, "sim/flightmodel/position/R")
            throttle = read_value(client, "sim/cockpit2/engine/actuators/throttle_ratio_all")

            if previous_altitude is None:
                vertical_speed = 0.0
            else:
                dt = current_time - previous_time
                vertical_speed = (altitude_agl - previous_altitude) / dt if dt > 0 else 0.0

            previous_altitude = altitude_agl
            previous_time = current_time

            score, label, phase, warning = stability_label(
                speed, altitude_agl, vertical_speed, alpha, beta, roll, pitch, p_rate, q_rate, r_rate
            )

            snap = TelemetrySnapshot(
                speed=speed,
                altitude_agl=altitude_agl,
                vertical_speed=vertical_speed,
                alpha=alpha,
                beta=beta,
                roll=roll,
                pitch=pitch,
                yaw=yaw,
                p_rate=p_rate,
                q_rate=q_rate,
                r_rate=r_rate,
                throttle=throttle,
            )
            threat_level, threat_score, cyber_alerts = analyze_telemetry(cyber_history, snap)
            cyber_history.append(snap)

            row_vals = [
                speed,
                altitude_agl,
                vertical_speed,
                alpha,
                beta,
                roll,
                pitch,
                yaw,
                p_rate,
                q_rate,
                r_rate,
                throttle,
            ]
            ai_prediction = None
            ai_confidence = None
            if engine is not None:
                try:
                    scaled = engine.scale_row(row_vals)
                    scaled_window.append(scaled)
                    ai_prediction, ai_confidence = engine.predict_from_buffer(scaled_window)
                except Exception:
                    logger.exception("LSTM inference failed for this sample; continuing without AI fields")
                    ai_prediction, ai_confidence = None, None

            insert_row = (
                timestamp,
                speed,
                altitude_agl,
                vertical_speed,
                alpha,
                beta,
                roll,
                pitch,
                yaw,
                p_rate,
                q_rate,
                r_rate,
                throttle,
                score,
                label,
                phase,
                warning,
                ai_prediction,
                ai_confidence,
                threat_level,
                threat_score,
                cyber_alerts,
            )

            if label == "Crashed":
                if not crash_saved:
                    insert_flight_row(db_path, insert_row)
                    crash_saved = True
                    logger.warning("Crash recorded | score=%.2f | cyber=%s", score, threat_level)
                time.sleep(2)
                continue

            crash_saved = False
            insert_flight_row(db_path, insert_row)
            if loop_count == 1 or loop_count % 15 == 0:
                logger.info(
                    "Telemetry | IAS=%.2f AGL=%.2f VS=%.3f | label=%s | cyber=%s (%.2f) | AI=%s",
                    speed,
                    altitude_agl,
                    vertical_speed,
                    label,
                    threat_level,
                    threat_score,
                    ai_prediction or "—",
                )
            else:
                logger.debug(
                    "Saved | %s | label=%s | cyber=%s (%.2f)",
                    timestamp,
                    label,
                    threat_level,
                    threat_score,
                )

            time.sleep(1)

        except KeyboardInterrupt:
            logger.info("Receiver stopped by user")
            break
        except Exception as exc:
            logger.exception("Runtime error: %s", exc)
            time.sleep(1)


if __name__ == "__main__":
    ensure_package_root()
    main()
