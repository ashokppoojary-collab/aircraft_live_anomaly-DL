from data_collection._bootstrap import ensure_package_root

ensure_package_root()

import csv
import logging
import os
import pickle
import time
from collections import deque
from datetime import datetime

import numpy as np
from tensorflow.keras.models import load_model

from cybersecurity.anomaly_engine import TelemetrySnapshot, analyze_telemetry
from data_collection.dref_reader import read_value
from data_collection.xplane_connect import XPlaneConnect
from training.constants import FEATURES, SEQUENCE_LENGTH
from utils.logging_config import configure_logging
from utils.paths import ENCODER_FILE, LIVE_DL_CSV, MODEL_FILE, SCALER_FILE

logger = configure_logging("live_predict")


def _warning_for_label(label: str) -> str:
    mapping = {
        "Stable": "Aircraft condition normal",
        "Caution": "Minor instability detected",
        "Unstable": "High instability detected",
        "Crash Risk": "Crash risk predicted by DL model",
        "Crashed": "Aircraft crash detected",
        "Collecting": "Buffering telemetry for sequence",
    }
    return mapping.get(label, "Unknown condition")


def _phase(altitude_agl: float, speed: float, vertical_speed: float) -> str:
    if altitude_agl < 5 and speed < 30:
        return "Ground"
    if altitude_agl < 100 and speed >= 30 and vertical_speed > 0:
        return "Takeoff"
    if altitude_agl >= 100 and vertical_speed > 2:
        return "Climb"
    if altitude_agl > 500 and abs(vertical_speed) <= 3:
        return "Cruise"
    if altitude_agl < 500 and vertical_speed < -2:
        return "Descent/Landing"
    return "Flight"


def main() -> None:
    if not all(os.path.exists(p) for p in (MODEL_FILE, SCALER_FILE, ENCODER_FILE)):
        logger.error("Train the model first (python train_models.py).")
        return

    model = load_model(MODEL_FILE, compile=False)
    with open(SCALER_FILE, "rb") as f:
        scaler = pickle.load(f)
    with open(ENCODER_FILE, "rb") as f:
        encoder = pickle.load(f)

    try:
        client = XPlaneConnect(xpHost="127.0.0.1", xpPort=49009)
        logger.info("Connected to X-Plane")
    except Exception as exc:
        logger.error("Connection failed: %s", exc)
        return

    sequence_buffer: deque = deque(maxlen=SEQUENCE_LENGTH)
    cyber_history: deque = deque(maxlen=60)
    previous_altitude = None
    previous_time = None

    with open(LIVE_DL_CSV, "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(
            [
                "timestamp",
                *FEATURES,
                "prediction",
                "confidence",
                "phase",
                "warning",
                "cyber_threat_level",
                "cyber_threat_score",
                "cyber_alerts",
            ]
        )

        while True:
            try:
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

                row = [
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

                row_scaled = scaler.transform([row])[0]
                sequence_buffer.append(row_scaled)

                if len(sequence_buffer) < SEQUENCE_LENGTH:
                    prediction = "Collecting"
                    confidence = 0.0
                else:
                    sequence = np.array(sequence_buffer).reshape(1, SEQUENCE_LENGTH, len(FEATURES))
                    probabilities = model.predict(sequence, verbose=0)[0]
                    pred_index = int(np.argmax(probabilities))
                    prediction = encoder.inverse_transform([pred_index])[0]
                    confidence = float(probabilities[pred_index])

                phase = _phase(altitude_agl, speed, vertical_speed)
                warning = _warning_for_label(str(prediction))

                writer.writerow(
                    [
                        timestamp,
                        *row,
                        prediction,
                        confidence,
                        phase,
                        warning,
                        threat_level,
                        threat_score,
                        cyber_alerts,
                    ]
                )
                file.flush()

                logger.info(
                    "pred=%s conf=%.2f | cyber=%s (%.2f) | %s",
                    prediction,
                    confidence,
                    threat_level,
                    threat_score,
                    cyber_alerts[:80],
                )

                time.sleep(1)

            except KeyboardInterrupt:
                logger.info("Stopped.")
                break
            except Exception as exc:
                logger.exception("Runtime error: %s", exc)
                time.sleep(1)


if __name__ == "__main__":
    ensure_package_root()
    main()
