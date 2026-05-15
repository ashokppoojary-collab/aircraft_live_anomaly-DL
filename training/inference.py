"""Optional LSTM inference for live telemetry (loads once)."""
from __future__ import annotations

import logging
import os
import pickle
from collections import deque
from typing import Optional, Tuple

import numpy as np

from training.constants import FEATURES, SEQUENCE_LENGTH
from utils.paths import ENCODER_FILE, MODEL_FILE, SCALER_FILE

logger = logging.getLogger(__name__)


class InferenceEngine:
    """Thread-safe enough for single-threaded receiver / predictor loops."""

    def __init__(self) -> None:
        self._model = None
        self._scaler = None
        self._encoder = None

    @classmethod
    def try_load(cls) -> Optional["InferenceEngine"]:
        if not all(os.path.exists(p) for p in (MODEL_FILE, SCALER_FILE, ENCODER_FILE)):
            logger.info("LSTM artifacts missing; AI columns will be empty until training completes.")
            return None
        try:
            from tensorflow.keras.models import load_model

            eng = cls()
            eng._model = load_model(MODEL_FILE, compile=False)
            with open(SCALER_FILE, "rb") as f:
                eng._scaler = pickle.load(f)
            with open(ENCODER_FILE, "rb") as f:
                eng._encoder = pickle.load(f)
            logger.info("Loaded LSTM inference engine from %s", MODEL_FILE)
            return eng
        except Exception as exc:
            logger.warning("Could not load inference engine: %s", exc)
            return None

    def predict_from_buffer(self, scaled_buffer: deque) -> Tuple[Optional[str], Optional[float]]:
        if self._model is None or len(scaled_buffer) < SEQUENCE_LENGTH:
            return None, None
        sequence = np.array(scaled_buffer).reshape(1, SEQUENCE_LENGTH, len(FEATURES))
        probabilities = self._model.predict(sequence, verbose=0)[0]
        pred_index = int(np.argmax(probabilities))
        label = self._encoder.inverse_transform([pred_index])[0]
        confidence = float(probabilities[pred_index])
        return str(label), confidence

    def scale_row(self, row: list[float]) -> list[float]:
        return list(self._scaler.transform([row])[0])
