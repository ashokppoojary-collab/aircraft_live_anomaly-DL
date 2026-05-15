"""Keras LSTM classifier definition."""
from __future__ import annotations

from tensorflow.keras.layers import LSTM, Dense, Dropout, Input
from tensorflow.keras.models import Sequential

from training.constants import FEATURES, SEQUENCE_LENGTH


def build_lstm(num_classes: int) -> Sequential:
    return Sequential(
        [
            Input(shape=(SEQUENCE_LENGTH, len(FEATURES))),
            LSTM(96, return_sequences=True),
            Dropout(0.25),
            LSTM(64, return_sequences=False),
            Dropout(0.25),
            Dense(96, activation="relu"),
            Dense(48, activation="relu"),
            Dense(num_classes, activation="softmax"),
        ]
    )
