"""Sequence construction and dataframe helpers for LSTM training."""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

from database.schema import TABLE_NAME
from training.constants import FEATURES
from utils.paths import DB_LIVE, DB_SYNTHETIC


def read_db(db_file: str) -> pd.DataFrame:
    if not os.path.exists(db_file):
        return pd.DataFrame()
    import sqlite3

    conn = sqlite3.connect(db_file)
    try:
        df = pd.read_sql_query(f"SELECT * FROM {TABLE_NAME} ORDER BY id ASC", conn)
    except Exception:
        df = pd.DataFrame()
    finally:
        conn.close()
    return df


def load_training_dataframe() -> pd.DataFrame:
    synthetic_df = read_db(DB_SYNTHETIC)
    live_df = read_db(DB_LIVE)

    if synthetic_df.empty and live_df.empty:
        return pd.DataFrame()

    frames = []
    if not synthetic_df.empty:
        synthetic_df = synthetic_df.copy()
        synthetic_df["source"] = "synthetic"
        frames.append(synthetic_df)
    if not live_df.empty:
        live_df = live_df.copy()
        live_df["source"] = "live"
        frames.append(live_df)

    return pd.concat(frames, ignore_index=True)


def create_sequences_per_class(X: np.ndarray, y: np.ndarray, sequence_length: int) -> tuple[np.ndarray, np.ndarray]:
    """Windows stay within a single encoded class to avoid cross-label leakage."""
    X_seq: list = []
    y_seq: list = []

    for label in np.unique(y):
        indices = np.where(y == label)[0]
        X_label = X[indices]
        for i in range(len(X_label) - sequence_length):
            X_seq.append(X_label[i : i + sequence_length])
            y_seq.append(label)

    return np.array(X_seq), np.array(y_seq)


def create_sequences_sliding(X: np.ndarray, y: np.ndarray, sequence_length: int) -> tuple[np.ndarray, np.ndarray]:
    """Sliding window (used for offline evaluation)."""
    X_seq = []
    y_seq = []
    for i in range(len(X) - sequence_length):
        X_seq.append(X[i : i + sequence_length])
        y_seq.append(y[i + sequence_length])
    return np.array(X_seq), np.array(y_seq)
