"""End-to-end LSTM training entry point."""
from __future__ import annotations

import logging
import os
import pickle

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from tensorflow.keras.utils import to_categorical

from training.architecture import build_lstm
from training.constants import FEATURES, SEQUENCE_LENGTH
from training.preprocess import create_sequences_per_class, load_training_dataframe
from utils.logging_config import configure_logging
from utils.paths import ENCODER_FILE, MODEL_FILE, SCALER_FILE

logger = configure_logging("train")


def main() -> None:
    df = load_training_dataframe()

    if df.empty:
        logger.error("No training rows. Run: python generate_training_data.py")
        return

    required = FEATURES + ["label"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        logger.error("Missing columns: %s", missing)
        return

    df = df.dropna(subset=required)
    for col in FEATURES:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=FEATURES + ["label"])

    if len(df) < SEQUENCE_LENGTH + 100:
        logger.error("Dataset too small (need at least %s rows).", SEQUENCE_LENGTH + 100)
        return

    logger.info("Rows: %s", len(df))
    if "source" in df.columns:
        logger.info("Sources:\n%s", df["source"].value_counts())

    label_counts = df["label"].value_counts()
    valid_labels = label_counts[label_counts >= SEQUENCE_LENGTH + 10].index
    df = df[df["label"].isin(valid_labels)]

    if df["label"].nunique() < 2:
        logger.error("Need at least two classes after filtering.")
        return

    min_class = df["label"].value_counts().min()
    balanced = [df[df["label"] == lbl].sample(n=min_class, random_state=42) for lbl in df["label"].unique()]
    df = pd.concat(balanced, ignore_index=True).sample(frac=1, random_state=42).reset_index(drop=True)

    X = df[FEATURES].values
    y = df["label"].values

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    encoder = LabelEncoder()
    y_encoded = encoder.fit_transform(y)

    X_seq, y_seq = create_sequences_per_class(X_scaled, y_encoded, SEQUENCE_LENGTH)

    if len(X_seq) == 0:
        logger.error("No sequences produced; increase per-class samples.")
        return

    unique_classes, class_counts = np.unique(y_seq, return_counts=True)
    valid_encoded = unique_classes[class_counts >= 2]
    mask = np.isin(y_seq, valid_encoded)
    X_seq, y_seq = X_seq[mask], y_seq[mask]

    if len(np.unique(y_seq)) < 2:
        logger.error("Only one class remains after sequence filtering.")
        return

    y_cat = to_categorical(y_seq, num_classes=len(encoder.classes_))

    try:
        X_train, X_test, y_train, y_test = train_test_split(
            X_seq, y_cat, test_size=0.2, random_state=42, stratify=y_seq
        )
    except ValueError:
        X_train, X_test, y_train, y_test = train_test_split(
            X_seq, y_cat, test_size=0.2, random_state=42, stratify=None
        )

    model = build_lstm(len(encoder.classes_))
    model.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])

    callbacks = [
        EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True),
        ModelCheckpoint(MODEL_FILE, monitor="val_accuracy", save_best_only=True, mode="max"),
    ]

    logger.info("Training classes: %s", list(encoder.classes_))
    model.fit(
        X_train,
        y_train,
        validation_data=(X_test, y_test),
        epochs=60,
        batch_size=64,
        callbacks=callbacks,
        verbose=1,
    )

    loss, acc = model.evaluate(X_test, y_test, verbose=0)
    logger.info("Eval loss=%.4f acc=%.4f", loss, acc)

    model.save(MODEL_FILE)
    with open(SCALER_FILE, "wb") as f:
        pickle.dump(scaler, f)
    with open(ENCODER_FILE, "wb") as f:
        pickle.dump(encoder, f)

    logger.info("Artifacts saved under %s", os.path.dirname(MODEL_FILE))


if __name__ == "__main__":
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    main()
