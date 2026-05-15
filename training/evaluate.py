"""Offline model evaluation (CLI)."""
from __future__ import annotations

import logging
import os
import pickle

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import label_binarize
from tensorflow.keras.models import load_model

from training.constants import FEATURES, SEQUENCE_LENGTH
from training.preprocess import create_sequences_sliding, load_training_dataframe
from utils.logging_config import configure_logging
from utils.paths import ENCODER_FILE, MODEL_FILE, SCALER_FILE

logger = configure_logging("evaluate")


def _specificity(cm: np.ndarray) -> float:
    specs = []
    for i in range(len(cm)):
        tp = cm[i, i]
        fp = cm[:, i].sum() - tp
        fn = cm[i, :].sum() - tp
        tn = cm.sum() - tp - fp - fn
        specs.append(tn / (tn + fp) if (tn + fp) != 0 else 0.0)
    return float(np.mean(specs))


def main() -> None:
    if not all(os.path.exists(p) for p in (MODEL_FILE, SCALER_FILE, ENCODER_FILE)):
        logger.error("Train the model first.")
        return

    df = load_training_dataframe()
    if df.empty:
        logger.error("No database rows.")
        return

    df = df.dropna(subset=FEATURES + ["label"])
    for col in FEATURES:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=FEATURES + ["label"])

    if len(df) <= SEQUENCE_LENGTH + 20:
        logger.error("Not enough rows for evaluation.")
        return

    with open(SCALER_FILE, "rb") as f:
        scaler = pickle.load(f)
    with open(ENCODER_FILE, "rb") as f:
        encoder = pickle.load(f)
    model = load_model(MODEL_FILE, compile=False)

    known = set(encoder.classes_)
    df = df[df["label"].isin(known)]
    X = scaler.transform(df[FEATURES].values)
    y = encoder.transform(df["label"].values)

    X_seq, y_seq = create_sequences_sliding(X, y, SEQUENCE_LENGTH)
    if len(X_seq) == 0:
        logger.error("No sequences.")
        return

    uc, cc = np.unique(y_seq, return_counts=True)
    valid = uc[cc >= 2]
    mask = np.isin(y_seq, valid)
    X_seq, y_seq = X_seq[mask], y_seq[mask]
    if len(np.unique(y_seq)) < 2:
        logger.error("Need two classes after filtering.")
        return

    try:
        X_train, X_test, y_train, y_test = train_test_split(
            X_seq, y_seq, test_size=0.2, random_state=42, stratify=y_seq
        )
    except ValueError:
        X_train, X_test, y_train, y_test = train_test_split(
            X_seq, y_seq, test_size=0.2, random_state=42, stratify=None
        )

    y_prob = model.predict(X_test, verbose=0)
    y_pred = np.argmax(y_prob, axis=1) if y_prob.shape[1] > 1 else (y_prob > 0.5).astype("int32").flatten()

    used = np.unique(np.concatenate([y_test, y_pred]))
    names = encoder.inverse_transform(used)

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, average="weighted", zero_division=0)
    rec = recall_score(y_test, y_pred, average="weighted", zero_division=0)
    f1 = f1_score(y_test, y_pred, average="weighted", zero_division=0)
    cm = confusion_matrix(y_test, y_pred, labels=used)
    spec = _specificity(cm)

    logger.info("Accuracy=%.4f Precision=%.4f Recall=%.4f F1=%.4f Specificity=%.4f", acc, prec, rec, f1, spec)
    print("\nConfusion matrix:\n", pd.DataFrame(cm, index=names, columns=names))
    print(
        classification_report(
            y_test, y_pred, labels=used, target_names=names, zero_division=0
        )
    )

    try:
        if y_prob.shape[1] > 2:
            y_bin = label_binarize(y_test, classes=np.arange(len(encoder.classes_)))
            auc = roc_auc_score(y_bin, y_prob, average="weighted", multi_class="ovr")
        else:
            auc = roc_auc_score(y_test, y_prob[:, 1])
        logger.info("ROC-AUC=%.4f", auc)
    except Exception as exc:
        logger.warning("ROC-AUC skipped: %s", exc)


if __name__ == "__main__":
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    main()
