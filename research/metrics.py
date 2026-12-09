from __future__ import annotations

from typing import Sequence

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)


def compute_classification_metrics(
    y_true: Sequence[int],
    y_prob: Sequence[float],
    threshold: float = 0.5,
) -> dict[str, float | int | str | None]:
    """
    Compute standard binary prediction & calibration metrics for BKT evaluation.
    Handles undefined metrics (e.g., single-class ROC-AUC) gracefully.
    """
    if len(y_true) == 0 or len(y_true) != len(y_prob):
        return {
            "n_samples": 0,
            "positive_rate": None,
            "accuracy": None,
            "precision": None,
            "recall": None,
            "f1_score": None,
            "roc_auc": None,
            "brier_score": None,
            "log_loss": None,
            "notes": "Insufficient or mismatched evaluation samples.",
        }

    yt = np.asarray(y_true, dtype=int)
    yp = np.clip(np.asarray(y_prob, dtype=float), 1e-12, 1.0 - 1e-12)
    y_pred = (yp >= threshold).astype(int)

    unique_classes = np.unique(yt)
    notes: list[str] = []

    if len(unique_classes) < 2:
        roc_auc: float | None = None
        notes.append("ROC-AUC undefined: ground truth contains only one class.")
    else:
        roc_auc = float(roc_auc_score(yt, yp))

    return {
        "n_samples": int(len(yt)),
        "positive_rate": float(np.mean(yt)),
        "accuracy": float(accuracy_score(yt, y_pred)),
        "precision": float(precision_score(yt, y_pred, zero_division=0)),
        "recall": float(recall_score(yt, y_pred, zero_division=0)),
        "f1_score": float(f1_score(yt, y_pred, zero_division=0)),
        "roc_auc": roc_auc,
        "brier_score": float(brier_score_loss(yt, yp)),
        "log_loss": float(log_loss(yt, yp, labels=[0, 1])),
        "notes": "; ".join(notes) if notes else "OK",
    }
