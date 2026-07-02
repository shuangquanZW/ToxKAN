"""Metric helpers shared by experiment entrypoints."""
import numpy as np
from sklearn.metrics import accuracy_score, f1_score, hamming_loss, roc_auc_score

TIMING_COLS = ["train_seconds", "test_seconds", "infer_ms_per_sample"]
BINARY_COLS = ["seed", "AUC", "ACC", "F1"] + TIMING_COLS
MULTILABEL_COLS = ["seed", "Ham", "ACC", "F1"] + TIMING_COLS


def binary_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[float, float, float]:
    y_true = y_true.reshape(-1)
    y_pred = y_pred.reshape(-1)
    auc = float(np.round(roc_auc_score(y_true, y_pred), 4))
    y_bin = np.where(y_pred >= 0.5, 1, 0)
    acc = float(np.round(accuracy_score(y_true, y_bin), 4))
    f1 = float(np.round(f1_score(y_true, y_bin), 4))
    return auc, acc, f1


def multilabel_metrics(
    y_true: np.ndarray, y_pred: np.ndarray
) -> tuple[float, float, float]:
    y_bin = np.where(y_pred >= 0.5, 1, 0)
    ham = float(np.round(hamming_loss(y_true, y_bin), 4))
    acc = float(np.round(accuracy_score(y_true, y_bin), 4))
    f1 = float(np.round(f1_score(y_true, y_bin, average="macro", zero_division=0), 4))
    return ham, acc, f1


def metrics_for(task: str, y_true, y_pred):
    return binary_metrics(y_true, y_pred) if task == "binary" else multilabel_metrics(y_true, y_pred)
