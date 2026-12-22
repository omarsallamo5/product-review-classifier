"""Metric computation, comparison table and figures."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                             classification_report, cohen_kappa_score,
                             confusion_matrix, f1_score, log_loss,
                             precision_score, recall_score, roc_auc_score,
                             roc_curve)

from src import config


def scores_for_auc(model, X):
    """Probabilities when available, otherwise decision scores (for ROC-AUC)."""
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)
    if hasattr(model, "decision_function"):
        scores = model.decision_function(X)
        if scores.ndim == 1:                      # binary case
            scores = np.vstack([-scores, scores]).T
        return scores
    raise AttributeError("model exposes neither predict_proba nor decision_function")


def macro_ovr_auc(y_true, scores, labels=config.LABELS) -> float:
    """Macro one-vs-rest ROC-AUC.

    Computed class by class on purpose: it accepts probabilities *and* raw
    decision scores (the linear SVM has no ``predict_proba``), and it is exactly
    what ``roc_auc_score(..., multi_class="ovr", average="macro")`` returns.
    """
    scores = np.asarray(scores)
    aucs = [roc_auc_score((np.asarray(y_true) == label).astype(int), scores[:, i])
            for i, label in enumerate(labels)]
    return float(np.mean(aucs))


def compute_metrics(y_true, y_pred, y_score, model_name: str) -> dict:
    labels = config.LABELS
    metrics = {
        "model": model_name,
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "precision_macro": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "recall_macro": recall_score(y_true, y_pred, average="macro", zero_division=0),
        "f1_macro": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "f1_weighted": f1_score(y_true, y_pred, average="weighted", zero_division=0),
        "roc_auc_ovr_macro": macro_ovr_auc(y_true, y_score, labels),
        "cohen_kappa": cohen_kappa_score(y_true, y_pred),
    }
    if hasattr(y_score, "shape") and y_score.shape[1] == len(labels) and \
            np.allclose(np.asarray(y_score).sum(axis=1), 1.0, atol=1e-3):
        metrics["log_loss"] = log_loss(y_true, y_score, labels=labels)
    metrics["per_class"] = {
        label: {
            "precision": precision_score(y_true, y_pred, labels=[label], average="macro",
                                         zero_division=0),
            "recall": recall_score(y_true, y_pred, labels=[label], average="macro",
                                   zero_division=0),
            "f1": f1_score(y_true, y_pred, labels=[label], average="macro", zero_division=0),
            "support": int(np.sum(np.asarray(y_true) == label)),
        }
        for label in labels
    }
    metrics["confusion_matrix"] = confusion_matrix(y_true, y_pred, labels=labels).tolist()
    metrics["report_text"] = classification_report(y_true, y_pred, labels=labels,
                                                   zero_division=0, digits=4)
    return metrics


def comparison_table(rows: list[dict]) -> pd.DataFrame:
    """Main results table, ordered by macro-F1."""
    cols = ["model", "accuracy", "balanced_accuracy", "precision_macro", "recall_macro",
            "f1_macro", "f1_weighted", "roc_auc_ovr_macro", "cohen_kappa",
            "train_seconds", "predict_seconds_per_1k"]
    frame = pd.DataFrame(rows)
    for col in cols:
        if col not in frame:
            frame[col] = np.nan
    frame = frame[cols].sort_values("f1_macro", ascending=False).reset_index(drop=True)
    return frame.round(4)


def roc_curves(y_true, y_score, labels=config.LABELS):
    """One-vs-rest ROC curves for each class."""
    curves = {}
    for i, label in enumerate(labels):
        binary = (np.asarray(y_true) == label).astype(int)
        fpr, tpr, _ = roc_curve(binary, np.asarray(y_score)[:, i])
        auc = roc_auc_score(binary, np.asarray(y_score)[:, i])
        curves[label] = {"fpr": fpr.tolist(), "tpr": tpr.tolist(), "auc": float(auc)}
    return curves
