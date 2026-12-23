"""Evaluation metrics for Case 1 (classification & review-capacity metrics)."""

from typing import Any
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)


def compute_fraud_metrics(
    y_true: list[int] | np.ndarray,
    y_scores: list[float] | np.ndarray,
    threshold: float = 0.5,
    review_capacity: int = 50,
) -> dict[str, Any]:
    """Compute precision, recall, F1, confusion matrix, PR-AUC, and precision@capacity."""
    y_arr = np.asarray(y_true, dtype=int)
    score_arr = np.asarray(y_scores, dtype=float)
    y_pred = (score_arr >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_arr, y_pred, labels=[0, 1]).ravel()
    k = min(max(review_capacity, 1), len(y_arr))
    top_idx = np.argsort(-score_arr, kind="mergesort")[:k]
    top_positives = int(y_arr[top_idx].sum())
    total_positives = int(y_arr.sum())

    pr_auc = float(average_precision_score(y_arr, score_arr)) if total_positives > 0 else 0.0
    precision_at_k = float(top_positives / k) if k > 0 else 0.0
    recall_at_k = float(top_positives / total_positives) if total_positives > 0 else 0.0

    return {
        "threshold": round(float(threshold), 4),
        "precision": round(float(precision_score(y_arr, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_arr, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_arr, y_pred, zero_division=0)), 4),
        "pr_auc": round(pr_auc, 4),
        "accuracy": round(float(accuracy_score(y_arr, y_pred)), 4),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "review_capacity": int(k),
        "precision_at_k": round(precision_at_k, 4),
        "recall_at_k": round(recall_at_k, 4),
        "positives_caught_at_k": top_positives,
        "total_positives": total_positives,
        "total_samples": int(len(y_arr)),
        "base_rate": round(float(total_positives / len(y_arr)), 4) if len(y_arr) > 0 else 0.0,
    }
