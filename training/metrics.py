"""Threshold selection helpers for binary guard classifiers."""

from __future__ import annotations

from typing import Iterable

import numpy as np


def _binary_metrics(preds: np.ndarray, labels: np.ndarray) -> dict[str, float]:
    preds = preds.astype(int)
    labels = labels.astype(int)
    tp = int(((preds == 1) & (labels == 1)).sum())
    fp = int(((preds == 1) & (labels == 0)).sum())
    fn = int(((preds == 0) & (labels == 1)).sum())
    tn = int(((preds == 0) & (labels == 0)).sum())
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = (
        0.0
        if precision + recall == 0
        else 2 * precision * recall / (precision + recall)
    )
    accuracy = (tp + tn) / max(tp + tn + fp + fn, 1)
    return {
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "accuracy": float(accuracy),
        "tp": float(tp),
        "fp": float(fp),
        "fn": float(fn),
        "tn": float(tn),
    }


def binary_metrics_from_probs(
    probs: Iterable[float],
    labels: Iterable[int],
    threshold: float,
) -> dict[str, float]:
    """Apply a threshold to probabilities and compute binary classification metrics."""
    probs_array = np.asarray(list(probs), dtype=float)
    labels_array = np.asarray(list(labels), dtype=int)
    preds = (probs_array >= threshold).astype(int)
    metrics = _binary_metrics(preds, labels_array)
    metrics["threshold"] = float(threshold)
    return metrics


def sweep_f1_thresholds(
    probs: Iterable[float],
    labels: Iterable[int],
    thresholds: np.ndarray = np.arange(0.30, 0.71, 0.05),
) -> tuple[float, dict[str, float]]:
    """Pick the threshold that maximizes F1 across a fixed sweep."""
    probs_array = np.asarray(list(probs), dtype=float)
    labels_array = np.asarray(list(labels), dtype=int)
    best_threshold = 0.5
    best_metrics: dict[str, float] | None = None
    for threshold in thresholds:
        metrics = _binary_metrics((probs_array >= threshold).astype(int), labels_array)
        metrics["threshold"] = float(threshold)
        if best_metrics is None or metrics["f1"] > best_metrics["f1"]:
            best_threshold = float(threshold)
            best_metrics = metrics
    assert best_metrics is not None
    return best_threshold, best_metrics


def select_recall_floor_threshold(
    probs: Iterable[float],
    labels: Iterable[int],
    min_recall: float = 0.90,
) -> tuple[float, dict[str, float]]:
    """Pick the most precise threshold that still satisfies a recall floor."""
    probs_array = np.asarray(list(probs), dtype=float)
    labels_array = np.asarray(list(labels), dtype=int)
    candidates: list[tuple[float, dict[str, float]]] = []
    for threshold in np.arange(0.30, 0.71, 0.05):
        metrics = _binary_metrics((probs_array >= threshold).astype(int), labels_array)
        metrics["threshold"] = float(threshold)
        if metrics["recall"] >= min_recall:
            candidates.append((float(threshold), metrics))
    if candidates:
        candidates.sort(
            key=lambda item: (item[1]["precision"], item[1]["f1"], item[0]),
            reverse=True,
        )
        return candidates[0]
    fallback_threshold, fallback_metrics = sweep_f1_thresholds(
        probs_array, labels_array
    )
    fallback_metrics["min_recall_target"] = float(min_recall)
    return fallback_threshold, fallback_metrics
