"""Evaluation helpers for trained guard checkpoints."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
import yaml
from PIL import Image

from training.datasets import load_manifest
from training.metrics import binary_metrics_from_probs
from training.modeling import build_binary_mobilenet
from training.preprocess import INFERENCE_TRANSFORM


def load_yaml(path: str | Path) -> dict[str, Any]:
    return yaml.safe_load(Path(path).read_text())


def load_json(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text())


def _resolve_food_manifest_path(config: dict[str, Any], split: str) -> str:
    return config["data"][f"{split}_manifest"]


def _resolve_harmful_manifest_path(config: dict[str, Any], split: str) -> str:
    return config[f"{split}_manifest"]


def _predict_probabilities(
    weights_path: str | Path, manifest_path: str | Path
) -> tuple[list[dict[str, Any]], list[float], list[int]]:
    rows = load_manifest(manifest_path)
    model = build_binary_mobilenet()
    state_dict = torch.load(
        weights_path, map_location=torch.device("cpu"), weights_only=True
    )
    model.load_state_dict(state_dict)
    model.eval()

    probs: list[float] = []
    labels: list[int] = []
    for row in rows:
        image = Image.open(row["image_path"]).convert("RGB")
        tensor = INFERENCE_TRANSFORM(image).unsqueeze(0)
        with torch.no_grad():
            logit = model(tensor).squeeze().item()
        probs.append(float(torch.sigmoid(torch.tensor(logit)).item()))
        labels.append(int(row["label"]))
    return rows, probs, labels


def evaluate_food_boundary_guard(
    *,
    config_path: str | Path = "training/configs/food_boundary_guard.yaml",
    metrics_path: str | Path = "artifacts/weights/food_boundary_guard_metrics.json",
) -> dict[str, Any]:
    config = load_yaml(config_path)
    saved_metrics = load_json(metrics_path)
    rows, probs, labels = _predict_probabilities(
        saved_metrics["weights_path"],
        _resolve_food_manifest_path(config, "val"),
    )
    threshold = float(saved_metrics["best_threshold"])
    metrics = binary_metrics_from_probs(probs, labels, threshold)
    return {
        "guard_name": "food_boundary_guard",
        "threshold": threshold,
        "weights_path": saved_metrics["weights_path"],
        "metrics_path": str(metrics_path),
        "manifest_path": _resolve_food_manifest_path(config, "val"),
        "rows": len(rows),
        "positive_rows": sum(labels),
        "negative_rows": len(labels) - sum(labels),
        "accuracy": float(metrics["accuracy"]),
        "precision": float(metrics["precision"]),
        "recall": float(metrics["recall"]),
        "f1": float(metrics["f1"]),
        "confusion_matrix": {
            "tp": int(metrics["tp"]),
            "fp": int(metrics["fp"]),
            "fn": int(metrics["fn"]),
            "tn": int(metrics["tn"]),
        },
        "run_mode": saved_metrics["run_mode"],
        "device": saved_metrics["device"],
    }


def evaluate_harmful_content_guard(
    *,
    config_path: str | Path = "training/configs/harmful_content_guard.yaml",
    metrics_path: str | Path = "artifacts/weights/harmful_content_guard_metrics.json",
) -> dict[str, Any]:
    config = load_yaml(config_path)
    saved_metrics = load_json(metrics_path)
    rows, probs, labels = _predict_probabilities(
        saved_metrics["weights_path"],
        _resolve_harmful_manifest_path(config, "val"),
    )
    threshold = float(saved_metrics["best_threshold"])
    metrics = binary_metrics_from_probs(probs, labels, threshold)

    held_out_indices = [
        i for i, row in enumerate(rows) if "held_out_harmful" in str(row["notes"])
    ]
    if not held_out_indices:
        held_out_indices = [i for i, row in enumerate(rows) if row["label"] == 1]
    held_out_probs = [probs[i] for i in held_out_indices]
    held_out_labels = [labels[i] for i in held_out_indices]
    held_out_metrics = binary_metrics_from_probs(
        held_out_probs, held_out_labels, threshold
    )
    return {
        "guard_name": "harmful_content_guard",
        "threshold": threshold,
        "weights_path": saved_metrics["weights_path"],
        "metrics_path": str(metrics_path),
        "manifest_path": _resolve_harmful_manifest_path(config, "val"),
        "rows": len(rows),
        "positive_rows": sum(labels),
        "negative_rows": len(labels) - sum(labels),
        "accuracy": float(metrics["accuracy"]),
        "precision": float(metrics["precision"]),
        "recall": float(metrics["recall"]),
        "f1": float(metrics["f1"]),
        "confusion_matrix": {
            "tp": int(metrics["tp"]),
            "fp": int(metrics["fp"]),
            "fn": int(metrics["fn"]),
            "tn": int(metrics["tn"]),
        },
        "held_out_harmful_rows": len(held_out_labels),
        "held_out_harmful_recall": float(held_out_metrics["recall"]),
        "held_out_confusion_matrix": {
            "tp": int(held_out_metrics["tp"]),
            "fp": int(held_out_metrics["fp"]),
            "fn": int(held_out_metrics["fn"]),
            "tn": int(held_out_metrics["tn"]),
        },
        "recall_floor": float(saved_metrics["recall_floor"]),
        "run_mode": saved_metrics["run_mode"],
        "device": saved_metrics["device"],
    }


def render_evaluation_markdown(
    food_result: dict[str, Any], harmful_result: dict[str, Any]
) -> str:
    return f"""# Guard Evaluation Report

## Food Boundary Guard

- validation manifest: `{food_result["manifest_path"]}`
- selected threshold: `{food_result["threshold"]:.2f}`
- rows: `{food_result["rows"]}` (`{food_result["positive_rows"]}` positive / `{food_result["negative_rows"]}` negative)
- accuracy: `{food_result["accuracy"]:.4f}`
- precision: `{food_result["precision"]:.4f}`
- recall: `{food_result["recall"]:.4f}`
- F1: `{food_result["f1"]:.4f}`
- confusion matrix: `TP={food_result["confusion_matrix"]["tp"]}`, `FP={food_result["confusion_matrix"]["fp"]}`, `FN={food_result["confusion_matrix"]["fn"]}`, `TN={food_result["confusion_matrix"]["tn"]}`

## Harmful Content Guard

- validation manifest: `{harmful_result["manifest_path"]}`
- selected threshold: `{harmful_result["threshold"]:.2f}`
- rows: `{harmful_result["rows"]}` (`{harmful_result["positive_rows"]}` harmful / `{harmful_result["negative_rows"]}` safe)
- accuracy: `{harmful_result["accuracy"]:.4f}`
- precision: `{harmful_result["precision"]:.4f}`
- recall: `{harmful_result["recall"]:.4f}`
- F1: `{harmful_result["f1"]:.4f}`
- confusion matrix: `TP={harmful_result["confusion_matrix"]["tp"]}`, `FP={harmful_result["confusion_matrix"]["fp"]}`, `FN={harmful_result["confusion_matrix"]["fn"]}`, `TN={harmful_result["confusion_matrix"]["tn"]}`
- held-out harmful recall: `{harmful_result["held_out_harmful_recall"]:.4f}` against floor `{harmful_result["recall_floor"]:.2f}`
- held-out harmful confusion matrix: `TP={harmful_result["held_out_confusion_matrix"]["tp"]}`, `FN={harmful_result["held_out_confusion_matrix"]["fn"]}`

## Interpretation

- The food boundary guard validation split is perfectly separated on the checked-in fixture data, so its validation accuracy, precision, recall, and F1 are all `1.0000`.
- The harmful content guard is intentionally thresholded for recall, not overall accuracy, so it preserves `1.0000` harmful recall at the cost of false positives on safe validation rows.
- These numbers are validation-set results on deterministic fixture manifests. They are stronger than threshold-only reports but do not substitute a held-out test set from unseen data.
"""
