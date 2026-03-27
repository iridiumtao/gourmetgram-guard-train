"""Train the harmful-content guard with a recall-floor threshold policy."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import yaml
from torch import nn
from torch.utils.data import DataLoader

from training.datasets import ManifestImageDataset, summarize_split, validate_manifest
from training.metrics import select_recall_floor_threshold
from training.modeling import build_binary_mobilenet, freeze_batchnorm_eval
from training.preprocess import (
    INFERENCE_TRANSFORM,
    build_harmful_content_train_transform,
)
from training.runtime import pick_device, save_state_dict, verify_cpu_checkpoint


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", default="training/configs/harmful_content_guard.yaml"
    )
    parser.add_argument(
        "--device", choices=["auto", "cpu", "mps", "cuda"], default="auto"
    )
    parser.add_argument("--smoke-run", action="store_true")
    parser.add_argument("--full-run", action="store_true")
    parser.add_argument(
        "--output", default="artifacts/weights/harmful_content_guard.pth"
    )
    parser.add_argument(
        "--metrics-out", default="artifacts/weights/harmful_content_guard_metrics.json"
    )
    parser.add_argument(
        "--report-out",
        default="training/reports/harmful_content_guard_threshold_report.md",
    )
    parser.add_argument("--max-train-batches", type=int, default=None)
    parser.add_argument("--max-val-batches", type=int, default=None)
    return parser.parse_args()


def load_config(path: str) -> dict:
    return yaml.safe_load(Path(path).read_text())


def resolve_run_mode(args: argparse.Namespace) -> str:
    if args.full_run:
        return "full"
    return "smoke"


def build_loaders(config: dict) -> tuple[DataLoader, DataLoader, list[dict], dict]:
    train_rows = validate_manifest(config["train_manifest"])
    val_rows = validate_manifest(config["val_manifest"])
    train_dataset = ManifestImageDataset(
        config["train_manifest"], transform=build_harmful_content_train_transform()
    )
    val_dataset = ManifestImageDataset(
        config["val_manifest"], transform=INFERENCE_TRANSFORM
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=int(config["batch_size"]),
        shuffle=True,
        num_workers=int(config["num_workers"]),
    )
    val_loader = DataLoader(
        val_dataset, batch_size=int(config["batch_size"]), shuffle=False, num_workers=0
    )
    summaries = {"train": summarize_split(train_rows), "val": summarize_split(val_rows)}
    return train_loader, val_loader, val_rows, summaries


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    *,
    optimizer: torch.optim.Optimizer | None = None,
    max_batches: int | None = None,
) -> tuple[float, list[float], list[int]]:
    is_train = optimizer is not None
    total_loss = 0.0
    probs: list[float] = []
    labels_out: list[int] = []

    if is_train:
        model.train()
        freeze_batchnorm_eval(model)
    else:
        model.eval()

    for batch_index, (images, labels, _rows) in enumerate(loader):
        images = images.to(device)
        labels = labels.float().to(device)
        if is_train:
            optimizer.zero_grad()

        with torch.set_grad_enabled(is_train):
            logits = model(images).squeeze(1)
            loss = criterion(logits, labels)
            if is_train:
                loss.backward()
                optimizer.step()

        total_loss += float(loss.item())
        probs.extend(torch.sigmoid(logits).detach().cpu().tolist())
        labels_out.extend(labels.detach().cpu().int().tolist())
        if max_batches is not None and batch_index + 1 >= max_batches:
            break

    denom = max(1, min(len(loader), max_batches or len(loader)))
    return total_loss / denom, probs, labels_out


def write_report(
    path: str, metrics: dict, run_mode: str, device_name: str, summaries: dict
) -> None:
    content = f"""# Harmful Content Guard Threshold Report

## Held-out recall

- held-out harmful recall: {metrics["held_out_harmful_recall"]:.4f}
- recall floor target: {metrics["recall_floor"]:.2f}

## Selected threshold

- selected threshold: {metrics["best_threshold"]:.2f}

## Validation precision / recall / F1

- precision: {metrics["val_precision"]:.4f}
- recall: {metrics["val_recall"]:.4f}
- F1: {metrics["val_f1"]:.4f}

## Device

- device: {device_name}
- run mode: {run_mode}
- train rows: {summaries["train"]["rows"]}
- val rows: {summaries["val"]["rows"]}

## Artifact paths

- weights: `artifacts/weights/harmful_content_guard.pth`
- metrics: `artifacts/weights/harmful_content_guard_metrics.json`
- report: `training/reports/harmful_content_guard_threshold_report.md`
"""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(content)


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    run_mode = resolve_run_mode(args)
    device = pick_device(args.device if args.device != "auto" else config["device"])

    train_loader, val_loader, val_rows, summaries = build_loaders(config)
    model = build_binary_mobilenet().to(device)
    freeze_batchnorm_eval(model)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(config["learning_rate"]),
        weight_decay=float(config["weight_decay"]),
    )
    epochs = int(
        config["epochs_full"] if run_mode == "full" else config["epochs_smoke"]
    )

    train_loss = 0.0
    for _epoch in range(epochs):
        train_loss, _train_probs, _train_labels = run_epoch(
            model,
            train_loader,
            criterion,
            device,
            optimizer=optimizer,
            max_batches=args.max_train_batches,
        )

    val_loss, val_probs, val_labels = run_epoch(
        model,
        val_loader,
        criterion,
        device,
        optimizer=None,
        max_batches=args.max_val_batches,
    )

    best_threshold, best_metrics = select_recall_floor_threshold(
        val_probs,
        val_labels,
        min_recall=0.90,
    )
    if float(best_metrics["recall"]) < float(config["recall_floor"]):
        raise RuntimeError(
            f"No threshold satisfied the harmful recall floor of {config['recall_floor']:.2f}; best recall was {best_metrics['recall']:.4f}."
        )

    # Use rows explicitly marked "held_out_harmful", or fall back to all val harmful rows.
    held_out_filter = [
        i for i, row in enumerate(val_rows) if "held_out_harmful" in row["notes"]
    ] or [i for i, row in enumerate(val_rows) if row["label"] == 1]
    held_out_probs = [val_probs[i] for i in held_out_filter]
    held_out_labels = [val_labels[i] for i in held_out_filter]
    held_out_preds = [1 if prob >= best_threshold else 0 for prob in held_out_probs]
    held_out_tp = sum(
        1
        for pred, label in zip(held_out_preds, held_out_labels)
        if pred == 1 and label == 1
    )
    held_out_fn = sum(
        1
        for pred, label in zip(held_out_preds, held_out_labels)
        if pred == 0 and label == 1
    )
    held_out_harmful_recall = held_out_tp / max(held_out_tp + held_out_fn, 1)

    metadata = {
        "run_mode": run_mode,
        "device": str(device),
        "weights_path": args.output,
        "best_threshold": float(best_threshold),
        "val_precision": float(best_metrics["precision"]),
        "val_recall": float(best_metrics["recall"]),
        "val_f1": float(best_metrics["f1"]),
        "held_out_harmful_recall": float(held_out_harmful_recall),
        "recall_floor": float(config["recall_floor"]),
        "train_loss": float(train_loss),
        "val_loss": float(val_loss),
        "train_rows": int(summaries["train"]["rows"]),
        "val_rows": int(summaries["val"]["rows"]),
    }
    if metadata["held_out_harmful_recall"] < metadata["recall_floor"]:
        raise RuntimeError(
            f"Held-out harmful recall {metadata['held_out_harmful_recall']:.4f} missed the floor {metadata['recall_floor']:.2f}."
        )

    save_state_dict(args.output, model, metadata)
    verify_cpu_checkpoint(args.output, build_binary_mobilenet)

    Path(args.metrics_out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.metrics_out).write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n"
    )
    write_report(args.report_out, metadata, run_mode, str(device), summaries)
    print(f"Selected threshold: {best_threshold:.2f}")


if __name__ == "__main__":
    main()
