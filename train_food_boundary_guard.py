"""Train the food-boundary guard with threshold tuning and CPU verification."""

from __future__ import annotations

import argparse
import json
import platform
from pathlib import Path

import torch
import yaml
from torch import nn
from torch.utils.data import DataLoader

from training.datasets import ManifestImageDataset, summarize_split, validate_manifest
from training.metrics import sweep_f1_thresholds
from training.modeling import build_binary_mobilenet, freeze_batchnorm_eval
from training.preprocess import INFERENCE_TRANSFORM, build_food_boundary_train_transform
from training.runtime import pick_device, save_state_dict, verify_cpu_checkpoint


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="training/configs/food_boundary_guard.yaml")
    parser.add_argument("--device", choices=["auto", "cpu", "mps", "cuda"], default="auto")
    parser.add_argument("--smoke-run", action="store_true")
    parser.add_argument("--full-run", action="store_true")
    parser.add_argument("--output", default="artifacts/weights/food_boundary_guard.pth")
    parser.add_argument("--metrics-out", default="artifacts/weights/food_boundary_guard_metrics.json")
    parser.add_argument("--report-out", default="training/reports/food_boundary_guard_threshold_report.md")
    parser.add_argument("--max-train-batches", type=int, default=None)
    parser.add_argument("--max-val-batches", type=int, default=None)
    return parser.parse_args()


def load_config(path: str) -> dict:
    return yaml.safe_load(Path(path).read_text())


def resolve_run_mode(args: argparse.Namespace) -> str:
    if args.full_run:
        return "full"
    return "smoke"


def build_loaders(config: dict, run_mode: str) -> tuple[DataLoader, DataLoader, dict]:
    train_path = config["data"]["train_manifest"]
    val_path = config["data"]["val_manifest"]
    train_rows = validate_manifest(train_path)
    val_rows = validate_manifest(val_path)
    train_summary = summarize_split(train_rows)
    val_summary = summarize_split(val_rows)

    train_dataset = ManifestImageDataset(train_path, transform=build_food_boundary_train_transform())
    val_dataset = ManifestImageDataset(val_path, transform=INFERENCE_TRANSFORM)

    num_workers = config["training"]["num_workers_smoke"] if run_mode == "smoke" else config["training"]["num_workers_train"]
    if platform.system() == "Darwin":
        num_workers = 0
    batch_size = int(config["training"]["batch_size"])
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    return train_loader, val_loader, {"train": train_summary, "val": val_summary}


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


def write_report(path: str, metrics: dict, run_mode: str, device_name: str, summaries: dict, args: argparse.Namespace) -> None:
    content = f"""# Food Boundary Guard Threshold Report

## Run Provenance

- run mode: {run_mode}
- device: {device_name}
- train manifest: training/manifests/food_boundary_guard_train.csv
- val manifest: training/manifests/food_boundary_guard_val.csv
- weights path: {args.output}
- metrics path: {args.metrics_out}

## Dataset Notes

- Positive rows come from Food-101 style data with `label=1`.
- Negative rows come from COCO-style non-food fixtures with `label=0` and food-adjacent categories excluded.
- Validation preserves the planned 20% split in the checked-in deterministic fixture fallback.
- train rows: {summaries['train']['rows']}
- val rows: {summaries['val']['rows']}

## Selected Threshold

- threshold: {metrics['best_threshold']:.2f}

## Validation Metrics

- precision: {metrics['val_precision']:.4f}
- recall: {metrics['val_recall']:.4f}
- F1: {metrics['val_f1']:.4f}

## Artifact Paths

- weights path: {args.output}
- metrics path: {args.metrics_out}
- report path: {args.report_out}
"""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(content)


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    run_mode = resolve_run_mode(args)
    device = pick_device(args.device if args.device != "auto" else config["runtime"]["device"])

    train_loader, val_loader, summaries = build_loaders(config, run_mode)
    model = build_binary_mobilenet().to(device)
    freeze_batchnorm_eval(model)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(config["training"]["learning_rate"]), weight_decay=float(config["training"]["weight_decay"]))
    epochs = int(config["training"]["epochs_full"] if run_mode == "full" else config["training"]["epochs_smoke"])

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

    best_threshold, best_metrics = sweep_f1_thresholds(
        val_probs,
        val_labels,
        thresholds=torch.tensor(config["training"]["thresholds"]).numpy(),
    )
    metadata = {
        "run_mode": run_mode,
        "device": str(device),
        "weights_path": args.output,
        "best_threshold": float(best_threshold),
        "val_precision": float(best_metrics["precision"]),
        "val_recall": float(best_metrics["recall"]),
        "val_f1": float(best_metrics["f1"]),
        "train_loss": float(train_loss),
        "val_loss": float(val_loss),
        "train_rows": int(summaries["train"]["rows"]),
        "val_rows": int(summaries["val"]["rows"]),
    }

    save_state_dict(args.output, model, metadata)
    verify_cpu_checkpoint(args.output, build_binary_mobilenet)

    Path(args.metrics_out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.metrics_out).write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n")
    write_report(args.report_out, metadata, run_mode, str(device), summaries, args)
    print(f"Selected threshold: {best_threshold:.2f}")


if __name__ == "__main__":
    main()
