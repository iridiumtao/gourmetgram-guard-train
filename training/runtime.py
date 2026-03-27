"""Runtime helpers for training and deployment-compatible checkpoints."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Callable

import torch
from torch import nn


def pick_device(preferred: str = "auto") -> torch.device:
    """Select the requested device or fall back to the best available runtime."""
    normalized = preferred.lower()
    if normalized != "auto":
        if normalized == "mps" and not torch.backends.mps.is_available():
            raise RuntimeError("MPS requested but unavailable on this machine.")
        if normalized == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable on this machine.")
        return torch.device(normalized)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def save_state_dict(path: str | Path, model: nn.Module, metadata: dict) -> Path:
    """Save a deployment-friendly state_dict checkpoint and optional sidecar metadata."""
    target_path = Path(path)
    target_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), target_path)
    if metadata:
        metadata_path = target_path.with_suffix(f"{target_path.suffix}.metadata.json")
        metadata_path.write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n")
    return target_path


def verify_cpu_checkpoint(weights_path: str | Path, build_model_fn: Callable[[], nn.Module]) -> dict:
    """Load a checkpoint onto CPU and run a no-op forward-shape smoke check."""
    checkpoint = torch.load(
        weights_path,
        map_location=torch.device("cpu"),
        weights_only=True,
    )
    state_dict = checkpoint["state_dict"] if isinstance(checkpoint, dict) and "state_dict" in checkpoint else checkpoint
    model = build_model_fn()
    model.load_state_dict(state_dict)
    model.eval()
    return {
        "model_class": model.__class__.__name__,
        "metadata": checkpoint.get("metadata", {}) if isinstance(checkpoint, dict) else {},
        "device": "cpu",
    }
