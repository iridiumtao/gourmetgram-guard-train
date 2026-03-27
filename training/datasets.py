"""Manifest-driven dataset loading and validation helpers."""

from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

from PIL import Image
from torch.utils.data import Dataset

REQUIRED_FIELDS = [
    "image_path",
    "label",
    "split",
    "source",
    "group_id",
    "notes",
]


def _normalize_row(row: dict[str, Any]) -> dict[str, Any]:
    normalized = dict(row)
    normalized["label"] = int(row["label"])
    return normalized


def load_manifest(manifest_path: str | Path) -> list[dict[str, Any]]:
    path = Path(manifest_path)
    suffix = path.suffix.lower()
    if suffix == ".csv":
        with path.open(newline="", encoding="utf-8") as handle:
            return [_normalize_row(row) for row in csv.DictReader(handle)]
    if suffix == ".jsonl":
        rows = []
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    rows.append(_normalize_row(json.loads(line)))
        return rows
    raise ValueError(f"Unsupported manifest format: {path}")


def validate_manifest(manifest_path: str | Path) -> list[dict[str, Any]]:
    rows = load_manifest(manifest_path)
    if not rows:
        raise ValueError(f"Manifest is empty: {manifest_path}")

    header_fields = set(rows[0])
    missing = [field for field in REQUIRED_FIELDS if field not in header_fields]
    if missing:
        raise ValueError(
            f"Manifest {manifest_path} is missing required fields: {missing}"
        )

    for row in rows:
        if row["split"] not in {"train", "val"}:
            raise ValueError(f"Unsupported split '{row['split']}' in {manifest_path}")
        if row["label"] not in {0, 1}:
            raise ValueError(f"Label must be 0 or 1 in {manifest_path}: {row['label']}")

    return rows


def summarize_split(rows: Iterable[dict[str, Any]]) -> dict[str, Any]:
    rows_list = list(rows)
    by_split = Counter(row["split"] for row in rows_list)
    by_label = Counter(row["label"] for row in rows_list)
    by_source = Counter(row["source"] for row in rows_list)
    return {
        "rows": len(rows_list),
        "by_split": dict(by_split),
        "by_label": dict(by_label),
        "by_source": dict(by_source),
    }


class ManifestImageDataset(Dataset):
    """Load images and labels from a checked-in manifest instead of folder names."""

    def __init__(self, manifest_path: str | Path, transform=None) -> None:
        self.manifest_path = Path(manifest_path)
        self.rows = validate_manifest(self.manifest_path)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int):
        row = self.rows[index]
        image = Image.open(row["image_path"]).convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        return image, row["label"], row
