"""Generate food_boundary_guard train/val manifests from raw image directories.

Scans food101 and coco_nonfood raw directories and writes two CSVs:
  training/manifests/food_boundary_guard_train.csv
  training/manifests/food_boundary_guard_val.csv

Run this after datasets finish downloading. Does not trigger any downloads.

Sampling defaults:
  --food101-train-sample 2000  random images from food101/train/
  --coco-train-sample    2000  random images from coco_nonfood/
  --val-cap              2000  max val images per source (food101/validation + coco remainder)
"""

from __future__ import annotations

import argparse
import csv
import random
import sys
from pathlib import Path

FIELDNAMES = [
    "image_path",
    "label",
    "split",
    "source",
    "synthetic",
    "group_id",
    "notes",
]


def _collect_food101_rows(
    food101_root: Path,
    train_sample: int,
    val_cap: int,
    seed: int,
) -> list[dict]:
    """Sample train_sample images from food101/train/, cap val from food101/validation/."""
    rng = random.Random(seed)
    rows = []

    # --- train split: random sample from food101/train/ ---
    train_dir = food101_root / "train"
    if not train_dir.exists():
        print(
            f"[generate_manifests] WARNING: food101/train not found: {train_dir}",
            file=sys.stderr,
        )
    else:
        all_train_imgs = list(train_dir.rglob("*.jpg"))
        rng.shuffle(all_train_imgs)
        selected = all_train_imgs[:train_sample]
        print(
            f"[generate_manifests] food101 train: sampled {len(selected)} / {len(all_train_imgs)}"
        )
        for img_path in selected:
            class_name = img_path.parent.name
            rows.append(
                {
                    "image_path": str(img_path),
                    "label": 1,
                    "split": "train",
                    "source": "Food-101",
                    "synthetic": "false",
                    "group_id": f"food-train-{class_name}",
                    "notes": f"Food-101 {class_name}",
                }
            )

    # --- val split: cap from food101/validation/ ---
    val_dir = food101_root / "validation"
    if not val_dir.exists():
        print(
            f"[generate_manifests] WARNING: food101/validation not found: {val_dir}",
            file=sys.stderr,
        )
    else:
        all_val_imgs = list(val_dir.rglob("*.jpg"))
        rng.shuffle(all_val_imgs)
        selected_val = all_val_imgs[:val_cap]
        print(
            f"[generate_manifests] food101 val:   sampled {len(selected_val)} / {len(all_val_imgs)}"
        )
        for img_path in selected_val:
            class_name = img_path.parent.name
            rows.append(
                {
                    "image_path": str(img_path),
                    "label": 1,
                    "split": "val",
                    "source": "Food-101",
                    "synthetic": "false",
                    "group_id": f"food-val-{class_name}",
                    "notes": f"Food-101 {class_name}",
                }
            )

    return rows


def _collect_coco_rows(
    coco_root: Path,
    train_sample: int,
    val_cap: int,
    seed: int,
) -> list[dict]:
    """Sample train_sample coco images for train, cap remainder for val."""
    if not coco_root.exists():
        print(
            f"[generate_manifests] WARNING: coco_nonfood dir not found: {coco_root}",
            file=sys.stderr,
        )
        return []

    images = list(coco_root.glob("*.jpg"))
    if not images:
        print(
            f"[generate_manifests] WARNING: no .jpg images in {coco_root}",
            file=sys.stderr,
        )
        return []

    rng = random.Random(seed)
    rng.shuffle(images)

    train_imgs = images[:train_sample]
    val_imgs = images[train_sample : train_sample + val_cap]
    print(
        f"[generate_manifests] coco train:  sampled {len(train_imgs)} / {len(images)}"
    )
    print(
        f"[generate_manifests] coco val:    sampled {len(val_imgs)} / {len(images) - train_sample} remaining"
    )

    rows = []
    for split, img_list, group in (
        ("train", train_imgs, "nonfood-train"),
        ("val", val_imgs, "nonfood-val"),
    ):
        for img_path in img_list:
            rows.append(
                {
                    "image_path": str(img_path),
                    "label": 0,
                    "split": split,
                    "source": "COCO",
                    "synthetic": "false",
                    "group_id": group,
                    "notes": "COCO non-food",
                }
            )
    return rows


def _write_manifests(rows: list[dict], output_dir: Path) -> tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    train_path = output_dir / "food_boundary_guard_train.csv"
    val_path = output_dir / "food_boundary_guard_val.csv"

    train_rows = [r for r in rows if r["split"] == "train"]
    val_rows = [r for r in rows if r["split"] == "val"]

    for path, split_rows in ((train_path, train_rows), (val_path, val_rows)):
        with path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=FIELDNAMES)
            writer.writeheader()
            writer.writerows(split_rows)

    return train_path, val_path


def _print_stats(rows: list[dict], train_path: Path, val_path: Path) -> None:
    from collections import Counter

    by_source_split = Counter((r["source"], r["split"]) for r in rows)
    print(f"\n[generate_manifests] Summary: {len(rows)} total rows")
    for (source, split), count in sorted(by_source_split.items()):
        print(f"  {source:<12} {split:<6}  {count:>6} rows")
    print(f"\n  Wrote: {train_path}")
    print(f"  Wrote: {val_path}")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Generate food_boundary_guard train/val manifests from raw image directories."
    )
    parser.add_argument("--food101-root", default="data/raw/food101")
    parser.add_argument("--coco-root", default="data/raw/coco_nonfood")
    parser.add_argument(
        "--food101-train-sample",
        type=int,
        default=2000,
        help="Images to sample from food101/train/ (default: 2000)",
    )
    parser.add_argument(
        "--coco-train-sample",
        type=int,
        default=2000,
        help="Images to sample from coco_nonfood for train (default: 2000)",
    )
    parser.add_argument(
        "--val-cap",
        type=int,
        default=2000,
        help="Max val images per source (default: 2000)",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", default="training/manifests")
    args = parser.parse_args()

    food_rows = _collect_food101_rows(
        Path(args.food101_root), args.food101_train_sample, args.val_cap, args.seed
    )
    coco_rows = _collect_coco_rows(
        Path(args.coco_root), args.coco_train_sample, args.val_cap, args.seed
    )

    all_rows = food_rows + coco_rows
    if not all_rows:
        print(
            "[generate_manifests] ERROR: zero rows — no images found.", file=sys.stderr
        )
        return 1

    train_path, val_path = _write_manifests(all_rows, Path(args.output_dir))

    try:
        from training.datasets import validate_manifest

        validate_manifest(train_path)
        validate_manifest(val_path)
        print("[generate_manifests] Both manifests passed validate_manifest() ✓")
    except Exception as exc:
        print(f"[generate_manifests] ERROR: validation failed: {exc}", file=sys.stderr)
        return 1

    _print_stats(all_rows, train_path, val_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
