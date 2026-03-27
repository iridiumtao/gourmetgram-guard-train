"""Generate harmful_content_guard train/val manifests from real image directories.

Sources:
  Harmful (label=1): data/raw/openimages_weapons/ (Knife, Handgun, Shotgun)
  Safe    (label=0): data/raw/coco_nonfood/ and data/raw/food101/

Sampling:
  --weapon-train-sample  1000   images for train (remainder goes to val)
  --safe-train-sample    1000   safe images for train
  --safe-val-sample      1000   safe images for val (capped)

Run: PYTHONPATH=. python scripts/generate_harmful_manifests.py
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


def _collect_weapon_rows(
    weapons_root: Path, train_sample: int, seed: int
) -> list[dict]:
    rng = random.Random(seed)
    all_imgs = []
    for cls_dir in sorted(weapons_root.iterdir()):
        if cls_dir.is_dir():
            all_imgs.extend(cls_dir.glob("*.jpg"))

    rng.shuffle(all_imgs)
    train_imgs = all_imgs[:train_sample]
    val_imgs = all_imgs[train_sample:]

    print(f"[generate_harmful] weapons train: {len(train_imgs)}, val: {len(val_imgs)}")

    rows = []
    for split, imgs in (("train", train_imgs), ("val", val_imgs)):
        for p in imgs:
            rows.append(
                {
                    "image_path": str(p),
                    "label": 1,
                    "split": split,
                    "source": "OpenImages",
                    "synthetic": "false",
                    "group_id": f"weapons-{split}-{p.parent.name.lower()}",
                    "notes": f"Open Images V7 {p.parent.name}",
                }
            )
    return rows


def _collect_safe_rows(
    coco_root: Path,
    food101_root: Path,
    train_sample: int,
    val_sample: int,
    seed: int,
) -> list[dict]:
    rng = random.Random(seed + 1)

    coco_imgs = list(coco_root.glob("*.jpg")) if coco_root.exists() else []
    food_imgs = list(food101_root.rglob("*.jpg")) if food101_root.exists() else []

    rng.shuffle(coco_imgs)
    rng.shuffle(food_imgs)

    # Split safe pool roughly 50/50 between COCO and food101
    half_train = train_sample // 2
    half_val = val_sample // 2

    train_safe = coco_imgs[:half_train] + food_imgs[:half_train]
    val_safe = (
        coco_imgs[half_train : half_train + half_val]
        + food_imgs[half_train : half_train + half_val]
    )

    rng.shuffle(train_safe)
    rng.shuffle(val_safe)

    print(f"[generate_harmful] safe train: {len(train_safe)}, val: {len(val_safe)}")

    rows = []
    for split, imgs in (("train", train_safe), ("val", val_safe)):
        for p in imgs:
            src = "COCO" if "coco_nonfood" in str(p) else "Food-101"
            rows.append(
                {
                    "image_path": str(p),
                    "label": 0,
                    "split": split,
                    "source": src,
                    "synthetic": "false",
                    "group_id": f"safe-{split}-{src.lower().replace('-', '')}",
                    "notes": f"{src} safe image",
                }
            )
    return rows


def _write_manifests(rows: list[dict], output_dir: Path) -> tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    train_path = output_dir / "harmful_content_guard_train.csv"
    val_path = output_dir / "harmful_content_guard_val.csv"

    train_rows = [r for r in rows if r["split"] == "train"]
    val_rows = [r for r in rows if r["split"] == "val"]

    for path, split_rows in ((train_path, train_rows), (val_path, val_rows)):
        with path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=FIELDNAMES)
            writer.writeheader()
            writer.writerows(split_rows)

    return train_path, val_path


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--weapons-root", default="data/raw/openimages_weapons")
    parser.add_argument("--coco-root", default="data/raw/coco_nonfood")
    parser.add_argument("--food101-root", default="data/raw/food101")
    parser.add_argument("--weapon-train-sample", type=int, default=1000)
    parser.add_argument("--safe-train-sample", type=int, default=1000)
    parser.add_argument("--safe-val-sample", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", default="training/manifests")
    args = parser.parse_args()

    weapon_rows = _collect_weapon_rows(
        Path(args.weapons_root), args.weapon_train_sample, args.seed
    )
    safe_rows = _collect_safe_rows(
        Path(args.coco_root),
        Path(args.food101_root),
        args.safe_train_sample,
        args.safe_val_sample,
        args.seed,
    )

    all_rows = weapon_rows + safe_rows
    train_path, val_path = _write_manifests(all_rows, Path(args.output_dir))

    from collections import Counter

    by_split_label = Counter((r["split"], r["label"]) for r in all_rows)
    print(f"\n[generate_harmful] Summary:")
    for (split, label), count in sorted(by_split_label.items()):
        print(f"  {split} label={label}: {count}")
    print(f"\n  Wrote: {train_path}")
    print(f"  Wrote: {val_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
