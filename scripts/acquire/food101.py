"""Acquire Food-101 images from HuggingFace datasets (streaming).

Entry point: acquire(config, raw_root, target_count, seed) -> int

Downloads both train and validation splits by default (all ~101K images).
When target_count is None, iterates the full split without capping.
Idempotent: counts existing files first; skips download if quota already met.
"""

from __future__ import annotations

import argparse
from pathlib import Path

try:
    from datasets import load_dataset  # noqa: F401  (imported for patchability in tests)
except ImportError:
    load_dataset = None  # type: ignore[assignment]


def _count_existing(raw_root: str | Path) -> int:
    """Count JPEG/PNG images already present under raw_root (recursive)."""
    root = Path(raw_root)
    if not root.exists():
        return 0
    count = 0
    for suffix in ("*.jpg", "*.jpeg", "*.png", "*.JPG", "*.JPEG", "*.PNG"):
        count += len(list(root.rglob(suffix)))
    return count


def acquire(
    config: dict,
    raw_root: str,
    target_count: int | None = None,
    seed: int = 20260326,
) -> int:
    """Download Food-101 images from HuggingFace datasets.

    Downloads both train and validation splits by default. When target_count is
    None, all images in the requested splits are downloaded without a cap.

    Images are saved as JPEG to: {raw_root}/{split}/{class_name}/{i:06d}.jpg
    — train and validation images are kept in separate subdirectories.

    Args:
        config: The sources.food101 block from data_sources.yaml.
        raw_root: Destination directory for downloaded images.
        target_count: Max images to download across all splits. None = no cap.
        seed: Unused when downloading everything (kept for API compatibility).

    Returns:
        Actual number of image files present under raw_root after the call.
    """
    existing = _count_existing(raw_root)
    if target_count is not None and existing >= target_count:
        print(
            f"[food101] Already have {existing} images (target={target_count}). Skipping download."
        )
        return existing

    dataset_id = config.get("dataset_id", "food101")
    splits = config.get("splits", ["train"])

    _ld = load_dataset
    if _ld is None:
        raise ImportError(
            "HuggingFace 'datasets' package is required. Install with: uv sync"
        )

    saved = existing
    for split in splits:
        split_root = Path(raw_root) / split

        if target_count is not None and saved >= target_count:
            break

        print(f"[food101] Streaming {dataset_id}/{split} — downloading all images.")

        ds = _ld(dataset_id, split=split, streaming=True, trust_remote_code=False)
        # No shuffle: downloading everything, so order is irrelevant and shuffle
        # adds a 5000-item buffer delay before any images are yielded.

        for item in ds:
            if target_count is not None and saved >= target_count:
                break

            pil_image = item["image"].convert("RGB")
            label: int = item["label"]

            # Resolve class name from dataset features if available
            try:
                class_name = ds.features["label"].int2str(label)  # type: ignore[union-attr]
            except (AttributeError, KeyError):
                class_name = str(label)

            out_dir = split_root / class_name
            out_dir.mkdir(parents=True, exist_ok=True)

            # Use stable filename based on existing count inside that class dir
            class_files = list(out_dir.glob("*.jpg"))
            idx = len(class_files)
            out_path = out_dir / f"{idx:06d}.jpg"
            if not out_path.exists():
                pil_image.save(out_path, format="JPEG", quality=90)
                saved += 1

    return _count_existing(raw_root)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _cli() -> None:
    parser = argparse.ArgumentParser(description="Acquire Food-101 images.")
    parser.add_argument(
        "--config",
        default="training/data_sources.yaml",
        help="Path to data_sources.yaml",
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="Print would-download count and exit"
    )
    args = parser.parse_args()

    import yaml  # deferred

    with open(args.config) as fh:
        sources = yaml.safe_load(fh)["sources"]

    cfg = sources["food101"]
    raw_root = cfg["raw_root"]
    # target_count is optional: None means download everything
    target_count = cfg.get("target_count")

    existing = _count_existing(raw_root)

    if args.dry_run:
        if target_count is None:
            print(
                f"[food101] dry-run: {existing} already present, would download all remaining images (no cap)"
            )
        else:
            would_download = max(0, target_count - existing)
            print(
                f"[food101] dry-run: {existing} already present, would download {would_download} more (target={target_count})"
            )
        return

    result = acquire(cfg, raw_root, target_count)
    print(f"[food101] Done. {result} images under {raw_root}")


if __name__ == "__main__":
    _cli()
