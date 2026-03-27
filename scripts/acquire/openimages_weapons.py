"""Acquire weapon images from Open Images V7 annotation CSVs.

Entry point: acquire(config, raw_root, target_count, seed) -> int

Downloads class description CSV, bbox annotation CSV, and image URL CSV from
the official Open Images storage bucket. Filters by Knife/Handgun/Shotgun label
codes, deduplicates by ImageID, shuffles, then fetches images via requests.

Large annotation CSVs (~1.5GB for train bbox) are cached at:
  {raw_root}/../.cache/openimages/

Idempotent: skips already-downloaded image IDs.
"""

from __future__ import annotations

import argparse
import csv
import io
import os
import random
from pathlib import Path

try:
    import requests  # noqa: F401  (module-level import for test patchability)
except ImportError:
    requests = None  # type: ignore[assignment]

_OI_BASE = "https://storage.googleapis.com/openimages/v6"
_OI_CLASS_DESCRIPTIONS_URL = f"{_OI_BASE}/oidv6-class-descriptions.csv"
# Correct v6 bbox filename uses oidv6- prefix; google URL for images CSV is 403
_OI_TRAIN_BBOX_URL = f"{_OI_BASE}/oidv6-train-annotations-bbox.csv"
_OI_TRAIN_IMAGES_URL = (
    "https://storage.googleapis.com/openimages/2018_04/train/train-images-boxable.csv"
)


def _count_existing(raw_root: str | Path) -> int:
    root = Path(raw_root)
    if not root.exists():
        return 0
    count = 0
    for suffix in ("*.jpg", "*.jpeg", "*.png"):
        count += len(list(root.rglob(suffix)))
    return count


def _cache_dir(raw_root: str | Path) -> Path:
    return Path(raw_root).parent / ".cache" / "openimages"


def _download_csv(url: str, cache_path: Path) -> Path:
    """Download a CSV to cache_path if not already present."""
    if cache_path.exists():
        return cache_path

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"[openimages] Downloading {url} -> {cache_path} ...")
    response = requests.get(url, stream=True, timeout=600)
    response.raise_for_status()
    with open(cache_path, "wb") as fh:
        for chunk in response.iter_content(chunk_size=1 << 20):
            fh.write(chunk)
    return cache_path


def _load_label_codes(class_desc_path: Path, class_names: list[str]) -> dict[str, str]:
    """Map Open Images label codes to human-readable class names for the requested classes.

    Returns dict of {code: display_name} for codes matching class_names.
    """
    target_names = {name.lower(): name for name in class_names}
    code_to_name: dict[str, str] = {}
    with open(class_desc_path, newline="", encoding="utf-8") as fh:
        reader = csv.reader(fh)
        for row in reader:
            if len(row) < 2:
                continue
            label_code, label_name = row[0], row[1]
            canonical = target_names.get(label_name.lower())
            if canonical is not None:
                code_to_name[label_code] = canonical
    return code_to_name


def _load_image_urls(images_csv_path: Path) -> dict[str, list[str]]:
    """Build ImageID -> [url, ...] mapping from images boxable CSV.

    Returns a list of candidate URLs per image (OriginalURL first, Thumbnail300KURL as fallback)
    so the downloader can try alternatives when the primary URL is stale.
    """
    id_to_urls: dict[str, list[str]] = {}
    with open(images_csv_path, newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            image_id = row.get("ImageID") or row.get("image_id", "")
            if not image_id:
                continue
            urls = []
            orig = row.get("OriginalURL") or row.get("original_url", "")
            thumb = row.get("Thumbnail300KURL", "")
            if orig:
                urls.append(orig)
            if thumb and thumb != orig:
                urls.append(thumb)
            if urls:
                id_to_urls[image_id] = urls
    return id_to_urls


def _sample_image_ids(
    bbox_csv_path: Path, code_to_name: dict[str, str], target: int, seed: int
) -> list[tuple[str, str]]:
    """Stream bbox CSV to collect (ImageID, display_name) pairs for target codes.

    Returns deduplicated list of (image_id, display_name) tuples, shuffled.
    Display names are human-readable (e.g. "Knife") not label codes.
    """
    seen: dict[str, str] = {}  # image_id -> display_name (first match wins)
    with open(bbox_csv_path, newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            label_code = row.get("LabelName", "")
            image_id = row.get("ImageID", "")
            display_name = code_to_name.get(label_code)
            if display_name and image_id not in seen:
                seen[image_id] = display_name

    pairs = list(seen.items())
    random.seed(seed)
    random.shuffle(pairs)
    # Return all candidates; caller handles the cap — Flickr 404 rate requires full coverage
    return pairs


def acquire(
    config: dict, raw_root: str, target_count: int, seed: int = 20260326
) -> int:
    """Download target_count weapon images from Open Images V7.

    Args:
        config: The sources.openimages_weapons block from data_sources.yaml.
        raw_root: Destination directory.
        target_count: Maximum images to download.
        seed: Reproducibility seed.

    Returns:
        Actual file count under raw_root.
    """
    existing = _count_existing(raw_root)
    if existing >= target_count:
        print(
            f"[openimages] Already have {existing} images (target={target_count}). Skipping download."
        )
        return existing

    class_names: list[str] = config.get("classes", ["Knife", "Handgun", "Shotgun"])
    cache = _cache_dir(raw_root)

    class_desc_path = _download_csv(
        _OI_CLASS_DESCRIPTIONS_URL, cache / "oidv6-class-descriptions.csv"
    )
    bbox_csv_path = _download_csv(
        _OI_TRAIN_BBOX_URL, cache / "train-annotations-bbox.csv"
    )
    images_csv_path = _download_csv(
        _OI_TRAIN_IMAGES_URL, cache / "train-images-boxable.csv"
    )

    code_to_name = _load_label_codes(class_desc_path, class_names)
    if not code_to_name:
        raise ValueError(
            f"[openimages] None of {class_names} found in class descriptions CSV"
        )

    id_to_urls = _load_image_urls(images_csv_path)
    # Use all available candidates (no overshoot cap) since Flickr 404 rate is high
    candidates = _sample_image_ids(bbox_csv_path, code_to_name, target_count * 10, seed)

    saved = existing
    root = Path(raw_root)

    for image_id, label_name in candidates:
        if saved >= target_count:
            break

        urls = id_to_urls.get(image_id)
        if not urls:
            continue

        out_dir = root / label_name
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"{image_id}.jpg"

        if out_path.exists():
            saved += 1
            continue

        # S3 is the stable Open Images host; Flickr originals are frequently 404/410
        s3_url = f"https://s3.amazonaws.com/open-images-dataset/train/{image_id}.jpg"
        all_urls = [s3_url] + (urls or [])

        # Try each candidate URL in order (S3 first, then Flickr originals as fallback)
        downloaded = False
        for url in all_urls:
            try:
                response = requests.get(url, timeout=30)
                response.raise_for_status()
                with open(out_path, "wb") as fh:
                    fh.write(response.content)
                saved += 1
                downloaded = True
                break
            except Exception as exc:
                print(f"[openimages] Failed {image_id} ({url}): {exc}")
        if not downloaded:
            pass  # all URLs exhausted, skip this image

    return _count_existing(raw_root)


if __name__ == "__main__":
    import yaml

    parser = argparse.ArgumentParser(
        description="Acquire Open Images V7 weapon images."
    )
    parser.add_argument("--config", default="training/data_sources.yaml")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    with open(args.config) as fh:
        sources = yaml.safe_load(fh)["sources"]

    cfg = sources["openimages_weapons"]
    existing = _count_existing(cfg["raw_root"])
    if args.dry_run:
        print(
            f"[openimages] dry-run: {existing} present, would download {max(0, cfg['target_count'] - existing)} more"
        )
    else:
        result = acquire(
            cfg, cfg["raw_root"], cfg["target_count"], cfg.get("seed", 20260326)
        )
        print(f"[openimages] Done. {result} images.")
