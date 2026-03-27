"""Acquire non-food COCO 2017 images via full zip download + local filter.

Entry point: acquire(config, raw_root, target_count, seed) -> int

Downloads the full COCO 2017 train images zip (~18GB) once, then extracts only
the non-food images in-memory (no full-disk extraction needed). This is faster
and more reliable than per-image HTTP fetching from Flickr/COCO URLs.

Idempotent: skips zip re-download if cache exists; skips images already saved.
Excludes food-adjacent COCO categories listed in config['exclude_cat_names'].
"""

from __future__ import annotations

import argparse
import zipfile
from pathlib import Path

try:
    import requests  # noqa: F401  (module-level import for test patchability)
except ImportError:
    requests = None  # type: ignore[assignment]

try:
    from pycocotools.coco import COCO  # noqa: F401  (module-level import for test patchability)
except ImportError:
    COCO = None  # type: ignore[assignment]


def _count_existing(raw_root: str | Path) -> int:
    root = Path(raw_root)
    if not root.exists():
        return 0
    count = 0
    for suffix in ("*.jpg", "*.jpeg", "*.png"):
        count += len(list(root.rglob(suffix)))
    return count


def _get_or_download_annotations(
    raw_root: str | Path, annotations_url: str, annotations_subpath: str
) -> str:
    """Download COCO annotations zip (cached) and return path to extracted JSON."""
    cache_dir = Path(raw_root).parent / ".cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    zip_path = cache_dir / "coco_annotations.zip"
    extracted_dir = cache_dir / "coco_annotations"
    json_path = extracted_dir / Path(annotations_subpath).name

    if json_path.exists():
        return str(json_path)

    import requests

    print(f"[coco_nonfood] Downloading annotations from {annotations_url} ...")
    response = requests.get(annotations_url, stream=True, timeout=300)
    response.raise_for_status()
    with open(zip_path, "wb") as fh:
        for chunk in response.iter_content(chunk_size=1 << 20):
            fh.write(chunk)

    print("[coco_nonfood] Extracting annotations ...")
    extracted_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as zf:
        annotation_member = annotations_subpath
        zf.extract(annotation_member, path=str(cache_dir / "coco_annotations_root"))

    extracted_source = cache_dir / "coco_annotations_root" / annotations_subpath
    extracted_dir.mkdir(parents=True, exist_ok=True)
    import shutil

    shutil.move(str(extracted_source), str(json_path))

    return str(json_path)


def _download_images_zip(cache_dir: Path, images_zip_url: str) -> Path:
    """Download COCO images zip to cache, return path. Skips if already present."""
    zip_path = cache_dir / "train2017.zip"
    if zip_path.exists():
        print(f"[coco_nonfood] Images zip already cached at {zip_path}")
        return zip_path

    import requests

    print(f"[coco_nonfood] Downloading images zip from {images_zip_url} (~18GB) ...")
    response = requests.get(images_zip_url, stream=True, timeout=3600)
    response.raise_for_status()

    downloaded = 0
    report_interval = 1 << 30  # report every 1 GB
    next_report = report_interval

    with open(zip_path, "wb") as fh:
        for chunk in response.iter_content(chunk_size=1 << 20):
            fh.write(chunk)
            downloaded += len(chunk)
            if downloaded >= next_report:
                print(f"[coco_nonfood] Downloaded {downloaded >> 30} GB ...")
                next_report += report_interval

    print(f"[coco_nonfood] Images zip saved to {zip_path}")
    return zip_path


def acquire(
    config: dict,
    raw_root: str,
    target_count: int | None = None,
    seed: int = 20260326,
) -> int:
    """Download non-food COCO images by filtering the full COCO 2017 train zip.

    Downloads the full train2017.zip once (cached), then extracts only images
    whose IDs are not in any excluded food-adjacent category. Reads zip members
    in-memory — no full-disk extraction required.

    Args:
        config: The sources.coco_nonfood block from data_sources.yaml.
        raw_root: Destination directory for downloaded images.
        target_count: Max images to download. None = download all non-food images.
        seed: Unused (kept for API compatibility; zip order is deterministic).

    Returns:
        Actual number of image files present under raw_root after the call.
    """
    existing = _count_existing(raw_root)
    if target_count is not None and existing >= target_count:
        print(
            f"[coco_nonfood] Already have {existing} images (target={target_count}). Skipping download."
        )
        return existing

    annotations_url = config["annotations_url"]
    annotations_subpath = config["annotations_subpath"]
    images_zip_url = config["images_zip_url"]
    exclude_cat_names: list[str] = config.get("exclude_cat_names", [])

    json_path = _get_or_download_annotations(
        raw_root, annotations_url, annotations_subpath
    )
    print(f"[coco_nonfood] Loading COCO annotations from {json_path} ...")
    coco = COCO(json_path)

    # Collect category IDs to exclude
    all_cats = coco.loadCats(coco.getCatIds())
    exclude_set = {name.lower() for name in exclude_cat_names}
    exclude_cat_ids = [
        cat["id"] for cat in all_cats if cat["name"].lower() in exclude_set
    ]

    all_img_ids = set(coco.getImgIds())
    excluded_img_ids: set[int] = set()
    for cat_id in exclude_cat_ids:
        excluded_img_ids.update(coco.getImgIds(catIds=[cat_id]))

    non_food_ids = all_img_ids - excluded_img_ids
    print(
        f"[coco_nonfood] {len(non_food_ids)} non-food image IDs (excluded {len(excluded_img_ids)} food-adjacent)"
    )

    out_dir = Path(raw_root)
    out_dir.mkdir(parents=True, exist_ok=True)

    cache_dir = Path(raw_root).parent / ".cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    zip_path = _download_images_zip(cache_dir, images_zip_url)

    print(f"[coco_nonfood] Extracting non-food images from zip ...")
    saved = existing
    with zipfile.ZipFile(zip_path) as zf:
        # Build lookup: COCO filenames are zero-padded 12-digit IDs like 000000123456.jpg
        for member in zf.namelist():
            stem = Path(member).stem
            if not stem.isdigit():
                continue
            img_id = int(stem)
            if img_id not in non_food_ids:
                continue
            if target_count is not None and saved >= target_count:
                break

            out_path = out_dir / f"{img_id}.jpg"
            if out_path.exists():
                saved += 1
                continue

            # Read from zip without extracting to disk — saves ~18GB temp space
            data = zf.read(member)
            out_path.write_bytes(data)
            saved += 1

    return _count_existing(raw_root)


if __name__ == "__main__":
    import yaml

    parser = argparse.ArgumentParser(description="Acquire non-food COCO images.")
    parser.add_argument("--config", default="training/data_sources.yaml")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    with open(args.config) as fh:
        sources = yaml.safe_load(fh)["sources"]

    cfg = sources["coco_nonfood"]
    existing = _count_existing(cfg["raw_root"])
    target_count = cfg.get("target_count")

    if args.dry_run:
        if target_count is None:
            print(
                f"[coco_nonfood] dry-run: {existing} present, would download all non-food images (no cap)"
            )
        else:
            print(
                f"[coco_nonfood] dry-run: {existing} present, would download {max(0, target_count - existing)} more"
            )
    else:
        result = acquire(cfg, cfg["raw_root"], target_count, cfg.get("seed", 20260326))
        print(f"[coco_nonfood] Done. {result} images.")
