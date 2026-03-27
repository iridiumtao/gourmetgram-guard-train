"""Acquire all datasets required for guard model training."""

from __future__ import annotations

import argparse
from pathlib import Path

import yaml


def preflight(
    config_path: str = "training/data_sources.yaml", *, check_only: bool = False
) -> None:
    """Acquire all necessary datasets before training begins."""
    with open(config_path) as fh:
        data = yaml.safe_load(fh)
    sources: dict = data.get("sources", {})

    for source_name, cfg in sources.items():
        raw_root = cfg["raw_root"]
        target_count = cfg["target_count"]
        seed = cfg.get("seed", 20260326)

        root_path = Path(raw_root)

        existing = 0
        if root_path.exists():
            for suffix in ("*.jpg", "*.jpeg", "*.png"):
                existing += len(list(root_path.rglob(suffix)))

        if not check_only:
            if target_count is not None and existing < target_count:
                if source_name == "food101":
                    from scripts.acquire.food101 import acquire
                elif source_name == "coco_nonfood":
                    from scripts.acquire.coco_nonfood import acquire
                elif source_name == "openimages_weapons":
                    from scripts.acquire.openimages_weapons import acquire
                else:
                    raise ValueError(f"Unknown source: {source_name}")

                acquire(cfg, raw_root, target_count, seed)

        final_count = 0
        if root_path.exists():
            for suffix in ("*.jpg", "*.jpeg", "*.png"):
                final_count += len(list(root_path.rglob(suffix)))

        if target_count is not None and final_count < target_count:
            raise RuntimeError(
                f"Data source {source_name} failed quota: requested {target_count}, have {final_count}"
            )

        if target_count is None:
            print(f"[preflight] {source_name}: {final_count} (no cap) ✓")
        else:
            print(f"[preflight] {source_name}: {final_count}/{target_count} ✓")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="training/data_sources.yaml")
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    preflight(args.config, check_only=args.check_only)


if __name__ == "__main__":
    main()
