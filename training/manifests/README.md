# Training Manifest Contracts

Manifest format contracts for guard model training.

## Artifact Layout

- `data/raw/`: downloaded Food-101, COCO, weapon-context, and template assets
- `data/intermediate/`: filtered image lists, relabeling notes, and manifest generation intermediates
- `training/manifests/`: checked-in schemas plus auditable train/validation manifests
- `artifacts/weights/`: final `.pth` checkpoints and machine-readable metrics sidecars

## Shared Row Schema

Required fields for both guards:

```text
image_path,label,split,source,group_id,notes
```

## Food Boundary Guard Targets

- Food positives: about 2000 `Food-101` images, uniformly sampled across all 101 classes
- Non-food negatives: about 2000 `COCO` images excluding `pizza`, `hot dog`, `sandwich`, `donut`, `cake`, `broccoli`, `carrot`, `apple`, `orange`, and `banana`
- Validation split: stratified 20% holdout

## Harmful Content Guard Targets

- Harmful positives: about 600 weapon-detection images
- Harmful positives: about 400 Open Images contextual weapon scenes
- Harmful positives: about 200 COCO kitchen-knife scenes
- Safe negatives: about 2000 COCO and Food-101 scenes without weapons
