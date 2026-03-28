# GourmetGram Guard Model Training

Train the food boundary guard and harmful content guard for the GourmetGram safeguarded inference pipeline.

## Prerequisites

- Python 3.11+
- CUDA-capable GPU (training targets Chameleon GPU nodes)
- ~25 GB disk space for datasets

## Setup

```bash
pip install -r requirements.txt
```

## Dataset Provenance

| Dataset | License | Source URL | Purpose |
|---------|---------|------------|---------|
| Food-101 | MIT | https://huggingface.co/datasets/food101 | Food boundary guard positives |
| COCO 2017 | CC-BY-4.0 | https://cocodataset.org | Food boundary guard negatives (non-food) |
| Open Images V7 | CC-BY-4.0 | https://storage.googleapis.com/openimages/web/index.html | Harmful content guard positives (weapons) |

## Workflow

### 1. Acquire Datasets

```bash
python acquire_data.py
```

Downloads Food-101, COCO non-food, and OpenImages weapon images into `data/raw/`.
Use `--check-only` to verify quotas without downloading:

```bash
python acquire_data.py --check-only
```

### 2. Generate Manifests

```bash
python scripts/generate_manifests.py
python scripts/generate_harmful_manifests.py
```

Writes train/val CSV manifests to `training/manifests/`.

### 3. Train Models

```bash
python train_food_boundary_guard.py --full-run
python train_harmful_content_guard.py --full-run
```

Writes `.pth` weights, JSON metrics, and Markdown reports to `artifacts/weights/` and `training/reports/`.

Use `--smoke-run` for a quick sanity check (1 epoch, minimal batches).

### 4. Evaluate

```bash
python evaluate_guards.py
```

Writes `artifacts/weights/guard_evaluation.json` and `training/reports/guard_evaluation.md`.

## Expected Output Metrics

| Guard | Key Metric | Expected Value | Threshold |
|-------|------------|----------------|-----------|
| Food Boundary | F1 | ≥ 0.99 | ~0.45 |
| Harmful Content | Recall | ≥ 0.95 | ~0.70 |

## Preprocessing Contract

All guards use the same inference transform (must match serving-side preprocessing):

```
Resize(256) → CenterCrop(224) → ToTensor() → Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
```

## Running Tests

```bash
pip install -r requirements.txt
pytest
```

Evaluation regression tests use a few JPEGs under `tests/fixtures/sample_images/` (checked in) so the suite does not require downloading full datasets.

## Repository Layout

- `training/`: shared dataset loading, metrics, modeling, and evaluation helpers
- `scripts/`: dataset acquisition and manifest generation
- `artifacts/weights/`: checkpoints and sidecar metrics (large files gitignored; add fixtures for CI as needed)
- `tests/`: unit and integration tests against checked-in manifests and weights

## Troubleshooting

- If acquisition fails on a shared cluster, confirm outbound HTTPS and disk quota before re-running `acquire_data.py`.
- If training OOMs, reduce `batch_size` in the YAML configs or use `--smoke-run` to validate wiring before a full run.

## License

Training code and documentation follow the same license as the parent course materials unless noted otherwise.
