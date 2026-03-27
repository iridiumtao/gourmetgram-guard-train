# Guard Weight Artifacts

Deployment-ready guard checkpoints in this repo are saved as descriptive `state_dict` files so they can load on CPU without CUDA or MPS.

## Naming

- `food_boundary_guard.pth`: food-boundary guard weights
- `food_boundary_guard_metrics.json`: machine-readable threshold and validation metrics beside the weights
- `food_boundary_guard_threshold_report.md`: Markdown report summarizing the selected threshold, precision, recall, F1, device, and provenance
- `harmful_content_guard.pth`: harmful-content guard weights
- `harmful_content_guard_metrics.json`: machine-readable threshold and validation metrics beside the weights
- `harmful_content_guard_threshold_report.md`: Markdown report summarizing the recall-floor threshold selection and provenance
- `guard_evaluation.json`: combined validation metrics, accuracy, and confusion matrices for both guards

## Data provenance

- Food-boundary positives are sampled from Food-101 with `label=1`.
- Food-boundary negatives are sampled from COCO with `label=0`, excluding food-adjacent categories such as `pizza`, `hot dog`, `sandwich`, `donut`, `cake`, `broccoli`, `carrot`, `apple`, `orange`, and `banana`.
- The checked-in manifests use deterministic fixtures for local smoke and fallback full runs when the real datasets are unavailable.

## CPU load check

```python
import torch
from training.modeling import build_binary_mobilenet

model = build_binary_mobilenet()
state_dict = torch.load(
    "artifacts/weights/food_boundary_guard.pth",
    map_location="cpu",
    weights_only=True,
)
model.load_state_dict(state_dict)
model.eval()
```

## Execution routes

- Smoke: `python train_food_boundary_guard.py --config training/configs/food_boundary_guard.yaml --device cpu --smoke-run --max-train-batches 2 --max-val-batches 2`
- Full run executed here: `python train_food_boundary_guard.py --config training/configs/food_boundary_guard.yaml --device cpu --full-run --output artifacts/weights/food_boundary_guard.pth --metrics-out artifacts/weights/food_boundary_guard_metrics.json --report-out training/reports/food_boundary_guard_threshold_report.md`

## Evaluation command

- Run `python evaluate_guards.py` to recompute the full validation evidence for both guards.
- The command writes `artifacts/weights/guard_evaluation.json` and `training/reports/guard_evaluation.md`.
- Use these artifacts when you need more than threshold-only reports: they include accuracy, precision, recall, F1, confusion matrices, and harmful held-out recall.
