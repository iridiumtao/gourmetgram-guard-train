"""Generate an evaluation report for both guards."""

from __future__ import annotations

import json
from pathlib import Path

from training.evaluation import (
    evaluate_food_boundary_guard,
    evaluate_harmful_content_guard,
    render_evaluation_markdown,
)


def main() -> None:
    food_result = evaluate_food_boundary_guard()
    harmful_result = evaluate_harmful_content_guard()

    payload = {
        "food_boundary_guard": food_result,
        "harmful_content_guard": harmful_result,
    }
    json_path = Path("artifacts/weights/guard_evaluation.json")
    report_path = Path("training/reports/guard_evaluation.md")
    json_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    report_path.write_text(render_evaluation_markdown(food_result, harmful_result))
    print(f"Wrote {json_path}")
    print(f"Wrote {report_path}")


if __name__ == "__main__":
    main()
