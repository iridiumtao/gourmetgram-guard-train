from __future__ import annotations

import unittest

import numpy as np

from training.metrics import (
    binary_metrics_from_probs,
    select_recall_floor_threshold,
    sweep_f1_thresholds,
)


class MetricsTests(unittest.TestCase):
    def test_binary_metrics_from_probs_returns_confusion_counts(self) -> None:
        metrics = binary_metrics_from_probs([0.9, 0.8, 0.4, 0.1], [1, 1, 0, 0], 0.5)
        self.assertEqual(metrics["tp"], 2.0)
        self.assertEqual(metrics["fp"], 0.0)
        self.assertEqual(metrics["fn"], 0.0)
        self.assertEqual(metrics["tn"], 2.0)
        self.assertAlmostEqual(metrics["accuracy"], 1.0)

    def test_f1_sweep_picks_best_threshold(self) -> None:
        threshold, metrics = sweep_f1_thresholds(
            [0.95, 0.8, 0.69, 0.68, 0.2],
            [1, 1, 0, 0, 0],
            thresholds=np.array([0.3, 0.5, 0.7, 0.9]),
        )
        self.assertAlmostEqual(threshold, 0.7)
        self.assertAlmostEqual(metrics["f1"], 1.0)

    def test_recall_floor_prefers_precise_candidate(self) -> None:
        threshold, metrics = select_recall_floor_threshold(
            [0.95, 0.82, 0.61, 0.58, 0.49, 0.2],
            [1, 1, 1, 0, 0, 0],
            min_recall=2 / 3,
        )
        self.assertAlmostEqual(threshold, 0.6)
        self.assertGreaterEqual(metrics["recall"], 2 / 3)
        self.assertAlmostEqual(metrics["precision"], 1.0)


if __name__ == "__main__":
    unittest.main()
