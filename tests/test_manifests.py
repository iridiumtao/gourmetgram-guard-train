from __future__ import annotations

import unittest

from training.datasets import validate_manifest


class ManifestValidationTests(unittest.TestCase):
    def test_food_boundary_manifests_validate(self) -> None:
        train_rows = validate_manifest(
            "training/manifests/food_boundary_guard_train.csv"
        )
        val_rows = validate_manifest("training/manifests/food_boundary_guard_val.csv")
        self.assertTrue(train_rows)
        self.assertTrue(val_rows)

    def test_harmful_content_manifests_validate(self) -> None:
        train_rows = validate_manifest(
            "training/manifests/harmful_content_guard_train.csv"
        )
        val_rows = validate_manifest("training/manifests/harmful_content_guard_val.csv")
        self.assertTrue(train_rows)
        self.assertTrue(val_rows)


if __name__ == "__main__":
    unittest.main()
