from __future__ import annotations

import unittest

from training.preprocess import INFERENCE_TRANSFORM


class PreprocessParityTests(unittest.TestCase):
    def test_inference_transform_matches_app_contract(self) -> None:
        # Verify INFERENCE_TRANSFORM matches the ImageNet preprocessing contract
        actual = INFERENCE_TRANSFORM.transforms
        self.assertEqual(type(actual[0]).__name__, "Resize")
        self.assertEqual(type(actual[1]).__name__, "CenterCrop")
        self.assertEqual(type(actual[2]).__name__, "ToTensor")
        self.assertEqual(type(actual[3]).__name__, "Normalize")
        self.assertEqual(actual[0].size, 256)
        self.assertEqual(actual[1].size, (224, 224))
        self.assertEqual(actual[3].mean, [0.485, 0.456, 0.406])
        self.assertEqual(actual[3].std, [0.229, 0.224, 0.225])


if __name__ == "__main__":
    unittest.main()
