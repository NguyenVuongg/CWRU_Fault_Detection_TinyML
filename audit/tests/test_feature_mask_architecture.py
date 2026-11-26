"""Ensure ablation masks preserve the locked 28→32→16→4 MLP input shape."""
import unittest

import numpy as np
import pandas as pd

from src.mlp_experiment import _fit_one_fold


class FeatureMaskArchitectureTests(unittest.TestCase):
    def test_masking_groups_keeps_twenty_eight_dimensional_input(self):
        rng = np.random.default_rng(12)
        cols = [f"feature_{i}" for i in range(28)]
        x = rng.normal(size=(16, 28)).astype(np.float32)
        frame = pd.DataFrame(x, columns=cols)
        frame["label"] = ["Normal", "IR", "OR", "B"] * 4
        model, scaler, _ = _fit_one_fold(
            frame, cols, seed=42, fold_id=1,
            class_names=("Normal", "IR", "OR", "B"),
            class_to_id={"Normal": 0, "IR": 1, "OR": 2, "B": 3},
            epochs=1, batch_size=8, learning_rate=1e-3,
            mlp_kwargs={"hidden_units": (32, 16), "dropout_rate": 0.1, "l2_reg": 1e-4},
            use_class_weight=False, feature_mask=cols[7:],
        )
        self.assertEqual(model.input_shape, (None, 28))
        self.assertEqual(model.output_shape, (None, 4))
        self.assertEqual(len(scaler.mean_), 28)


if __name__ == "__main__":
    unittest.main()
