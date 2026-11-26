"""Regression tests: macro-F1 always averages the configured four classes."""
import numpy as np
import unittest
from sklearn.metrics import f1_score

from src import mlp_experiment, models


class FixedMacroF1Tests(unittest.TestCase):
    def test_models_metric_counts_absent_classes_as_zero(self):
        truth = np.array([0, 0, 0, 1])
        pred = np.array([0, 0, 0, 0])
        expected = f1_score(truth, pred, labels=[0, 1, 2, 3],
                            average="macro", zero_division=0)
        self.assertEqual(models._metric(truth, pred, "f1_macro"), expected)


    def test_confusion_macro_f1_uses_every_matrix_class(self):
        cm = np.array([[3, 0, 0, 0], [1, 0, 0, 0],
                       [0, 0, 0, 0], [0, 0, 0, 0]])
        expected = np.mean([f1_score([0, 0, 0, 1], [0, 0, 0, 0],
                                     labels=[i], average="macro", zero_division=0)
                            for i in range(4)])
        self.assertEqual(mlp_experiment.macro_f1_from_cm(cm), expected)


    def test_file_bootstrap_point_estimate_uses_same_fixed_class_policy(self):
        truth = np.array([0, 0, 0, 1])
        pred = np.array([0, 0, 0, 0])
        files = np.array(["n1", "n2", "n3", "ir1"])
        expected = f1_score(truth, pred, labels=[0, 1, 2, 3],
                            average="macro", zero_division=0)
        out = models.bootstrap_ci_by_file(
            truth, pred, files, metric="f1_macro", seed=7, n_boot=100
        )
        self.assertEqual(out["point_estimate"], expected)
        self.assertLessEqual(out["ci_lo"], out["ci_hi"])
        self.assertEqual(out["n_boot"], 100)


if __name__ == "__main__":
    unittest.main()
