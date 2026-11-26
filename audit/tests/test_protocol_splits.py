"""Unit checks for approved LOLO/LODO keys and coverage contracts."""
import unittest
from pathlib import Path

import pandas as pd

from src import io_utils, splitting

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / "notebooks/giai_doan_1_tien_xu_ly/outputs/tables/manifest_with_folds.csv"


class ProtocolSplitTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        raw = pd.read_csv(MANIFEST, dtype={"file_id": str})
        cls.manifest = io_utils.add_physical_defect_id(raw.drop_duplicates("file_id"))

    def test_normal_is_one_group_per_recording_and_fault_ids_span_loads(self):
        normal = self.manifest[self.manifest.label == "Normal"]
        self.assertEqual(normal.physical_defect_id.nunique(), 4)
        for _, group in self.manifest[self.manifest.label != "Normal"].groupby("physical_defect_id"):
            self.assertEqual(group.load_hp.nunique(), 4)

    def test_leave_one_load_out_has_four_disjoint_class_complete_folds(self):
        splits = splitting.leave_one_load_out_splits(self.manifest)
        self.assertEqual(len(splits), 4)
        for train, test in splits:
            self.assertEqual(len(train), 30)
            self.assertEqual(len(test), 10)
            self.assertFalse(set(train) & set(test))

    def test_leave_one_defect_out_has_disjoint_groups_and_class_complete_train(self):
        splits = splitting.leave_one_defect_out_splits(self.manifest)
        self.assertEqual(len(splits), self.manifest.physical_defect_id.nunique())
        labels = self.manifest.set_index("file_id").label
        for train, test in splits:
            self.assertFalse(set(train) & set(test))
            self.assertEqual(set(labels.loc[train]), {"Normal", "IR", "OR", "B"})


if __name__ == "__main__":
    unittest.main()
