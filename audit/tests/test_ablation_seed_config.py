"""Keep ablation seeds paired with the full ten-seed evaluation."""
import ast
import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
NOTEBOOK = ROOT / "notebooks/giai_doan_2_model/training_full_mlp_three_methods.ipynb"


class AblationSeedConfigTests(unittest.TestCase):
    def test_ablation_uses_all_ten_main_seeds(self):
        notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
        assignments = {}
        for cell in notebook["cells"]:
            if cell.get("cell_type") != "code":
                continue
            tree = ast.parse("".join(cell.get("source", [])))
            for node in ast.walk(tree):
                if isinstance(node, ast.Assign):
                    for target in node.targets:
                        if isinstance(target, ast.Name) and target.id in {"SEEDS", "ABLATION_SEEDS"}:
                            assignments[target.id] = ast.unparse(node.value)
        self.assertEqual(assignments["SEEDS"], "list(range(42, 52))")
        self.assertEqual(assignments["ABLATION_SEEDS"], "SEEDS")


if __name__ == "__main__":
    unittest.main()
