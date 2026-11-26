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

    def test_deployment_method_is_predeclared_and_margin_is_fixed(self):
        notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
        trees = [ast.parse("".join(cell.get("source", [])))
                 for cell in notebook["cells"] if cell.get("cell_type") == "code"]
        assignments = {}
        names = set()
        for tree in trees:
            for node in ast.walk(tree):
                if isinstance(node, ast.Assign):
                    for target in node.targets:
                        if isinstance(target, ast.Name) and target.id in {
                            "PRIMARY_METHOD", "DEPLOY_METHOD", "NONINFERIORITY_MARGIN"
                        }:
                            assignments[target.id] = ast.unparse(node.value)
                if isinstance(node, ast.Name):
                    names.add(node.id)
        self.assertEqual(assignments["PRIMARY_METHOD"], "'hybrid'")
        self.assertEqual(assignments["DEPLOY_METHOD"], "PRIMARY_METHOD")
        self.assertEqual(assignments["NONINFERIORITY_MARGIN"], "0.03")
        self.assertNotIn("BEST_METHOD", names)


if __name__ == "__main__":
    unittest.main()
