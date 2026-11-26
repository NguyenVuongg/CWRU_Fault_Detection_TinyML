"""Run a non-destructive, one-seed CV probe of three saved feature branches.

This is diagnostic only (not a replacement performance estimate). It writes only
exp_env/out/probe_20261126/. Run at repository root with .venv311 Python.
"""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from src import features_full, mlp_experiment, models

ROOT = Path(__file__).resolve().parents[2]
TABLE_DIR = ROOT / "notebooks/giai_doan_1_tien_xu_ly/outputs/tables"
OUT = ROOT / "exp_env/out/probe_20261126"
METHODS = {
    "hybrid": "features_mlp_hybrid.parquet",
    "hilbert_offline": "features_mlp_hilbert.parquet",
    "hilbert_block": "features_mlp_hilbert_block.parquet",
}
SEED = 42
EPOCHS = 40
BATCH_SIZE = 32
CLASS_NAMES = ["Normal", "IR", "OR", "B"]
CLASS_TO_ID = {name: i for i, name in enumerate(CLASS_NAMES)}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    if "--summary-only" in sys.argv:
        feature_audit = pd.read_csv(OUT / "feature_correlations.csv")
        window_rows = pd.read_csv(OUT / "window_predictions_seed42.csv")
        cross_rows = pd.read_csv(OUT / "cross_method_perturbation.csv")
        perturb_rows = pd.read_csv(OUT / "feature_group_perturbation.csv")
        print("max feature differences by method pair:")
        print(feature_audit.groupby(["left", "right"]).max_abs_difference.max().to_string())
        print("window prediction agreement by method pair:")
        wp = window_rows.pivot(index=["seed", "fold", "file_id", "window_idx"],
                               columns="input_method", values="y_pred")
        method_names = list(METHODS)
        for i, left in enumerate(method_names):
            for right in method_names[i+1:]:
                print(f"{left} vs {right}: {(wp[left] == wp[right]).sum()}/{len(wp)}")
        print("cross-method model probes:\n", cross_rows.groupby(
            ["trained_method", "input_method"])[["changed_windows_vs_own", "agreement_vs_own", "max_probability_abs_delta"]
        ].mean().to_string())
        print("feature perturbation:\n", perturb_rows.groupby(
            ["trained_method", "perturbed_group"])[["changed_windows", "agreement", "max_probability_abs_delta"]
        ].mean().to_string())
        return
    tables = {m: pd.read_parquet(TABLE_DIR / f) for m, f in METHODS.items()}
    ref = tables["hybrid"].sort_values(["file_id", "window_idx"]).reset_index(drop=True)
    feature_cols = features_full.feature_columns(ref, expected_count=28, strict_prefix=True)
    keys = ["file_id", "window_idx"]
    ref_keys = ref[keys]
    table_hashes = {}
    for method, df in tables.items():
        df = df.sort_values(keys).reset_index(drop=True)
        tables[method] = df
        path = TABLE_DIR / METHODS[method]
        table_hashes[method] = sha256(path)
        if len(df) != len(ref) or df[keys].duplicated().any():
            raise AssertionError(f"{method}: row count/key uniqueness differs")
        if not df[keys].equals(ref_keys):
            raise AssertionError(f"{method}: sorted (file_id, window_idx) keys differ")

    feature_audit = []
    for left, right in (("hybrid", "hilbert_offline"),
                        ("hybrid", "hilbert_block"),
                        ("hilbert_offline", "hilbert_block")):
        a, b = tables[left][feature_cols], tables[right][feature_cols]
        for name in feature_cols:
            av, bv = a[name].to_numpy(float), b[name].to_numpy(float)
            corr = float(np.corrcoef(av, bv)[0, 1]) if np.std(av) and np.std(bv) else np.nan
            feature_audit.append({
                "left": left, "right": right, "feature": name,
                "pearson": corr,
                "max_abs_difference": float(np.max(np.abs(av - bv))),
                "exact_equal": bool(np.array_equal(av, bv, equal_nan=True)),
            })
    pd.DataFrame(feature_audit).to_csv(OUT / "feature_correlations.csv", index=False)

    manifest = pd.read_csv(TABLE_DIR / "manifest_with_folds.csv", dtype={"file_id": str})
    assignment = manifest.drop_duplicates("file_id").set_index("file_id")[f"fold_seed_{SEED}"].astype(int)
    folds = []
    for fold_id in sorted(assignment.unique()):
        test_files = assignment.index[assignment == fold_id].tolist()
        train_files = assignment.index[assignment != fold_id].tolist()
        folds.append((train_files, test_files))

    # Keep each fitted model only long enough to measure same-branch, cross-branch,
    # and feature-ablation responses on the exact same held-out windows.
    window_rows, cross_rows, perturb_rows, file_rows = [], [], [], []
    for fold_id, (train_files, test_files) in enumerate(folds, start=1):
        test_mask = ref.file_id.astype(str).isin(test_files).to_numpy()
        train_mask = ref.file_id.astype(str).isin(train_files).to_numpy()
        for trained_method in METHODS:
            train_df = tables[trained_method].loc[train_mask].reset_index(drop=True)
            test_df = tables[trained_method].loc[test_mask].reset_index(drop=True)
            model, scaler, _ = mlp_experiment._fit_one_fold(
                train_df, feature_cols, SEED, fold_id, CLASS_NAMES, CLASS_TO_ID,
                EPOCHS, BATCH_SIZE, 1e-3,
                {"hidden_units": (32, 16), "dropout_rate": 0.1, "l2_reg": 1e-4},
                False, label_col="label",
            )
            x_test = scaler.transform(test_df[feature_cols].to_numpy(np.float32))
            y_true = test_df.label.map(CLASS_TO_ID).to_numpy()
            base_prob = model.predict(x_test, verbose=0)
            base_pred = np.argmax(base_prob, axis=1)
            for i, row in test_df.iterrows():
                window_rows.append({
                    "trained_method": trained_method, "input_method": trained_method,
                    "seed": SEED, "fold": fold_id, "file_id": row.file_id,
                    "window_idx": row.window_idx, "y_true": row.label,
                    "y_pred": CLASS_NAMES[int(base_pred[i])],
                    "max_probability": float(np.max(base_prob[i])),
                })
            for input_method in METHODS:
                candidate = tables[input_method].loc[test_mask].reset_index(drop=True)
                if not candidate[keys].equals(test_df[keys]):
                    raise AssertionError("cross-method test keys/order mismatch")
                x_cross = scaler.transform(candidate[feature_cols].to_numpy(np.float32))
                p_cross = model.predict(x_cross, verbose=0)
                y_cross = np.argmax(p_cross, axis=1)
                cross_rows.append({
                    "trained_method": trained_method, "input_method": input_method,
                    "seed": SEED, "fold": fold_id, "n_windows": len(y_true),
                    "changed_windows_vs_own": int(np.sum(y_cross != base_pred)),
                    "agreement_vs_own": float(np.mean(y_cross == base_pred)),
                    "max_probability_abs_delta": float(np.max(np.abs(p_cross-base_prob))),
                    "accuracy": float(np.mean(y_cross == y_true)),
                })
            # Replace each feature group with its train mean (zero after StandardScaler).
            groups = {
                "time": [c for c in feature_cols if c.startswith("time_")],
                "order": [c for c in feature_cols if c.startswith("order_")],
                "envelope": [c for c in feature_cols if c.startswith("envelope_")],
            }
            for group_name, columns in groups.items():
                x_perturbed = x_test.copy()
                positions = [feature_cols.index(c) for c in columns]
                x_perturbed[:, positions] = 0.0
                p_perturbed = model.predict(x_perturbed, verbose=0)
                y_perturbed = np.argmax(p_perturbed, axis=1)
                perturb_rows.append({
                    "trained_method": trained_method, "perturbed_group": group_name,
                    "seed": SEED, "fold": fold_id, "n_windows": len(y_true),
                    "changed_windows": int(np.sum(y_perturbed != base_pred)),
                    "agreement": float(np.mean(y_perturbed == base_pred)),
                    "max_probability_abs_delta": float(np.max(np.abs(p_perturbed-base_prob))),
                })
            file_rows.extend(
                {**row, "method": trained_method, "seed": SEED, "fold": fold_id}
                for row in mlp_experiment.aggregate_file_predictions(
                    test_df, base_prob, CLASS_NAMES, label_col="label"
                )
            )
            del model

    pd.DataFrame(window_rows).to_csv(OUT / "window_predictions_seed42.csv", index=False)
    pd.DataFrame(cross_rows).to_csv(OUT / "cross_method_perturbation.csv", index=False)
    pd.DataFrame(perturb_rows).to_csv(OUT / "feature_group_perturbation.csv", index=False)
    pd.DataFrame(file_rows).to_csv(OUT / "file_predictions_seed42.csv", index=False)
    pd.DataFrame([{"method": m, "sha256": h} for m, h in table_hashes.items()]).to_csv(
        OUT / "feature_hashes.csv", index=False
    )
    print(f"rows={len(ref)} features={len(feature_cols)} methods={len(METHODS)} folds={len(folds)} seed={SEED}")
    print("feature hashes:\n", pd.DataFrame([{"method": m, "sha256": h} for m, h in table_hashes.items()]).to_string(index=False))
    print("key alignment: exact after sorting; unique keys per table")
    print("max feature differences by method pair:")
    print(pd.DataFrame(feature_audit).groupby(["left", "right"]).max_abs_difference.max().to_string())
    print("window prediction agreement by method pair:")
    wp = pd.DataFrame(window_rows).pivot(index=["seed", "fold", "file_id", "window_idx"],
                                         columns="input_method", values="y_pred")
    method_names = list(METHODS)
    for i, left in enumerate(method_names):
        for right in method_names[i+1:]:
            print(f"{left} vs {right}: {(wp[left] == wp[right]).sum()}/{len(wp)}")
    print("cross-method model probes:\n", pd.DataFrame(cross_rows).groupby(
        ["trained_method", "input_method"])[["changed_windows_vs_own", "agreement_vs_own", "max_probability_abs_delta"]
    ].mean().to_string())
    print("feature perturbation:\n", pd.DataFrame(perturb_rows).groupby(
        ["trained_method", "perturbed_group"])[["changed_windows", "agreement", "max_probability_abs_delta"]
    ].mean().to_string())


if __name__ == "__main__":
    main()
