"""Recompute historical file-level CV metrics with fixed-four labels.

Run from repository root:
  .venv311/Scripts/python.exe audit/recompute/historical_fixed_metrics.py

Reads the preserved historical predictions and manifest; writes only under
audit/recompute/historical_fixed_metrics/.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, recall_score

from src.io_utils import add_physical_defect_id

ROOT = Path(__file__).resolve().parents[2]
PRED_PATH = ROOT / "notebooks/giai_doan_2_model/outputs/training_mlp_three_methods/predictions_file_level.csv"
MANIFEST_PATH = ROOT / "notebooks/giai_doan_1_tien_xu_ly/outputs/tables/manifest_with_folds.csv"
OUT = ROOT / "audit/recompute/historical_fixed_metrics"
LABELS = ("Normal", "IR", "OR", "B")
LABEL_IDS = {label: i for i, label in enumerate(LABELS)}
N_BOOT = 2000
BOOT_SEED = 20240


def fixed_f1(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    cm = confusion_matrix(y_true, y_pred, labels=np.arange(4))
    tp = np.diag(cm).astype(float)
    denominator = 2 * tp + cm.sum(0) - tp + cm.sum(1) - tp
    per_class = np.divide(2 * tp, denominator, out=np.zeros(4), where=denominator > 0)
    return float(per_class.mean())


def main() -> None:
    pred = pd.read_csv(PRED_PATH, dtype={"file_id": str})
    manifest = pd.read_csv(MANIFEST_PATH, dtype={"file_id": str}).drop_duplicates("file_id")
    manifest = add_physical_defect_id(manifest)
    expected_files = set(manifest.file_id.astype(str))
    required = {"file_id", "y_true", "y_pred", "method", "variant", "seed", "fold"}
    if not required.issubset(pred.columns):
        raise ValueError(f"prediction columns missing: {sorted(required-set(pred.columns))}")
    pred["file_id"] = pred.file_id.astype(str)
    if set(pred.file_id) != expected_files:
        raise ValueError("historical prediction file coverage differs from manifest")
    if pred.duplicated(["method", "variant", "seed", "file_id"]).any():
        raise ValueError("duplicate historical method/variant/seed/file predictions")
    if not set(pred.y_true).issubset(set(LABELS)) or not set(pred.y_pred).issubset(set(LABELS)):
        raise ValueError("unknown historical label")

    meta = manifest.set_index("file_id")[["label", "physical_defect_id"]]
    pred = pred.merge(meta.reset_index(), on="file_id", how="left", validate="many_to_one")
    if not (pred.y_true == pred.label).all():
        raise ValueError("prediction truth label differs from manifest")
    if pred.physical_defect_id.isna().any():
        raise ValueError("physical defect group missing")

    group_ids = sorted(pred.drop_duplicates("file_id").physical_defect_id.astype(str).unique())
    if len(group_ids) != 13:
        raise ValueError(f"expected 13 bootstrap groups; found {len(group_ids)}")
    file_order = sorted(expected_files)
    cluster_by_file = meta.physical_defect_id.astype(str).to_dict()
    cluster_index = {gid: i for i, gid in enumerate(group_ids)}
    rng = np.random.default_rng(BOOT_SEED)
    draw_counts = np.zeros((N_BOOT, len(group_ids)), dtype=np.int16)
    for b in range(N_BOOT):
        selected = rng.integers(0, len(group_ids), size=len(group_ids))
        draw_counts[b] = np.bincount(selected, minlength=len(group_ids))
    group_by_file = np.asarray([cluster_index[cluster_by_file[fid]] for fid in file_order])

    summary_rows, seed_rows, recall_rows, confusion_rows = [], [], [], []
    for (method, variant), condition in pred.groupby(["method", "variant"], sort=True):
        seed_bootstrap_scores = []
        condition_seed_rows = []
        for seed, frame in condition.groupby("seed", sort=True):
            frame = frame.set_index("file_id").loc[file_order]
            truth = frame.y_true.map(LABEL_IDS).to_numpy(dtype=int)
            guess = frame.y_pred.map(LABEL_IDS).to_numpy(dtype=int)
            if len(frame) != len(expected_files):
                raise ValueError(f"{method}/{variant}/seed={seed}: expected one prediction per file")
            codes = truth * 4 + guess
            group_confusions = np.zeros((len(group_ids), 16), dtype=np.int32)
            np.add.at(group_confusions, (group_by_file, codes), 1)
            boot_cm = (draw_counts @ group_confusions).reshape(N_BOOT, 4, 4)
            tp = np.diagonal(boot_cm, axis1=1, axis2=2).astype(float)
            denominator = 2 * tp + boot_cm.sum(axis=1) - tp + boot_cm.sum(axis=2) - tp
            class_f1 = np.divide(2 * tp, denominator, out=np.zeros_like(tp), where=denominator > 0)
            seed_bootstrap_scores.append(class_f1.mean(axis=1))
            cm = confusion_matrix(truth, guess, labels=np.arange(4))
            rec = recall_score(truth, guess, labels=np.arange(4), average=None, zero_division=0)
            row = {"method": method, "variant": variant, "seed": int(seed),
                   "accuracy": float(np.mean(truth == guess)), "macro_f1_fixed4": fixed_f1(truth, guess)}
            condition_seed_rows.append(row)
            seed_rows.append(row)
            for i, label in enumerate(LABELS):
                recall_rows.append({"method": method, "variant": variant, "seed": int(seed),
                                    "class": label, "support": int(np.sum(truth == i)),
                                    "recall": float(rec[i])})
            for i, true_label in enumerate(LABELS):
                for j, pred_label in enumerate(LABELS):
                    confusion_rows.append({"method": method, "variant": variant, "seed": int(seed),
                                           "true": true_label, "pred": pred_label,
                                           "count": int(cm[i, j])})
        if len(seed_bootstrap_scores) != 10:
            raise ValueError(f"{method}/{variant}: expected 10 seeds, found {len(seed_bootstrap_scores)}")
        scores = np.mean(seed_bootstrap_scores, axis=0)
        seed_frame = pd.DataFrame(condition_seed_rows)
        summary_rows.append({"method": method, "variant": variant, "n_files": len(expected_files),
                             "n_groups": len(group_ids), "n_seeds": seed_frame.seed.nunique(),
                             "macro_f1_fixed4_mean": seed_frame.macro_f1_fixed4.mean(),
                             "macro_f1_sd_seeds": seed_frame.macro_f1_fixed4.std(ddof=1),
                             "macro_f1_ci_lo_group_bootstrap": np.percentile(scores, 2.5),
                             "macro_f1_ci_hi_group_bootstrap": np.percentile(scores, 97.5)})

    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(summary_rows).to_csv(OUT / "summary.csv", index=False)
    pd.DataFrame(seed_rows).to_csv(OUT / "metrics_by_seed.csv", index=False)
    pd.DataFrame(recall_rows).to_csv(OUT / "recall_support_by_class_seed.csv", index=False)
    pd.DataFrame(confusion_rows).groupby(["method", "variant", "true", "pred"], as_index=False)["count"].sum().to_csv(
        OUT / "confusion_counts_over_seeds.csv", index=False)
    print(f"predictions={len(pred)} methods={pred.method.nunique()} variants={pred.variant.nunique()} "
          f"files={len(expected_files)} seeds={pred.seed.nunique()} groups={len(group_ids)}")
    print(pd.DataFrame(summary_rows).to_string(index=False))
    print(f"bootstrap=B{N_BOOT} seed={BOOT_SEED}; output={OUT.relative_to(ROOT).as_posix()}")


if __name__ == "__main__":
    main()
