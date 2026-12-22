"""Comparison reports and split checks for the CWRU 12 kHz experiment."""
from __future__ import annotations

from typing import Mapping, Sequence, Union

import numpy as np
import pandas as pd

from . import mlp_experiment as mlp
from .mlp_experiment import class_report as class_report


def _set_unique_index(frame: pd.DataFrame, keys: Union[str, list[str]]) -> pd.DataFrame:
    indexed = frame.set_index(keys)
    if not indexed.index.is_unique:
        raise ValueError(f"Index keys {keys!r} must be unique.")
    return indexed


def audit_folds(
    folds: Mapping[int, Sequence[tuple[Sequence[str], Sequence[str]]]],
    file_meta: pd.DataFrame,
    protocol: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Record the test assignment and any shared defect groups in each fold."""
    meta = _set_unique_index(file_meta, "file_id")
    defect = meta["physical_defect_id"]
    if defect.isna().any() or defect.astype(str).str.strip().eq("").any():
        raise ValueError("Benchmark requires a physical_defect_id for each file.")

    assignments, audit = [], []
    for seed, splits in folds.items():
        tested = [file_id for _, test in splits for file_id in test]
        if sorted(tested) != sorted(meta.index):
            raise ValueError(f"Seed {seed}: every file must be tested exactly once.")
        for fold, (train, test) in enumerate(splits, start=1):
            if len(train) != len(set(train)) or set(train) != set(meta.index).difference(test):
                raise ValueError(f"Seed {seed}, fold {fold}: invalid train/test file partition.")
            train_meta, test_meta = meta.loc[list(train)], meta.loc[list(test)]
            train_groups = set(train_meta["physical_defect_id"])
            test_groups = set(test_meta["physical_defect_id"])
            shared_groups = train_groups & test_groups
            test_loads = set(test_meta["load_hp"])
            held_out_load = len(test_loads) == 1 and test_loads.isdisjoint(train_meta["load_hp"])
            if protocol == "leave_one_load_out" and not held_out_load:
                raise ValueError(f"Seed {seed}, fold {fold}: test load is not held out.")
            if protocol == "leave_one_defect_out" and (len(test_groups) != 1 or shared_groups):
                raise ValueError(f"Seed {seed}, fold {fold}: test defect group is not held out.")
            audit.append({
                "seed": seed, "fold": fold,
                "n_train_files": len(train), "n_test_files": len(test),
                "n_train_defect_groups": len(train_groups), "n_test_defect_groups": len(test_groups),
                "n_shared_defect_groups": len(shared_groups),
                "shared_defect_groups": "; ".join(sorted(shared_groups)),
                "held_out_load_hp": next(iter(test_loads)) if held_out_load else None,
                "held_out_defect_group": next(iter(test_groups)) if len(test_groups) == 1 else None,
            })
            assignments.append(test_meta.reset_index()[
                ["file_id", "label", "class_label", "physical_defect_id", "load_hp"]
            ].assign(seed=seed, fold=fold))
    return pd.concat(assignments, ignore_index=True), pd.DataFrame(audit)


def validate_predictions(
    predictions: pd.DataFrame,
    fold_assignments: pd.DataFrame,
    methods: Sequence[str],
    *,
    sample_cols: Sequence[str],
) -> None:
    """Check each prediction against the saved test fold and true label."""
    expected = _set_unique_index(fold_assignments, ["seed", "file_id"])
    if set(predictions["method"]) != set(methods):
        raise ValueError("Prediction methods do not match the benchmark.")
    for method, rows in predictions.groupby("method"):
        if rows.duplicated(["seed", *sample_cols]).any():
            raise ValueError(f"{method}: duplicate test predictions.")
        actual = rows[["seed", "file_id", "fold", "y_true"]].drop_duplicates()
        actual = _set_unique_index(actual, ["seed", "file_id"])
        if len(actual) != len(expected) or not actual.index.isin(expected.index).all():
            raise ValueError(f"{method}: test file and seed coverage does not match the fold manifest.")
        target = expected.reindex(actual.index)
        if not (actual["fold"].eq(target["fold"]) & actual["y_true"].eq(target["label"])).all():
            raise ValueError(f"{method}: test fold or label does not match the fold manifest.")


def paired_file_comparison(
    predictions: pd.DataFrame,
    file_meta: pd.DataFrame,
    methods: Sequence[str],
    class_names: Sequence[str],
    primary_method: str,
    *,
    n_bootstrap: int = 5000,
    bootstrap_seed: int = 42,
) -> pd.DataFrame:
    """Stratified defect-group bootstrap on paired, fixed test predictions."""
    if n_bootstrap <= 0:
        raise ValueError("n_bootstrap must be positive.")
    meta = _set_unique_index(file_meta, "file_id").sort_index()
    group_ids = meta["physical_defect_id"]
    groups = meta.groupby("physical_defect_id", sort=True)["label"]
    group_labels = groups.first()
    if (group_ids.isna().any() or group_ids.astype(str).str.strip().eq("").any()
            or not groups.nunique().eq(1).all() or set(group_labels) != set(class_names)):
        raise ValueError("Bootstrap groups must have one true label each and cover all classes.")

    files = meta.index.to_list()
    truth = pd.Categorical(meta["label"], categories=list(class_names)).codes
    group_masks = [group_ids.eq(group).to_numpy() for group in group_labels.index]
    counts = {}
    reference_keys = None
    for method in methods:
        true_ids, pred_ids, keys = mlp.replicate_arrays(
            predictions.loc[predictions["method"] == method], files, class_names,
        )
        if not (true_ids == truth).all() or (reference_keys is not None and keys != reference_keys):
            raise ValueError(f"{method}: paired comparison requires matching labels and seeds.")
        reference_keys = keys
        counts[method] = np.stack([
            mlp.confusion_counts(true_ids[:, mask], pred_ids[:, mask], len(class_names))
            for mask in group_masks
        ])

    rng = np.random.default_rng(bootstrap_seed)
    labels = group_labels.to_numpy()
    weights = np.zeros((n_bootstrap, len(labels)), dtype=int)
    for name in class_names:
        indices = np.flatnonzero(labels == name)
        weights[:, indices] = rng.multinomial(len(indices), np.full(len(indices), 1 / len(indices)),
                                             size=n_bootstrap)

    observed = {method: mlp.scores_from_cm(matrix.sum(axis=0)) for method, matrix in counts.items()}
    sampled = {
        method: mlp.scores_from_cm(np.einsum("bg,gsij->bsij", weights, matrix))
        for method, matrix in counts.items()
    }
    rows = []
    for baseline in methods:
        if baseline == primary_method:
            continue
        for metric in observed[primary_method]:
            differences = sampled[primary_method][metric] - sampled[baseline][metric]
            low, high = np.quantile(differences.mean(axis=1), [0.025, 0.975])
            rows.append({
                "method": primary_method, "baseline": baseline, "metric": metric,
                "delta": (observed[primary_method][metric] - observed[baseline][metric]).mean(),
                "ci95_low": low, "ci95_high": high, "n_bootstrap": n_bootstrap,
                "n_files": len(files), "n_defect_groups": len(labels),
                "n_seeds": len(observed[primary_method][metric]),
            })
    return pd.DataFrame(rows)
