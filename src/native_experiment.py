"""Notebook stages for an independently configured, native-rate experiment.

Use io_utils.discover_native_manifest for a folder of recordings or supply a
manifest CSV. Prepare the manifest first so the band can be surveyed on
training files. Build feature tables with the selected band, then evaluate the
saved tables. The stages can run in separate notebook kernels.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

import pandas as pd

from . import dsp, features_full, io_utils, mlp_experiment, pipeline, splitting


DEFAULT_METHODS = ("hybrid",)


def prepare_experiment(
    manifest: pd.DataFrame | Path | str,
    output_dir: Path | str,
    *,
    seeds: Sequence[int] = (42,),
    n_splits: int | None = 2,
    split_group_col: str | None = None,
    stratify_col: str | None = None,
) -> pd.DataFrame:
    """Save one shared set of folds. Use split_group_col to keep bearings together."""
    if not seeds:
        raise ValueError("Provide at least one seed.")
    manifest = io_utils.prepare_native_manifest(manifest)
    if manifest["label"].nunique() < 2:
        raise ValueError("Evaluation requires at least two labels.")
    path = Path(output_dir) / "tables" / "manifest_with_folds.csv"
    result, _ = splitting.save_manifest_with_folds(
        manifest, path, seeds=seeds, n_splits=n_splits, label_col=stratify_col,
        split_group_col=split_group_col,
    )
    return result


def _read_manifest(tables_dir: Path) -> tuple[pd.DataFrame, str]:
    path = tables_dir / "manifest_with_folds.csv"
    if not path.is_file():
        raise FileNotFoundError(f"Run prepare_experiment first. Missing {path}.")
    digest = mlp_experiment.sha256_file(path)
    sidecar = path.with_suffix(".csv.sha256")
    if not sidecar.is_file() or not sidecar.read_text(encoding="ascii").startswith(f"{digest}  "):
        raise ValueError(f"The manifest hash does not match {path}. Run prepare_experiment again.")
    return io_utils.prepare_native_manifest(path), digest


def build_feature_tables(
    output_dir: Path | str,
    *,
    methods: Sequence[str] = DEFAULT_METHODS,
    band_hz: tuple[float, float] | None = None,
    envelope_options: dict[str, dict] | None = None,
    **feature_settings,
) -> dict[str, Path]:
    """Build and save aligned tables at the manifest's acquisition rate.

    feature_settings are the keyword arguments of
    pipeline.run_native_preprocessing_pipeline, including custom signal_loader.
    envelope_options maps canonical method names to method-specific DSP options.
    """
    methods = tuple(dsp.ENVELOPE_METHOD_ALIASES.get(method, method) for method in methods)
    if not methods or len(set(methods)) != len(methods) or set(methods) - set(dsp.BENCHMARK_ENVELOPE_METHODS):
        raise ValueError(f"Choose distinct methods from {dsp.BENCHMARK_ENVELOPE_METHODS}.")
    tables_dir = Path(output_dir) / "tables"
    manifest, manifest_hash = _read_manifest(tables_dir)
    fs = float(manifest["resolved_sample_rate_hz"].iloc[0])
    band = dsp.resolve_envelope_band(methods[0], fs, band_hz)
    options = envelope_options or {}
    paths = {}
    columns = {}
    for method in methods:
        _, table = pipeline.run_native_preprocessing_pipeline(
            manifest, band_hz=band, envelope_method=method,
            envelope_kwargs=options.get(method), **feature_settings,
        )
        path = tables_dir / f"features_mlp_{method}.parquet"
        table.to_parquet(path, index=False)
        paths[method] = path
        columns[method] = features_full.feature_columns(table)

    receipt = {
        "manifest_sha256": manifest_hash,
        "sample_rate_hz": fs,
        "band_hz": band,
        "merge_unresolvable": feature_settings.get("merge_unresolvable", False),
        "methods": list(methods),
        "feature_columns": columns,
        "feature_sha256": {method: mlp_experiment.sha256_file(path) for method, path in paths.items()},
    }
    (tables_dir / "feature_tables.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    return paths


def evaluate_experiment(
    output_dir: Path | str,
    *,
    epochs: int = 40,
    batch_size: int = 32,
    learning_rate: float = 1e-3,
    mlp_kwargs: dict | None = None,
    use_class_weight: bool = False,
    stratify_col: str = "class_label",
    require_all_test_labels: bool = False,
    class_names: Sequence[str] | None = None,
    holdout_fold: tuple[int, int] | None = None,
    training_seeds: Sequence[int] | None = None,
    feature_inputs: dict[str, Sequence[str]] | None = None,
    evaluation_dir: Path | str | None = None,
) -> dict:
    """Report file and window metrics across folds or on a fixed holdout.

    holdout_fold identifies the split by seed and zero-based fold index.
    training_seeds controls repeated model fits on that exact split.
    feature_inputs maps selected columns to their source columns in the full table.
    evaluation_dir can give another feature set its own report directory.
    """
    if training_seeds is not None:
        training_seeds = tuple(training_seeds)
        if holdout_fold is None or not training_seeds or len(set(training_seeds)) != len(training_seeds):
            raise ValueError("Provide a fixed holdout and a nonempty sequence of distinct training seeds.")
    output_dir = Path(output_dir)
    tables_dir = output_dir / "tables"
    manifest, manifest_hash = _read_manifest(tables_dir)
    receipt_path = tables_dir / "feature_tables.json"
    if not receipt_path.is_file():
        raise FileNotFoundError(f"Run build_feature_tables first. Missing {receipt_path}.")
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    if receipt["manifest_sha256"] != manifest_hash:
        raise ValueError("Feature tables were built from a different manifest. Rebuild them.")
    methods = receipt["methods"]
    fold_cols = [
        column for column in manifest.columns
        if isinstance(column, str) and column.startswith("fold_seed_")
    ]
    if not fold_cols:
        raise ValueError("The manifest has no folds. Run prepare_experiment again.")
    seeds = tuple(int(column.removeprefix("fold_seed_")) for column in fold_cols)
    n_splits = int(manifest[fold_cols[0]].nunique())
    manifest_labels = set(manifest["label"])
    class_names = sorted(manifest_labels) if class_names is None else list(class_names)
    if set(class_names) != manifest_labels or len(class_names) != len(manifest_labels):
        raise ValueError("Class names must match the labels in the manifest.")
    fs = float(manifest["resolved_sample_rate_hz"].iloc[0])
    if receipt["sample_rate_hz"] != fs:
        raise ValueError("The saved feature rate differs from the manifest acquisition rate.")
    audit = mlp_experiment.load_and_audit_feature_tables(
        tables_dir, {method: f"features_mlp_{method}" for method in methods},
        methods, methods[0], class_names, n_splits, fs,
        band_hz_by_method=dict.fromkeys(methods, receipt["band_hz"]),
        expected_feature_count=None, expected_groups=None,
    )
    if receipt["feature_sha256"] != audit["table_sha256"]:
        raise ValueError("Feature tables changed since they were built. Rebuild them.")
    for table in audit["feature_tables"].values():
        if "source_sample_rate_hz" not in table or not table["source_sample_rate_hz"].eq(fs).all():
            raise ValueError("A feature table does not use the manifest's acquisition rate.")

    metrics_dir = output_dir / "evaluation" if evaluation_dir is None else Path(evaluation_dir)
    fold_data = mlp_experiment.build_group_folds(
        audit["file_meta"], tables_dir, metrics_dir, seeds, n_splits, class_names,
        fold_source_preference="manifest", strat_col=stratify_col,
        require_all_test_labels=require_all_test_labels,
    )
    folds = fold_data["folds"]
    evaluated_files = audit["all_files"]
    if holdout_fold is not None:
        seed, fold_index = holdout_fold
        if seed not in folds or not 0 <= fold_index < len(folds[seed]):
            raise ValueError(f"Holdout {holdout_fold} is not in the saved folds.")
        held_out = folds[seed][fold_index]
        seeds = (seed,) if training_seeds is None else training_seeds
        folds = {training_seed: [held_out] for training_seed in seeds}
        evaluated_files = held_out[1]
        fold_audit = fold_data["fold_audit"]
        fold_audit.loc[
            fold_audit["seed"].eq(seed) & fold_audit["fold"].eq(fold_index + 1)
        ].to_csv(metrics_dir / "folds_used.csv", index=False)
    class_to_id = {label: index for index, label in enumerate(class_names)}
    predictions_by_method = []
    window_predictions_by_method = []
    learning_curves = []
    columns = list(feature_inputs) if feature_inputs is not None else audit["feature_cols"]
    for method in methods:
        table = audit["feature_tables"][method]
        if feature_inputs is not None:
            table = features_full.project_feature_columns(table, feature_inputs)
        result = mlp_experiment.run_cross_validation(
            method, table, columns, seeds,
            folds, class_names, class_to_id, mlp_kwargs or {},
            epochs=epochs, batch_size=batch_size, learning_rate=learning_rate,
            use_class_weight=use_class_weight,
        )
        predictions = result["predictions"]
        window_predictions = result["window_predictions"]
        curves = pd.DataFrame(result["learning_curves"])
        if holdout_fold is not None:
            predictions["fold"] = holdout_fold[1] + 1
            window_predictions["fold"] = holdout_fold[1] + 1
            curves["fold"] = holdout_fold[1] + 1
        predictions_by_method.append(predictions)
        window_predictions_by_method.append(window_predictions)
        learning_curves.append(curves)

    predictions = pd.concat(predictions_by_method, ignore_index=True)
    window_predictions = pd.concat(window_predictions_by_method, ignore_index=True)
    report = mlp_experiment.summarize_conditions(
        predictions, "method", methods, evaluated_files, class_names,
    )
    ref_table = audit["feature_tables"][methods[0]]
    window_keys = ref_table.loc[
        ref_table["file_id"].astype(str).isin(evaluated_files), ["file_id", "window_idx"]
    ].assign(file_id=lambda table: table["file_id"].astype(str))
    window_report = mlp_experiment.summarize_conditions(
        window_predictions, "method", methods, pd.MultiIndex.from_frame(window_keys), class_names,
    )
    reports_by_level = {"file": report, "window": window_report}
    paper_summary = pd.concat(
        [result["summary"].assign(level=level) for level, result in reports_by_level.items()],
        ignore_index=True,
    )
    class_metrics = pd.concat([
        mlp_experiment.class_report(result["cm"], class_names).assign(level=level)
        for level, result in reports_by_level.items()
    ], ignore_index=True)
    recall = mlp_experiment.per_class_recall(predictions, "method", methods, class_names)
    confusion = pd.DataFrame([
        {"method": method, "true_label": actual, "predicted_label": predicted,
         "count": int(matrix[i, j])}
        for method, matrix in report["cm"].items()
        for i, actual in enumerate(class_names)
        for j, predicted in enumerate(class_names)
    ])
    outputs = {
        "predictions_file_level": predictions,
        "predictions_window_level": window_predictions,
        "summary": report["summary"],
        "summary_window": window_report["summary"],
        "paper_summary": paper_summary,
        "class_metrics": class_metrics,
        "metrics_by_seed": report["per_seed"],
        "metrics_by_seed_window": window_report["per_seed"],
        "recall_by_class": recall,
        "confusion_matrix": confusion,
        "learning_curves": pd.concat(learning_curves, ignore_index=True),
    }
    for name, table in outputs.items():
        table.to_csv(metrics_dir / f"{name}.csv", index=False)
    return outputs
