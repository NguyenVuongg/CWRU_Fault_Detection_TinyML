"""File-level diagnostic features and grouped evaluation for native-rate experiments."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import welch

from . import dsp, features_full, io_utils, mlp_experiment
from .config import bearing_fault_frequencies


def _target_evidence(freq, power, target, tolerance):
    distance = abs(freq - target)
    near = power[distance <= tolerance]
    floor = power[(distance > 1.8 * tolerance) & (distance <= max(18.0, 4 * tolerance))]
    tiny = np.finfo(float).tiny
    peak = max(float(near.max()), tiny)
    return 10 * np.log10(peak), 10 * (np.log10(peak) - np.log10(max(float(np.median(floor)), tiny)))


def _spectrum_features(freq, power, frequencies, cutoff):
    active = (freq >= 10) & (freq <= cutoff)
    power = power / max(float(power[active].sum()), np.finfo(float).tiny)
    features = {}
    for family in ("BPFO", "BPFI", "BSF"):
        for h in range(1, 5):
            target = h * frequencies[family]
            level, contrast = _target_evidence(freq, power, target, max(2.5, 0.025 * target))
            features[f"{family}{h}_level"] = level
            features[f"{family}{h}_contrast"] = contrast
        if family == "BSF":
            # Ball faults often modulate even BSF harmonics at cage frequency.
            for h in (2, 4):
                center = h * frequencies[family]
                sideband = [
                    _target_evidence(freq, power, center + sign * frequencies["FTF"], 3.0)[0]
                    for sign in (-1, 1)
                ]
                features[f"{family}{h}_sideband"] = max(sideband)
    return features


def build_file_features(manifest, bands, geometry_for, *, warmup, lp_cutoff):
    """Measure dimensionless fault evidence on raw and Hybrid envelope spectra."""
    rows = []
    for row in manifest.itertuples(index=False):
        fs = row.resolved_sample_rate_hz
        key = getattr(row, "signal_key", None)
        raw = io_utils.load_signal(Path(row.file_path), None if pd.isna(key) else key)
        steady = raw[warmup:]
        nperseg = min(int(fs), len(steady))
        targets = bearing_fault_frequencies(row.rpm, geometry_for(row))
        freq, power = welch(steady, fs=fs, nperseg=nperseg)
        output = {"file_id": row.file_id}
        time = features_full.extract_time_domain_features(steady)
        for name, value in time.items():
            output[name] = np.log10(max(value, 1e-12)) if name in ("time_std", "time_rms", "time_peak") else value
        for low, high in ((200, 1000), (1000, 2500), (2500, 4500), (4500, 7000),
                          (7000, 10000), (10000, 15000), (15000, 22000)):
            output[f"shape_{low}_{high}"] = 10 * np.log10(
                max(float(power[(freq >= low) & (freq < high)].sum() / power.sum()), 1e-15)
            )
        output.update({f"raw_{k}": v for k, v in _spectrum_features(freq, power, targets, lp_cutoff).items()})
        for low, high in bands:
            envelope = dsp.envelope_by_method(
                raw, fs, band=(low, high), method="hybrid", lp_cutoff=lp_cutoff, remove_dc=True,
            )
            env_freq, env_power = welch(envelope[warmup:], fs=fs, nperseg=nperseg)
            prefix = f"env_{low:g}_{high:g}"
            output.update({
                f"{prefix}_{name}": value
                for name, value in _spectrum_features(env_freq, env_power, targets, lp_cutoff).items()
            })
        rows.append(output)
    return pd.DataFrame(rows).set_index("file_id")


def feature_sets(table, bands):
    """Compare selected resonance bands using the same per-file statistics."""
    time = table.filter(regex=r"^time_")
    shape = table.filter(regex=r"^shape_")
    raw = table.filter(regex=r"^raw_")
    by_band = {}
    for low, high in bands:
        prefix = f"env_{low:g}_{high:g}_"
        by_band[f"{low:g}_{high:g}"] = table.filter(regex=f"^{prefix}")
    reference = next(iter(by_band.values()))
    max_contrast = pd.DataFrame(
        np.max([group.filter(like="_contrast").to_numpy() for group in by_band.values()], axis=0),
        index=table.index,
        columns=reference.filter(like="_contrast").columns.str.removeprefix(
            f"env_{bands[0][0]:g}_{bands[0][1]:g}_"
        ).map(lambda name: f"env_max_{name}"),
    )
    return {
        "time": time,
        **{f"envelope_{band}": time.join(group) for band, group in by_band.items()},
        "envelope_raw": time.join([reference, raw]),
        "multiband_contrast": time.join(max_contrast),
        "multiband_shape": time.join([shape, *by_band.values()]),
        "multiband_all": table,
    }


def _validation_splits(train, seeds):
    groups = train[["physical_defect_id", "label"]].drop_duplicates()
    if groups["physical_defect_id"].duplicated().any():
        raise ValueError("Each physical group needs a single class for inner validation.")
    for seed in seeds:
        rng = np.random.default_rng(seed)
        sides = [[], []]
        for _, items in groups.groupby("label", sort=True):
            ordered = rng.permutation(sorted(items["physical_defect_id"]))
            if len(ordered) < 2:
                raise ValueError("Inner validation needs two separate groups per class.")
            for side, names in zip(sides, (ordered[::2], ordered[1::2])):
                side.extend(names)
        for groups_in_validation in sides:
            mask = train["physical_defect_id"].isin(groups_in_validation)
            yield train.index[~mask], train.index[mask]


def _classification_scores(truth, predictions, labels):
    from sklearn.metrics import accuracy_score, f1_score

    return {
        "accuracy": accuracy_score(truth, predictions),
        "macro_f1": f1_score(truth, predictions, labels=labels, average="macro", zero_division=0),
    }


def _predict(kind, x_train, y_train, x_test, labels, seed):
    from sklearn.ensemble import ExtraTreesClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC

    if kind == "extra_trees":
        model = ExtraTreesClassifier(n_estimators=160, max_features=0.7, class_weight="balanced",
                                    random_state=seed, n_jobs=2)
        return model.fit(x_train, y_train).predict(x_test)
    if kind == "svm":
        model = make_pipeline(StandardScaler(), SVC(C=3, class_weight="balanced"))
        return model.fit(x_train, y_train).predict(x_test)
    if kind != "fault_components":
        raise ValueError(f"Unknown classifier {kind!r}.")

    # HUST compound labels share three binary fault components.
    parts = ("B", "I", "O")
    probabilities = [
        make_pipeline(StandardScaler(), LogisticRegression(C=0.25, class_weight="balanced"))
        .fit(x_train, y_train.str.contains(part)).predict_proba(x_test)[:, 1]
        for part in parts
    ]
    probabilities = np.clip(np.stack(probabilities, axis=1), 0.03, 0.97)
    label_masks = np.asarray([[part in label for part in parts] for label in labels])
    likelihood = np.log(np.where(label_masks[None, :, :], probabilities[:, None, :],
                                 1.0 - probabilities[:, None, :])).sum(axis=2)
    return np.asarray(labels)[likelihood.argmax(axis=1)]


def _predict_with_normal_gate(control, signals, truth, train_files, test_files, labels, normal, seed):
    from sklearn.ensemble import ExtraTreesClassifier

    gate = ExtraTreesClassifier(n_estimators=128, class_weight="balanced", random_state=seed, n_jobs=2)
    healthy = gate.fit(control.loc[train_files], truth.loc[train_files].eq(normal)).predict(
        control.loc[test_files]
    )
    fault_labels = [label for label in labels if label != normal]
    faults = _predict("fault_components", signals.loc[train_files], truth.loc[train_files],
                      signals.loc[test_files], fault_labels, seed)
    return np.where(healthy, normal, faults)


def evaluate_grouped(manifest, recipes, model_kinds, *, fold_col, inner_seeds=(42, 43), normal_gate=None):
    """Select an input recipe and classifier inside each outer training split."""
    meta = manifest.set_index("file_id", verify_integrity=True).sort_index()
    truth = meta["label"]
    labels = sorted(truth.unique())
    if not meta.groupby("physical_defect_id")[fold_col].nunique().eq(1).all():
        raise ValueError("A physical group spans more than one outer fold.")
    for table in recipes.values():
        if set(table.index) != set(meta.index) or not np.isfinite(table.to_numpy()).all():
            raise ValueError("Feature tables must be finite and contain every manifest file.")
    control = recipes["time"]
    candidates = [
        (name, kind) for name, features in recipes.items()
        if any(column.startswith("env_") for column in features)
        for kind in model_kinds
    ]
    if not candidates:
        raise ValueError("At least one model candidate must use Hybrid envelope features.")
    predictions, scores = [], []
    for fold in sorted(meta[fold_col].unique()):
        train = meta.loc[meta[fold_col].ne(fold)]
        test = meta.loc[meta[fold_col].eq(fold)]
        if set(test["label"]) != set(labels) or set(train["label"]) != set(labels):
            raise ValueError(f"Outer fold {fold} is missing classes.")
        print(f"Outer fold {fold}: {len(train)} train / {len(test)} test", flush=True)
        inner = list(_validation_splits(train, inner_seeds))
        ranked = []
        for name, kind in candidates:
            table = recipes[name]
            held_predictions = []
            for position, (fit, val) in enumerate(inner):
                seed = inner_seeds[position // 2]
                if normal_gate is not None and kind == "fault_components":
                    pred = _predict_with_normal_gate(control, table, truth, fit, val,
                                                     labels, normal_gate, seed)
                else:
                    pred = _predict(kind, table.loc[fit], truth.loc[fit], table.loc[val], labels, seed)
                held_predictions.append(pd.Series(pred, index=val))
            measures = []
            for offset in range(0, len(held_predictions), 2):
                paired = pd.concat(held_predictions[offset:offset + 2]).reindex(train.index)
                measures.append(_classification_scores(truth.loc[paired.index], paired, labels))
            ranked.append({
                "fold": fold, "feature_recipe": name, "classifier": kind, "n_features": table.shape[1],
                "inner_macro_f1": np.mean([score["macro_f1"] for score in measures]),
                "inner_accuracy": np.mean([score["accuracy"] for score in measures]),
            })
        ranked.sort(key=lambda r: (-r["inner_macro_f1"], -r["inner_accuracy"],
                                   r["n_features"], r["feature_recipe"], r["classifier"]))
        scores.extend(ranked)
        winner = ranked[0]
        print(f"Selected {winner['feature_recipe']} / {winner['classifier']}", flush=True)
        for variant, recipe, classifier, table in (
            ("selected", winner["feature_recipe"], winner["classifier"], recipes[winner["feature_recipe"]]),
            ("time_control", "time", model_kinds[0], control),
        ):
            if variant == "selected" and normal_gate is not None and classifier == "fault_components":
                pred = _predict_with_normal_gate(control, table, truth, train.index, test.index,
                                                 labels, normal_gate, inner_seeds[0])
                classifier += "_with_normal_gate"
            else:
                pred = _predict(classifier, table.loc[train.index], truth.loc[train.index],
                                table.loc[test.index], labels, inner_seeds[0])
            predictions.extend({
                "variant": variant, "fold": fold, "file_id": file_id,
                "y_true": truth.loc[file_id], "y_pred": y_pred,
                "physical_defect_id": meta.loc[file_id, "physical_defect_id"],
                "feature_recipe": recipe, "classifier": classifier,
            } for file_id, y_pred in zip(test.index, pred))
    pred = pd.DataFrame(predictions)
    if pred.duplicated(["variant", "file_id"]).any():
        raise RuntimeError("Every file must be evaluated once per variant.")
    summary = [{
        "variant": variant, "n_files": len(part), **_classification_scores(part.y_true, part.y_pred, labels),
    } for variant, part in pred.groupby("variant")]
    per_fold = [{
        "variant": variant, "fold": fold, "n_files": len(part),
        **_classification_scores(part.y_true, part.y_pred, labels),
    } for (variant, fold), part in pred.groupby(["variant", "fold"])]
    return {
        "predictions_file_level": pred, "inner_validation": pd.DataFrame(scores),
        "summary": pd.DataFrame(summary),
        "metrics_by_fold": pd.DataFrame(per_fold),
        "recall_by_class": mlp_experiment.per_class_recall(pred, "variant", ["selected", "time_control"], labels),
    }
