"""Verify file/window OOF coverage against the locked input snapshot.

Run from repo root after training:
  .venv311/Scripts/python.exe exp_env/out/verify_confirmatory_outputs.py
Use --allow-incomplete only to inspect combinations already completed by a
resumable run. The script writes verification.json under the results directory.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import run_confirmatory as runner


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def expected_combinations(protocols: tuple[str, ...]) -> set[str]:
    return {"|".join((protocol, variant, method))
            for protocol in protocols for variant in runner.GROUPS for method in runner.METHODS}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", default=runner.DEFAULT_OUTPUT.as_posix())
    parser.add_argument("--allow-incomplete", action="store_true")
    parser.add_argument("--allow-subset", action="store_true")
    args = parser.parse_args()
    results = Path(args.results)
    if not results.is_absolute():
        results = ROOT / results

    runner.verify_frozen_inputs()
    progress_path = results / "progress.json"
    progress = json.loads(progress_path.read_text(encoding="utf-8"))
    requested = set(progress.get("requested", []))
    requested_protocols = tuple(sorted({key.split("|", 1)[0] for key in requested}))
    if not requested_protocols or not set(requested_protocols) <= {"lolo", "lodo"}:
        raise AssertionError(f"invalid protocols in progress: {requested_protocols}")
    full_grid = expected_combinations(requested_protocols)
    if not requested <= full_grid:
        raise AssertionError("progress requests combinations outside protocol/method/ablation grid")
    if not args.allow_subset and requested != full_grid:
        raise AssertionError("requested combinations are a subset; pass --allow-subset to audit a partition")
    expected = requested
    completed = set(progress.get("completed", []))
    unknown = completed - expected
    if unknown:
        raise AssertionError(f"progress has unexpected combinations: {sorted(unknown)}")
    if not args.allow_incomplete and completed != expected:
        raise AssertionError(f"incomplete run: {len(completed)}/{len(expected)} combinations")

    manifest = pd.read_csv(runner.INPUT / "manifest_with_folds.csv", dtype={"file_id": str})
    manifest = manifest.drop_duplicates("file_id").set_index("file_id")
    if manifest.index.duplicated().any():
        raise AssertionError("manifest file_id duplicates")
    expected_files = set(manifest.index.astype(str))
    expected_seeds = set(runner.SEED_SET)
    window_keys = {}
    window_meta = {}
    for method in runner.METHODS:
        table = pd.read_parquet(runner.INPUT / f"{runner.METHODS[method]}.parquet")
        keys = set(zip(table.file_id.astype(str), table.window_idx.astype(int)))
        if len(keys) != len(table):
            raise AssertionError(f"{method}: source table has duplicate file/window keys")
        window_keys[method] = keys
        window_meta[method] = table[["file_id", "window_idx", "label", "physical_defect_id"]].copy()

    reports = []
    for key in sorted(completed):
        protocol, variant, method = key.split("|")
        combo = results / protocol / variant / method
        file_path = combo / "predictions_file_level.csv"
        window_path = combo / "predictions_window_level.csv"
        run_path = combo / "run.json"
        if not all(path.is_file() for path in (file_path, window_path, run_path)):
            raise AssertionError(f"{key}: missing output file")
        run_meta = json.loads(run_path.read_text(encoding="utf-8"))
        if run_meta.get("protocol_sha256") != progress.get("protocol_sha256"):
            raise AssertionError(f"{key}: protocol hash differs from progress")

        file_df = pd.read_csv(file_path, dtype={"file_id": str})
        if file_df.duplicated(["seed", "file_id"]).any():
            raise AssertionError(f"{key}: duplicate seed/file prediction")
        if set(file_df.seed.astype(int).unique()) != expected_seeds:
            raise AssertionError(f"{key}: seed set differs from locked 42..51")
        if not set(file_df.file_id) == expected_files:
            raise AssertionError(f"{key}: file coverage differs from manifest")
        if len(file_df) != len(expected_files) * len(expected_seeds):
            raise AssertionError(f"{key}: incorrect file-level row count")
        if not set(file_df.y_true.astype(str)).issubset(set(runner.config.CLASSES_4)):
            raise AssertionError(f"{key}: invalid y_true class")
        if not set(file_df.y_pred.astype(str)).issubset(set(runner.config.CLASSES_4)):
            raise AssertionError(f"{key}: invalid y_pred class")
        if file_df.groupby("file_id").y_true.nunique().gt(1).any():
            raise AssertionError(f"{key}: y_true changes across seeds for a file")
        file_truth = manifest.label.astype(str)
        file_meta = file_df.drop_duplicates("file_id").set_index("file_id")
        aligned_truth = file_meta.y_true.astype(str).reindex(file_truth.index)
        if not (aligned_truth.to_numpy() == file_truth.to_numpy()).all():
            raise AssertionError(f"{key}: file-level y_true differs from manifest")
        file_defect = file_meta.physical_defect_id.astype(str)
        expected_defect = manifest.physical_defect_id.astype(str)
        if not file_defect.reindex(expected_defect.index).equals(expected_defect):
            raise AssertionError(f"{key}: physical_defect_id differs from locked manifest")

        # Test-fold membership must match the grouping unit and be constant by seed.
        unique_file_fold = file_df[["seed", "file_id", "fold"]].drop_duplicates()
        fold_maps = []
        group_col = "load_hp" if protocol == "lolo" else "physical_defect_id"
        group_values = manifest[group_col].astype(str)
        for seed, frame in unique_file_fold.groupby("seed"):
            if frame.file_id.nunique() != len(expected_files):
                raise AssertionError(f"{key} seed={seed}: incomplete file-fold assignment")
            assignment = frame.set_index("file_id").fold
            check = pd.DataFrame({"group": group_values, "fold": assignment.reindex(group_values.index)})
            if check.groupby("group").fold.nunique().gt(1).any():
                raise AssertionError(f"{key} seed={seed}: split group spans test folds")
            fold_maps.append(assignment)
        first_fold_map = fold_maps[0]
        if any(not first_fold_map.equals(other) for other in fold_maps[1:]):
            raise AssertionError(f"{key}: fold assignment changes across seeds")

        window_df = pd.read_csv(window_path, dtype={"file_id": str})
        if window_df.duplicated(["seed", "file_id", "window_idx"]).any():
            raise AssertionError(f"{key}: duplicate seed/file/window prediction")
        if set(window_df.seed.astype(int).unique()) != expected_seeds:
            raise AssertionError(f"{key}: window prediction seeds incomplete")
        expected_count = len(window_keys[method])
        if len(window_df) != expected_count * len(expected_seeds):
            raise AssertionError(f"{key}: expected {expected_count*len(expected_seeds)} window rows; got {len(window_df)}")
        for seed, frame in window_df.groupby("seed"):
            actual_keys = set(zip(frame.file_id.astype(str), frame.window_idx.astype(int)))
            if actual_keys != window_keys[method]:
                raise AssertionError(f"{key} seed={seed}: window keys differ from source table")
            joined = frame.merge(window_meta[method], on=["file_id", "window_idx"],
                                 how="left", validate="one_to_one", suffixes=("", "_source"))
            if not (joined.y_true.astype(str).to_numpy() == joined.label.astype(str).to_numpy()).all():
                raise AssertionError(f"{key} seed={seed}: window-level y_true differs from source table")
            if not (joined.physical_defect_id.astype(str).to_numpy()
                    == joined.physical_defect_id_source.astype(str).to_numpy()).all():
                raise AssertionError(f"{key} seed={seed}: window physical ID differs from source table")
        reports.append({"combination": key, "file_rows": int(len(file_df)),
                        "window_rows": int(len(window_df)), "file_count": int(len(expected_files)),
                        "windows_per_seed": expected_count,
                        "file_predictions_sha256": sha256(file_path),
                        "window_predictions_sha256": sha256(window_path)})

    result = {"protocol_sha256": progress["protocol_sha256"], "completed": len(completed),
              "expected": len(expected), "complete": completed == expected,
              "allow_incomplete": bool(args.allow_incomplete), "verified": reports}
    (results / "verification.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"verified_combinations={len(completed)}/{len(expected)}; "
          f"files_per_seed={len(expected_files)}; seeds={len(expected_seeds)}; "
          f"window_rows_per_seed={len(next(iter(window_keys.values())))}; "
          f"complete={result['complete']}; verification=PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

