"""Create immutable run inputs by adding approved physical-defect metadata."""
from __future__ import annotations

import hashlib
import shutil
from pathlib import Path

import pandas as pd

from src import io_utils

ROOT = Path(__file__).resolve().parents[2]
SOURCE_TABLES = ROOT / "notebooks/giai_doan_1_tien_xu_ly/outputs/tables"
RUN_ROOT = ROOT / "exp_env/out/confirm_20261126"
INPUT_TABLES = RUN_ROOT / "input/tables"


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    if RUN_ROOT.exists():
        raise FileExistsError(f"Run directory already exists: {RUN_ROOT}")
    INPUT_TABLES.mkdir(parents=True)
    source_manifest_path = SOURCE_TABLES / "manifest_with_folds.csv"
    manifest = pd.read_csv(source_manifest_path, dtype={"file_id": str})
    manifest = io_utils.add_physical_defect_id(manifest)
    manifest.to_csv(INPUT_TABLES / "manifest_with_folds.csv", index=False)
    id_map = manifest.drop_duplicates("file_id").set_index("file_id").physical_defect_id.astype(str)
    if id_map.index.duplicated().any() or id_map.isna().any():
        raise AssertionError("file_id -> physical_defect_id mapping is not one-to-one/non-null")

    methods = {
        "hybrid": "features_mlp_hybrid.parquet",
        "hilbert_offline": "features_mlp_hilbert.parquet",
        "hilbert_block": "features_mlp_hilbert_block.parquet",
    }
    paths = [INPUT_TABLES / "manifest_with_folds.csv"]
    for method, filename in methods.items():
        source = SOURCE_TABLES / filename
        frame = pd.read_parquet(source)
        frame["file_id"] = frame.file_id.astype(str)
        if frame[["file_id", "window_idx"]].duplicated().any():
            raise AssertionError(f"{method}: duplicate window keys")
        frame["physical_defect_id"] = frame.file_id.map(id_map)
        if frame.physical_defect_id.isna().any():
            raise AssertionError(f"{method}: unmapped file_id")
        target = INPUT_TABLES / filename
        frame.to_parquet(target, index=False)
        paths.append(target)
        print(f"{method}: rows={len(frame)} physical_groups={frame.physical_defect_id.nunique()} sha256={sha(target)}")
    paths.insert(0, source_manifest_path)
    with (RUN_ROOT / "input_hashes.sha256").open("w", encoding="utf-8", newline="\n") as stream:
        for path in paths:
            rel = path.relative_to(ROOT).as_posix()
            stream.write(f"{sha(path)}  {rel}\n")
    print(f"manifest_files={manifest.file_id.nunique()} physical_groups={manifest.physical_defect_id.nunique()}")
    print(f"wrote={INPUT_TABLES.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
