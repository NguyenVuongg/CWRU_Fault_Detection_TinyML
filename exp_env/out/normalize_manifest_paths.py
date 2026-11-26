"""Create a portable path copy without mutating the locked manifest snapshot.

Run from repository root:
  .venv311/Scripts/python.exe exp_env/out/normalize_manifest_paths.py
"""
from __future__ import annotations

import hashlib
from pathlib import Path, PurePosixPath, PureWindowsPath

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "exp_env/out/confirm_20261126/input/tables/manifest_with_folds.csv"
OUTPUT_DIR = ROOT / "exp_env/out/portable"
OUTPUT = OUTPUT_DIR / "manifest_with_folds.relative.csv"


def relative_data_path(value: object) -> str:
    original = str(value)
    path = PureWindowsPath(original)
    parts = list(path.parts)
    indices = [i for i in range(len(parts)-1)
               if parts[i].casefold() == "data" and parts[i+1].casefold() == "raw"]
    if not indices:
        raise ValueError(f"file_path does not contain repo data/raw root: {original}")
    rel = PurePosixPath(*parts[indices[-1]:])
    local = ROOT.joinpath(*rel.parts)
    if not local.is_file():
        raise FileNotFoundError(f"relative source path does not exist: {rel}")
    return rel.as_posix()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    frame = pd.read_csv(SOURCE, dtype={"file_id": str})
    original = frame.file_path.astype(str).copy()
    frame["file_path"] = frame.file_path.map(relative_data_path)
    absolute_pattern = r"(?i)^[A-Z]:[\\/]"
    source_absolute_count = int(original.str.match(absolute_pattern).sum())
    output_absolute_count = int(frame.file_path.str.match(absolute_pattern).sum())
    if output_absolute_count:
        raise AssertionError("absolute drive path remains")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    frame.to_csv(OUTPUT, index=False)
    manifest_hash = sha256(OUTPUT)
    (OUTPUT_DIR / "manifest_with_folds.relative.sha256").write_text(
        f"{manifest_hash}  {OUTPUT.relative_to(ROOT).as_posix()}\n", encoding="utf-8")
    print(f"rows={len(frame)} files={frame.file_id.nunique()} relative_paths={frame.file_path.nunique()}")
    print(f"absolute_source_paths={source_absolute_count} absolute_output_paths={output_absolute_count}")
    print(f"sha256={manifest_hash}; output={OUTPUT.relative_to(ROOT).as_posix()}")


if __name__ == "__main__":
    main()
